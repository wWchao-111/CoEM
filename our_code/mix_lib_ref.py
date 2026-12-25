"""EPR QA module: prompt templates, answer parsing/scoring, linear memory structures, and Stage-2 generation.

Keeps the classes and functions actually used by the L1/L2 cascade and L3 three-step retrieval
(e.g. LinearQueryTwoStageQA.process_query). Prompt constant texts are verbatim unchanged.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from string import Template
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from oasis.event.forest import time_to_hhmmss
from oasis.model import OasisModel
from oasis.types import FramePacket

QUERY_STAGE1_SYSTEM_PROMPT = """
You are an expert multimodal assistant on virtual reality headset for streaming video QA.
You are looking at a video of a real-world scene, and you are answering real-time questions for user

## Inputs (separate fields)
- now_window_frames: fine-grained frames from NowWindow, very recent video frames that the headset is looking at.
- short_term_frames: fine-grained frames from ShortTermWindow.

## Decision Policy
- Read the user question and the provided NowWindow and short-term frames, briefly think step-by-step.
- If those frames already answer the question, output the answer inside <answer> and </answer>. Do NOT call the tool.
- Call `rag_retrieval` only when the question needs details that are not visible in the provided frames.
- After a tool call, wait for retrieved evidence; do not also emit a final answer in the same turn.

## Tool
<tools>
{
  "type": "function",
  "function": {
    "name_for_human": "rag_retrieval",
    "name": "rag_retrieval",
    "description": "Retrieve top long-term intervals and flank clips for this question.",
    "parameters": {
      "type": "object",
      "properties": {},
      "required": []
    }
  }
}
</tools>

## Tool Call Format (example)
<tool_call>
{"name": "rag_retrieval", "arguments": {}}
</tool_call>
"""

# Copied verbatim from eval_linear_noSummary_flank4.py for Stage 2.
STAGE1_SYSTEM_PROMPT = """
You are an expert multimodal assistant on virtual reality headset for streaming video QA.
You are looking at a video of a real-world scene, and you are answering real-time questions for user.

## Inputs (separate fields)
- now_window_frames: fine-grained frames from NowWindow, very recent video frames that the headset is looking at.
- short_term_frames: fine-grained frames from ShortTermWindow.
- retrieved_interval_summaries: top retrieved interval texts covering what happens BETWEEN long-term keyframes.
- retrieved_interval_clips: 4 frames at the left end and 4 frames at the right end of each retrieved interval (eval-fps, looking into the interval), merged and deduplicated in time order.

## Decision Policy
- Read the user question, the provided frames, the summaries, and the retrieved interval clips.
- Briefly think step-by-step (keep reasoning under 100 words).
- Answer directly from the given evidence.
- Place the final answer inside <answer> and </answer>.
"""

QUESTION_TEMPLATE_MC_STAGE1 = Template(
    "$Question\n\n"
    "Please briefly think step-by-step about this question. Keep your reasoning under 100 words.\n"
    "Answer using only the provided NowWindow frames, short-term memory frames, "
    "the retrieved interval summaries, and the retrieved interval clips.\n"
    "Once you confirm your final answer, place the final answer inside <answer> and </answer>.\n"
    "Please provide only the single option letter (e.g., A, B, C, D, etc.) within the "
    "<answer> </answer> tags."
)

QUESTION_TEMPLATE_OPEN_STAGE1 = Template(
    "Here is the question:\n$Question"
)

QUESTION_TEMPLATE_MC = Template(
    "$Question\n\n"
    "Please briefly think step-by-step about this question. Keep your reasoning under 100 words.\n"
    "After thinking, You SHOULD CALL `rag_retrieval` to retrieve specific details from long-term "
    "memory to ensure the accuracy of your answers, unless the question explicitly asks about the "
    "content at the current moment(now, currently, etc.) or background(encyclopedic) knowledge "
    "unrelated to the video scene.\n"
    "Once you confirm your final answer, place the final answer inside <answer> and </answer>.\n"
    "Please provide only the single option letter (e.g., A, B, C, D, etc.) within the "
    "<answer> </answer> tags."
)

QUESTION_TEMPLATE_OPEN = Template(
    "Here is the question:\n$Question\n\n"
    "Please briefly think step-by-step about this question. Keep your reasoning under 100 words.\n"
    "After thinking, You SHOULD CALL `rag_retrieval` to retrieve specific details from long-term "
    "memory to ensure the accuracy of your answers, unless the question explicitly asks about the "
    "content at the current moment(now, currently, etc.) or the question is related to general knowledge.\n"
    "Once you confirm your final answer, place the final answer inside <answer> and </answer>."
)

_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def extract_answer(text: str) -> str:
    matches = re.findall(r"<answer>\s*(.*?)\s*</answer>", text, re.DOTALL)
    return matches[-1].strip() if matches else ""


def parse_answer_letter(text: str, n_opts: int = None):
    """Strict parse: requires a complete closed <answer>...</answer> whose content starts with a valid option letter.

    Returns (letter, ok); on ok=False letter="".
    Used for cascade early exit and bucket stats; avoids counting "<answer>None</answer>",
    empty answers or missing closing tags as answered.
    """
    if not text:
        return "", False
    bodies = re.findall(r"<answer>\s*(.*?)\s*</answer>", text, re.DOTALL)
    if not bodies:
        return "", False
    body = (bodies[-1] or "").strip()
    if not body:
        return "", False
    valid = "ABCDE"[: int(n_opts)] if n_opts else "ABCDE"
    letter = body[0].upper()
    if letter in valid:
        return letter, True
    return "", False


def _question_with_options(bp: dict) -> str:
    question_text = bp["question"]
    if bp.get("type", "open_ended") == "multiple_choice" and "options" in bp:
        options_str = "\n".join(bp["options"])
        question_text = question_text + "\nOptions:\n" + options_str
    return question_text


def build_query(bp: dict) -> str:
    question_text = _question_with_options(bp)
    if bp.get("type", "open_ended") == "multiple_choice" and "options" in bp:
        return QUESTION_TEMPLATE_MC.substitute(Question=question_text)
    return QUESTION_TEMPLATE_OPEN.substitute(Question=question_text)


def build_query_flank4(bp: dict) -> str:
    """Same user question text as eval_linear_noSummary_flank4.build_query."""
    question_text = _question_with_options(bp)
    if bp.get("type", "open_ended") == "multiple_choice" and "options" in bp:
        return QUESTION_TEMPLATE_MC_STAGE1.substitute(Question=question_text)
    return QUESTION_TEMPLATE_OPEN_STAGE1.substitute(Question=question_text)


def judge_answer(bp: dict, prediction: str) -> dict:
    q_type = bp.get("type", "open_ended")
    result = {"prediction": prediction}
    if q_type == "multiple_choice" and "gt" in bp:
        result["correct"] = prediction.strip().upper() == bp["gt"].strip().upper()
    return result


def encode_query(embedding_model, text: str) -> torch.Tensor:
    vec = torch.as_tensor(embedding_model.encode(text, show_progress_bar=False))
    return F.normalize(vec.float(), dim=0)


@dataclass
class KeyframeRec:
    kid: str
    i: int
    t: float
    idx: int


@dataclass
class IntervalRec:
    id: str
    text: str
    t_start: float
    t_end: float
    kids: List[str]
    embedding: Optional[torch.Tensor] = None


@dataclass
class LoadedLinearMemory:
    path: str
    sample_id: str
    global_summary: str
    keyframes: Dict[str, KeyframeRec] = field(default_factory=dict)
    intervals: List[IntervalRec] = field(default_factory=list)


def retrieve_top_k_intervals(
    mem: LoadedLinearMemory,
    query_embedding: torch.Tensor,
    limit: int = 2,
    t_max: Optional[float] = None,
) -> List[Tuple[IntervalRec, float]]:
    pool: List[IntervalRec] = []
    for iv in mem.intervals:
        if iv.embedding is None:
            continue
        if t_max is not None and iv.t_end > float(t_max) + 1e-6:
            continue
        pool.append(iv)
    if not pool or limit <= 0:
        return []
    emb = torch.stack([iv.embedding for iv in pool])
    scores = query_embedding @ emb.T
    order = scores.argsort(dim=0, descending=True).tolist()
    hits: List[Tuple[IntervalRec, float]] = []
    for index in order:
        if len(hits) >= limit:
            break
        hits.append((pool[index], float(scores[index])))
    hits.sort(key=lambda x: (x[0].t_start, x[0].t_end, x[0].id))
    return hits


def collect_node_anchor_frames(
    hits: Sequence[Tuple[IntervalRec, float]],
    frame_lst,
    fps: float,
    keyframes: Dict[str, KeyframeRec],
    t_max: Optional[float] = None,
) -> List[FramePacket]:
    """Take each retrieved interval's stored anchor frames (3 per mem_chain node), dedupe, sort by time.

    Uses the keyframe frame indices stored at build time, hence the keyframes dict.
    """
    wanted = []
    seen = set()
    for iv, _ in hits:
        for kid in (iv.kids or []):
            kf = keyframes.get(kid)
            if kf is None:
                continue
            if kf.idx in seen:
                continue
            seen.add(kf.idx)
            wanted.append((float(kf.t), int(kf.idx)))
    if not wanted:
        return []
    wanted.sort()
    return [FramePacket(t=t, idx=i, frame=frame_lst[i]) for t, i in wanted]


def _tool_called(stage1_text: str) -> bool:
    matches = _TOOL_CALL_RE.findall(stage1_text or "")
    if not matches:
        return False
    blob = matches[0]
    try:
        tool_call = json.loads(blob)
        name = str(tool_call.get("name") or "").strip()
        if name == "rag_retrieval":
            return True
    except (json.JSONDecodeError, TypeError, AttributeError):
        pass
    return "rag_retrieval" in blob


def _hit_rec(iv: IntervalRec, score: float) -> dict:
    return {
        "id": iv.id,
        "score": score,
        "t_start": iv.t_start,
        "t_end": iv.t_end,
        "kids": list(iv.kids),
    }


class LinearQueryTwoStageQA:
    """Linear-memory QA base class; the three-level cascade calls process_query with force_stage2=True for L3."""

    def __init__(
        self,
        model: OasisModel,
        event_retrieve_limit: int = 2,
        flank_frames: int = 4,
    ):
        self.model = model
        self.event_retrieve_limit = event_retrieve_limit
        self.flank_frames = flank_frames

    def process_query(
        self,
        query: str,
        answer_query: str,
        mem: LoadedLinearMemory,
        retrieve_text: str,
        frame_lst,
        fps: float,
        ask_t: Optional[float] = None,
        force_stage2: bool = False,
        stage1_text: Optional[str] = None,
    ) -> Tuple[str, dict]:
        sm = self.model.short_memory
        if not sm.now_window or not sm.buf:
            raise RuntimeError("Short memory is empty; stream the video first.")

        short_mem_t_start = sm.buf[0].t
        short_mem_t_end = sm.buf[-1].t
        t_max = short_mem_t_end
        if ask_t is not None and ask_t < 1e5:
            t_max = min(t_max, float(ask_t))

        total_videos, total_video_metadata = [], []
        init_user_content = [
            {
                "type": "text",
                "text": (
                    f"Here is the NowWindow, very recent video frames that the headset "
                    f"is looking at, time[{time_to_hhmmss(sm.now_window[0].t)} "
                    f"- {time_to_hhmmss(sm.now_window[-1].t)}]: \n"
                ),
            },
            {"type": "video", "video": []},
            {
                "type": "text",
                "text": (
                    f"Here is short-term memory video window, "
                    f"time[{time_to_hhmmss(short_mem_t_start)} - "
                    f"{time_to_hhmmss(short_mem_t_end)}]: \n"
                ),
            },
            {"type": "video", "video": []},
            {
                "type": "text",
                "text": (
                    f"Now process the question at time[{time_to_hhmmss(short_mem_t_end)}]: "
                    f"{query}"
                ),
            },
        ]
        now_v, now_m = self.model.frame_to_video(sm.now_window)
        total_videos.append(now_v)
        total_video_metadata.append(now_m)
        short_v, short_m = self.model.frame_to_video(sm.buf)
        total_videos.append(short_v)
        total_video_metadata.append(short_m)

        msg = [
            {"role": "system", "content": QUERY_STAGE1_SYSTEM_PROMPT},
            {"role": "user", "content": init_user_content},
        ]
        prompts = [
            self.model.mllm_processor.apply_chat_template(
                msg, tokenize=False, add_generation_prompt=True
            )
        ]
        if force_stage2:
            # Cascade: L1/L2 decided "not enough info"; skip Stage-1 and go straight to Stage-2
            stage1 = stage1_text or ""
        else:
            stage1 = self.model._mllm_generate(
                prompts, total_videos, total_video_metadata
            )

        if not force_stage2 and not _tool_called(stage1):
            meta = {
                "stage": "query_s1_direct",
                "tool_called": False,
                "retrieved_intervals": [],
                "retrieved_frames": [],
                "n_retrieved_frames": 0,
                "flank_frames": self.flank_frames,
                "stage1": stage1,
            }
            return stage1, meta

        # Stage 2: identical to eval_linear_noSummary_flank4.LinearMemoryQA.process_query
        embedding_model = self.model.event_forest.embedding_model
        q_emb = encode_query(embedding_model, retrieve_text)
        hits = retrieve_top_k_intervals(
            mem, q_emb, limit=self.event_retrieve_limit, t_max=t_max
        )
        kf_pack = collect_node_anchor_frames(
            hits,
            frame_lst,
            fps,
            mem.keyframes,
            t_max=t_max,
        )

        s2_videos, s2_meta = [now_v, short_v], [now_m, short_m]
        s2_user = [
            {
                "type": "text",
                "text": (
                    f"Here is the NowWindow, very recent video frames that the headset "
                    f"is looking at, time[{time_to_hhmmss(sm.now_window[0].t)} "
                    f"- {time_to_hhmmss(sm.now_window[-1].t)}]: \n"
                ),
            },
            {"type": "video", "video": []},
            {
                "type": "text",
                "text": (
                    f"Here is short-term memory video window, "
                    f"time[{time_to_hhmmss(short_mem_t_start)} - "
                    f"{time_to_hhmmss(short_mem_t_end)}]: \n"
                ),
            },
            {"type": "video", "video": []},
            {
                "type": "text",
                "text": (
                    "Here are the top retrieved long-term INTERVAL summaries "
                    "(what happens BETWEEN keyframes), ordered in time:\n"
                ),
            },
        ]
        if not hits:
            s2_user.append(
                {"type": "text", "text": "(No retrieved interval summaries.)\n"}
            )
        for iv, score in hits:
            kids = ",".join(iv.kids) if iv.kids else "-"
            s2_user.append(
                {
                    "type": "text",
                    "text": (
                        f"[{iv.id} | keyframes {kids} | score={score:.3f}] "
                        f"time[{time_to_hhmmss(iv.t_start)} - "
                        f"{time_to_hhmmss(iv.t_end)}]: {iv.text or '(empty)'}\n"
                    ),
                }
            )
        s2_user.append(
            {
                "type": "text",
                "text": (
                    f"Here are visual clips from those intervals: the anchor "
                    f"frames of each retrieved interval, merged, "
                    f"deduplicated, and ordered in time.\n"
                ),
            }
        )
        if not kf_pack:
            s2_user.append(
                {"type": "text", "text": "(No retrieved interval clips.)\n"}
            )
        else:
            times = ", ".join(time_to_hhmmss(pkt.t) for pkt in kf_pack)
            s2_user.append(
                {
                    "type": "text",
                    "text": (
                        f"{len(kf_pack)} frame(s) in temporal order: {times}\n"
                    ),
                }
            )
            s2_user.append({"type": "video", "video": []})
            kf_v, kf_m = self.model.frame_to_video(kf_pack)
            s2_videos.append(kf_v)
            s2_meta.append(kf_m)
        s2_user.append(
            {
                "type": "text",
                "text": (
                    f"Now process the question at time[{time_to_hhmmss(short_mem_t_end)}]: "
                    f"{answer_query}"
                ),
            }
        )
        msg2 = [
            {"role": "system", "content": STAGE1_SYSTEM_PROMPT},
            {"role": "user", "content": s2_user},
        ]
        prompts = [
            self.model.mllm_processor.apply_chat_template(
                msg2, tokenize=False, add_generation_prompt=True
            )
        ]
        stage2 = self.model._mllm_generate(prompts, s2_videos, s2_meta)
        final_output = (
            stage1
            + "\n\n"
            + f" Retrieved intervals: {[iv.id for iv, _ in hits]}\n"
            + stage2
        )
        meta = {
            "stage": "query_s2_flank4",
            "tool_called": True,
            "retrieve_text": retrieve_text,
            "retrieved_intervals": [_hit_rec(iv, s) for iv, s in hits],
            "retrieved_frames": [
                {"t": pkt.t, "idx": pkt.idx} for pkt in kf_pack
            ],
            "n_retrieved_frames": len(kf_pack),
            "flank_frames": self.flank_frames,
            "stage1": stage1,
            "stage2": stage2,
        }
        return final_output, meta


if __name__ == "__main__":
    main()
