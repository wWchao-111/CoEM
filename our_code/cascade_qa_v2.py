# -*- coding: utf-8 -*-
"""Cascade v2: L3 uses three-step retrieval (CLIP coarse localization -> conditional expansion -> summary rerank).

L1/L2 and prompts are identical; CASCADE_L1_SYSTEM / CASCADE_L2_SYSTEM are inlined here
(originally imported from cascade_qa.py, text unchanged).
The only difference from the old cascade_qa.py is the L3 retrieval step.
"""
import re

import mix_lib_ref as M
import retrieval3 as R3

# ---- The two system prompts from cascade_qa.py (inlined verbatim) ----
CASCADE_L1_SYSTEM = """You answer questions about a streaming video, but you are shown ONLY the NowWindow:
the most recent few seconds of video.

Decision rule:
1. If the NowWindow alone clearly answers the question, answer it now.
2. If the NowWindow does not contain enough information, output exactly NEED_MORE_SHORT
   and nothing else.

When you answer, put only the option letter inside <answer></answer>.
"""

CASCADE_L2_SYSTEM = """You answer questions about a streaming video. You already looked at the
NowWindow (most recent seconds) and asked for more context. You are now shown ONLY the
short-term memory window: roughly the last 30 seconds ending at the query time.

Decision rule:
1. If this short-term window answers the question, answer it now.
2. If it still does not, output exactly NEED_MORE_LONG and nothing else.

When you answer, put only the option letter inside <answer></answer>.
"""




_CLIP = None
_CLIP_FAILED = False


def _clip():
    """Load CLIP once per process; on failure fall back to None (warn only once)."""
    global _CLIP, _CLIP_FAILED
    if _CLIP_FAILED:
        return None
    if _CLIP is None:
        try:
            _CLIP = R3.ClipScorer()
        except Exception as e:                    # bad path / out of GPU memory
            _CLIP_FAILED = True
            import sys as _s
            print("[warn] CLIP unavailable; L3 retrieval falls back to empty hits: %s: %s" % (
                type(e).__name__, str(e)[:120]), file=_s.stderr)
            return None
    return _CLIP


class CascadeV2QA(M.LinearQueryTwoStageQA):
    """Cascade QA with three-step retrieval."""

    def __init__(self, model, event_retrieve_limit=2, flank_frames=3,
                 coarse_n=4, fine_k=4, expand=True):
        super().__init__(model, event_retrieve_limit=event_retrieve_limit,
                         flank_frames=flank_frames)
        self.coarse_n = int(coarse_n)
        self.fine_k = int(fine_k)
        self.expand = bool(expand)

    def _gen(self, system_prompt, user_parts, videos, metas):
        msg = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_parts},
        ]
        prompts = [
            self.model.mllm_processor.apply_chat_template(
                msg, tokenize=False, add_generation_prompt=True
            )
        ]
        return self.model._mllm_generate(prompts, videos, metas)

    def process_query(
        self,
        query: str,
        answer_query: str,
        mem,
        retrieve_text: str,
        frame_lst,
        fps: float,
        ask_t=None,
    ):
        sm = self.model.short_memory
        if not sm.now_window or not sm.buf:
            raise RuntimeError("Short memory is empty; stream the video first.")

        t_end = sm.buf[-1].t
        t_max = t_end
        if ask_t is not None and ask_t < 1e5:
            t_max = min(t_max, float(ask_t))
        hh = M.time_to_hhmmss
        q_txt = "Now process the question at time[%s]: %s" % (hh(t_end), query)

        now_v, now_m = self.model.frame_to_video(sm.now_window)
        short_v, short_m = self.model.frame_to_video(sm.buf)
        trace = {}

        # ---------- L1: NowWindow only (same as original cascade) ----------
        l1 = self._gen(
            CASCADE_L1_SYSTEM,
            [
                {"type": "text", "text": (
                    "Here is the NowWindow, very recent video frames that the headset "
                    "is looking at, time[%s - %s]: \n"
                    % (hh(sm.now_window[0].t), hh(sm.now_window[-1].t)))},
                {"type": "video", "video": []},
                {"type": "text", "text": q_txt},
            ],
            [now_v], [now_m],
        )
        trace["L1"] = l1
        if "<answer>" in l1 and "NEED_MORE" not in l1:
            return l1, {
                "stage": "cascade_L1_now",
                "tool_called": False,
                "retrieved_intervals": [],
                "retrieved_frames": [],
                "n_retrieved_frames": 0,
                "stage1": l1,
                "cascade": trace,
            }

        # ---------- L2: short-term window only (same as original cascade) ----------
        l2 = self._gen(
            CASCADE_L2_SYSTEM,
            [
                {"type": "text", "text": (
                    "Here is the short-term memory video window, time[%s - %s]: \n"
                    % (hh(sm.buf[0].t), hh(t_end)))},
                {"type": "video", "video": []},
                {"type": "text", "text": (
                    "Your earlier reasoning from the NowWindow:\n%s\n\n%s" % (l1, q_txt))},
            ],
            [short_v], [short_m],
        )
        trace["L2"] = l2
        if "<answer>" in l2 and "NEED_MORE" not in l2:
            return l2, {
                "stage": "cascade_L2_short",
                "tool_called": False,
                "retrieved_intervals": [],
                "retrieved_frames": [],
                "n_retrieved_frames": 0,
                "stage1": l2,
                "cascade": trace,
            }

        # ---------- L3: three-step retrieval ----------
        l2_clean = re.sub(r"<answer>.*?</answer>", "", l2, flags=re.S).strip()
        emb_model = self.model.event_forest.embedding_model
        hits, info = R3.select_with_emb(
            mem, retrieve_text, l2_clean, _clip(), emb_model,
            topn=self.coarse_n, k=self.fine_k, expand=self.expand, t_max=t_max,
            frame_lst=frame_lst,
        )
        # Sort hits chronologically before feeding Stage-2 (matches "ordered in time" in the prompt)
        hits = sorted(hits, key=lambda x: float(x[0].t_start))

        orig = M.retrieve_top_k_intervals
        M.retrieve_top_k_intervals = lambda *a, **kw: hits
        try:
            out, meta = M.LinearQueryTwoStageQA.process_query(
                self, query, answer_query, mem, l2_clean,
                frame_lst, fps, ask_t,
                force_stage2=True, stage1_text=l2,
            )
        finally:
            M.retrieve_top_k_intervals = orig

        meta["stage"] = "cascade_L3_long_v2"
        meta["cascade"] = trace
        meta["retrieval3"] = info
        return out, meta
