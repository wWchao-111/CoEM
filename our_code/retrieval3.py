# -*- coding: utf-8 -*-
"""Three-step long-term retrieval (Step1 CLIP coarse localization -> Step2 conditional expansion -> Step3 summary rerank).

Design:
  * Step1 scores node midpoint anchor frames against the question with CLIP, keeping top-N nodes;
  * Step2 uses temporal cues in the question to expand by one adjacent node (before / after / both);
  * Step3 reranks candidate summaries with Qwen3-Embedding text similarity, keeping top-K.
  * 2026-12-19: retrieval text switched back to question-only (L2 reasoning text no longer used).
  * 2026-12-25: fixed _to_pil (frames are float 0-255; former 0-1 handling saturated to black/white);
                when t_max filtering leaves no nodes, return empty hits (no fallback to all nodes).
  * No memory-format changes; no cross-time jump retrieval, no event graph.

Anchor-frame source: each mem_chain node stores 3 frames around its center (+/-0.5 s);
this module only uses the midpoint frame (frames_t closest to the node center).
"""
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

import common as C

# CLIP path resolved centrally in common.py: OASIS_CLIP_PATH first, then known locations
CLIP_PATH = C.CLIP_PATH

# ---------------------------------------------------------------- Step 2 rules
_AFTER = re.compile(
    r"\b(after|afterwards|next|then|following|subsequently|thereafter)\b", re.I)
_BEFORE = re.compile(
    r"\b(before|prior to|previously|previous|earlier|leading up to)\b", re.I)
_BOTH = re.compile(
    r"\b(process|step[- ]?by[- ]?step|steps|sequence|while|during|"
    r"change[sd]?|transition|from .{1,40} to .{1,40})\b", re.I)
_STATIC = re.compile(
    r"\b(how many|how much|what color|what colour|where is|where are|"
    r"what is the name|who is|how long)\b", re.I)


def decide_expand(question: str, l2_text: str) -> Optional[str]:
    """Return 'after' / 'before' / 'both' / None (no expansion).

    Text cues only; does not change L2 output format.
    Priority: both > one direction; static-attribute questions (how many / what color ...)
    default to no expansion unless explicit temporal cues also appear.
    """
    t = "%s %s" % (question or "", l2_text or "")
    a, b = bool(_AFTER.search(t)), bool(_BEFORE.search(t))
    if _BOTH.search(t) or (a and b):
        return "both"
    if a:
        return "after"
    if b:
        return "before"
    if _STATIC.search(t):
        return None
    return None


# ---------------------------------------------------------------- Step 1 CLIP
def _clip_chunks(text: str, max_words: int = 36) -> List[str]:
    """CLIP text tower limit is 77 tokens: split long text into head/middle/tail chunks and encode each."""
    words = (text or "").split()
    if not words:
        return [""]
    if len(words) <= max_words:
        return [" ".join(words)]
    mid = len(words) // 2
    parts = [
        " ".join(words[:max_words]),
        " ".join(words[max(0, mid - max_words // 2): mid + max_words // 2]),
        " ".join(words[-max_words:]),
    ]
    out = []
    for p in parts:
        if p and p not in out:
            out.append(p)
    return out


def _to_pil(frame: torch.Tensor):
    """FramePacket.frame is a (C,H,W) float tensor with pixel values 0-255 (decord uint8 -> float)."""
    from PIL import Image

    if frame.dtype != torch.float32:
        frame = frame.float()
    arr = frame.clamp(0, 255).round().to(torch.uint8)
    arr = arr.permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr)


class ClipScorer:
    """CLIP cross-modal scoring. Lazy-loaded to avoid occupying GPU memory when unused.

    Default fp16: ~0.6 GiB weights (1.2 GiB in fp32), safer on 24 GiB cards.
    Score difference is ~1e-3; it can only affect top-N ordering when ranks 4/5 are nearly tied.
    """

    def __init__(self, path: str = CLIP_PATH, device: str = "cuda:0",
                 dtype: str = "fp16"):
        self.path = path
        self.device = device
        self.dtype = dtype
        self._m = None
        self._p = None

    def _load(self):
        if self._m is None:
            from transformers import CLIPModel, CLIPProcessor

            m = CLIPModel.from_pretrained(self.path).to(self.device)
            if self.dtype == "fp16":
                m = m.half()
            self._m = m.eval()
            self._p = CLIPProcessor.from_pretrained(self.path)
        return self._m, self._p

    def _cast(self, inp):
        return {k: (v.half() if (v.is_floating_point() and self.dtype == "fp16") else v).to(self.device)
                for k, v in inp.items()}

    @torch.no_grad()
    def text_feats(self, text: str) -> torch.Tensor:
        """Encode long text in head/middle/tail chunks; returns (n_chunk, dim)."""
        m, p = self._load()
        chunks = _clip_chunks(text)
        inp = p(text=chunks, return_tensors="pt", padding=True,
                truncation=True, max_length=77)
        v = m.get_text_features(**self._cast(inp))
        return F.normalize(v.float(), dim=-1)

    @torch.no_grad()
    def image_feats(self, frames: Sequence[torch.Tensor]) -> torch.Tensor:
        m, p = self._load()
        pils = [_to_pil(f) for f in frames]
        inp = p(images=pils, return_tensors="pt")
        v = m.get_image_features(**self._cast(inp))
        return F.normalize(v.float(), dim=-1)

    def node_scores(self, nodes, keyframes: Dict, text: str, frame_lst=None):
        """Per node: cosine between its midpoint anchor frame and the text (max over text chunks).

        Returns (scores, n_frames):
          * mem.keyframes[*].frame is usually None during retrieval (frames are attached in
            Stage-2 via frame_lst[idx]), so falling back to frame_lst[kf.idx] is required;
          * n_frames is the number of nodes that actually yielded a frame; exposes the "no frames at all" silent failure.
        """
        frames, keep = [], []
        for i, n in enumerate(nodes):
            kf = _mid_keyframe(n, keyframes)
            if kf is None:
                continue
            frame = getattr(kf, "frame", None)
            if frame is None and frame_lst is not None:
                try:
                    frame = frame_lst[int(kf.idx)]
                except Exception:
                    frame = None
            if frame is None:
                continue
            frames.append(frame)
            keep.append(i)
        scores = np.zeros(len(nodes), dtype=np.float32)
        if not frames:
            return scores, 0
        img = self.image_feats(frames)          # (n, dim)
        txt = self.text_feats(text)             # (k, dim)
        sim = (img @ txt.t()).max(dim=1).values  # (n,) best text chunk per frame
        sim = sim.cpu().numpy()
        for j, i in enumerate(keep):
            scores[i] = float(sim[j])
        return scores, len(frames)


def _mid_keyframe(node, keyframes: Dict):
    """Keyframe at the node center (frames_t closest to (t_start+t_end)/2)."""
    kids = getattr(node, "kids", None) or []
    best, best_d = None, None
    center = 0.5 * (float(node.t_start) + float(node.t_end))
    for kid in kids:
        kf = keyframes.get(kid)
        if kf is None:
            continue
        d = abs(float(kf.t) - center)
        if best_d is None or d < best_d:
            best, best_d = kf, d
    return best


# ---------------------------------------------------------------- Step 3 rerank
def fine_select(cand, question: str, l2_text: str, emb_model, k: int = 4):
    """Rerank candidate summaries by text similarity (candidates already carry .embedding; no re-encoding)."""
    if not cand:
        return []
    q = "%s\n%s" % (question or "", l2_text or "")
    qv = F.normalize(torch.as_tensor(
        emb_model.encode(q, show_progress_bar=False)).float(), dim=0)
    scored = []
    for n in cand:
        e = getattr(n, "embedding", None)
        if e is None:
            continue
        scored.append((float((qv * e.float()).sum()), n))
    scored.sort(key=lambda x: -x[0])
    return scored[:k]


# ---------------------------------------------------------------- orchestration
def select_with_emb(
    mem,
    question: str,
    l2_text: str,
    clip: ClipScorer,
    emb_model,
    topn: int = 4,
    k: int = 4,
    expand: bool = True,
    t_max: Optional[float] = None,
    frame_lst=None,
) -> Tuple[List[Tuple[object, float]], dict]:
    """Same as above, but takes the embedding model (for rerank) and frame_lst (for CLIP frame lookup) explicitly."""
    if clip is None:
        # Fallback: CLIP unavailable -> no coarse localization, return empty hits (Stage-2 answers without evidence, no crash)
        return [], {"coarse": [], "expand": None, "candidates": [], "final": [],
                    "coarse_frames": 0, "note": "clip_unavailable"}
    nodes = list(mem.intervals)
    if t_max is not None:
        nodes = [n for n in nodes if float(n.t_end) <= float(t_max) + 1e-6]
    if not nodes:
        return [], {"coarse": [], "expand": None, "candidates": [], "final": [],
                    "coarse_frames": 0}

    # 2026-12-19: question-only retrieval (Q-only); l2_text kept in signature but unused
    scores, n_frames = clip.node_scores(nodes, mem.keyframes, question, frame_lst=frame_lst)
    order = np.argsort(-scores)
    take = max(1, min(topn, len(nodes)))
    coarse = [nodes[i] for i in order[:take]]
    coarse_rec = [{"id": n.id, "t": float(n.t_start), "score": float(scores[nodes.index(n)])}
                  for n in coarse]

    direction = decide_expand(question, "") if expand else None
    candidates = list(coarse)
    if direction:
        pos = {n.id: i for i, n in enumerate(nodes)}
        for n in coarse:
            i = pos.get(n.id)
            if i is None:
                continue
            if direction in ("before", "both") and i - 1 >= 0:
                candidates.append(nodes[i - 1])
            if direction in ("after", "both") and i + 1 < len(nodes):
                candidates.append(nodes[i + 1])

    seen, uniq = set(), []
    for n in candidates:
        if n.id in seen:
            continue
        seen.add(n.id)
        uniq.append(n)

    ranked = fine_select(uniq, question, "", emb_model, k=k)   # [(score, node)]
    hits = [(n, s) for s, n in ranked]                              # downstream convention: [(node, score)]
    info = {
        "coarse": coarse_rec,
        "expand": direction,
        "candidates": [n.id for n in uniq],
        "final": [n.id for _, n in ranked],
        "coarse_frames": n_frames,      # nodes that actually yielded a CLIP frame (0 = visual retrieval failed)
    }
    return hits, info
