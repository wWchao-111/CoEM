#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""CMC build core helpers: event summarizing (soft semantic guidance), adjacent event merging, summary sampling and anchors.

Event segmentation (CLIP-SES) and chain construction live in build_similarity.py; this module
only keeps the summary/merge/sampling helper functions it calls.
"""
import torch
import torch.nn.functional as F

from oasis.types import FramePacket

MERGE_MAX_NEW_TOKENS = 600  # max_new_tokens cap for merge calls (~400 words)
SUMMARY_FPS = 1.0           # summary input sampling density (1 Hz, aligned with lqy buffer_fps)


EVENT_SUMMARY_PROMPT = """You are the memory writer of a streaming video system. Each call handles ONE
finished event of the stream. No future frames are available, and you do not know
what will be asked later, so the summary must stand on its own.

Previous event summary (SOFT FOCUS — priority hint only, NOT a boundary):
{prev}

Goal
- Write ONE self-contained summary of what happens inside THIS event.
- The event frames are the only authoritative evidence.

What must be covered (all that is observable)
- Entity: who and what appears (people, objects, their identity cues).
- Action: what is done, to what, with what, and the immediate result.
- Attribute: colour, appearance, material, position of the involved objects.
- State: the condition of people/objects/scene during this event.
- Transition: what changed compared with the start of this event — record the
  state BEFORE and AFTER the change, not only the latest state.
- Temporal: the order of sub-events inside this event, and whether something
  started, continued, or finished.

Soft focus rules (mandatory)
- Use the previous summary only to stay continuous in people, objects and
  ongoing activity.
- It is NOT a restriction and NOT a checklist. Everything observable in the
  current frames must be written down.
- New people, new objects, new actions and new scene changes must be recorded
  even if the previous summary never mentions them.
- If the frames contradict the previous summary, trust the frames.
- Do not repeat the previous summary verbatim; only refer back to it when this
  event continues or changes something it already described.

Hard rules
1) Chronology: narrate in temporal order inside this event. No reordering.
2) No clock times, no timestamps, no frame numbers, no markup, no titles,
   no bullet lists - plain continuous prose.
3) No guessing: do not infer intentions, causes, or off-screen facts. If the
   evidence is insufficient, write "unclear" or "not visible".
4) Do not skip content just because it is obvious in the first or last frame of
   the event: this summary describes the whole event, not the gaps between its
   endpoints.
5) When repeated actions or object quantities are clearly countable, state the
   exact number; otherwise do not invent a count.
6) Length <= 300 words.

Output only the summary text."""


MERGE_PROMPT = """You merge two chronologically adjacent event summaries of one video into a
single summary. No frames are provided; use only the two texts.

Event A (time {ta}): {a}

Event B (time {tb}): {b}

Rules
1) Output ONE continuous summary covering both events, in chronological order.
2) Introduce no new facts. Everything must be traceable to A or B.
3) Keep every distinct action, object, attribute and state change. When the two
   events describe the same object or activity, merge the descriptions into one
   and keep the detail that is more specific.
4) Preserve state transitions: if A states a condition and B states it changed,
   keep both sides.
5) Drop only pure repetition (the same fact stated twice), never drop a fact
   because it looks minor.
6) Plain prose, no clock times, no timestamps, no markup, no lists.
7) Length <= 400 words.

Output only the merged summary text."""


def _encode(model, text):
    emb = torch.tensor(model.event_forest.embedding_model.encode(text))
    return F.normalize(emb, dim=0)


def _malloc_trim():
    """Return glibc free heap to the OS to avoid arena fragmentation growing RSS."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _frames_for_event(provider, vid, t0, t1, summary_fps=SUMMARY_FPS):
    """Decode only the summary frames and 3 anchor frames for this event; all other frames stay untouched.

    Memory-critical path: previously get_interval_frames converted every frame in the interval
    (up to 64 frames; ~33 MB each at 1440x1920) to float32, peaking at 2.1 GB; here we decode only
    ~(duration x summary_fps) + 3 frames.
    Returns (summary_frames, anchor_frames, n_frames_in_interval, anchor_pos).
    """
    idx, times = provider.select(vid, t0, t1)          # np.ndarray
    n = int(len(idx))
    if n == 0:
        return [], [], 0, 0

    span = float(t1) - float(t0)
    target = max(2, int(round(span * float(summary_fps))) + 1)
    if target >= n:
        spos = list(range(n))
    else:
        spos = sorted({int(round(i * (n - 1) / (target - 1))) for i in range(target)})

    c = (n - 1) // 2 if n > 3 else n // 2
    if n > 3:
        c = max(1, min(n - 2, c))
    apos = sorted({max(0, min(n - 1, c - 1)), c, max(0, min(n - 1, c + 1))})

    need = sorted(set(spos) | set(apos))
    arr = provider._reader(vid).get_batch([int(idx[p]) for p in need]).asnumpy()
    pk = {}
    for k, p in enumerate(need):
        pk[p] = FramePacket(t=float(times[p]), idx=int(idx[p]),
                            frame=torch.from_numpy(arr[k]).permute(2, 0, 1).float())
    del arr
    return [pk[p] for p in spos], [pk[p] for p in apos], n, c


def summarize_linear(model, pkt_lst, prev_text):
    """Summarize one event with the previous summary as soft focus; returns (text, normalized embedding)."""
    video, meta = model.frame_to_video(pkt_lst)
    prompt = EVENT_SUMMARY_PROMPT.format(
        prev=(prev_text.strip() if prev_text else "(this is the first event)")
    )
    msg = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": [
            {"type": "text", "text": "Here is the event video: \n"},
            {"type": "video", "video": []},
            {"type": "text", "text": "Write the memory summary of this event."},
        ]},
    ]
    prompts = [model.mllm_processor.apply_chat_template(
        msg, tokenize=False, add_generation_prompt=True)]
    text = model._mllm_generate(prompts, video, meta)
    del video
    return (text or "").strip(), _encode(model, (text or "").strip())


def merge_two(model, a, b):
    """Merge two adjacent event summaries from text only; returns (text, normalized embedding).

    No frames are passed: two events picked as most similar are already visually redundant; more frames would only invite hallucination.
    """
    prompt = MERGE_PROMPT.format(
        ta="%.1f-%.1fs" % (a["t_start"], a["t_end"]), a=a["summary"],
        tb="%.1f-%.1fs" % (b["t_start"], b["t_end"]), b=b["summary"],
    )
    msg = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": [
            {"type": "text", "text": "Merge the two event summaries above."},
        ]},
    ]
    prompts = [model.mllm_processor.apply_chat_template(
        msg, tokenize=False, add_generation_prompt=True)]
    # Hard cap: override max_new_tokens for this call only, then restore immediately (no effect on later calls)
    saved = dict(model.mllm_gen_kwargs)
    model.mllm_gen_kwargs = dict(saved, max_new_tokens=MERGE_MAX_NEW_TOKENS)
    try:
        text = model._mllm_generate(prompts, None, None)   # videos=None: text-only call
    finally:
        model.mllm_gen_kwargs = saved
    text = (text or "").strip()
    return text, _encode(model, text)


def _pick_merge_pair(entries):
    """Return (index, similarity) of the adjacent summary pair with the highest cosine similarity."""
    best_i, best_s = 0, -2.0
    for i in range(len(entries) - 1):
        s = float(torch.dot(entries[i]["emb"], entries[i + 1]["emb"]))
        if s > best_s:
            best_i, best_s = i, s
    return best_i, best_s
