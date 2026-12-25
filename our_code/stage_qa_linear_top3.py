#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""EPR window reconstruction: build NowWindow (8 frames) / STM (31 frames) directly from the raw video.

The sampling grid is computed from video metadata (no prediction_cache anymore):
  fps = VideoReader.get_avg_fps(); n_total = len(VideoReader)
  duration = round(n_total / fps, 3)
  times[k] = k * 0.5            (k = 0 .. floor(duration / 0.5))
  idx[k]   = clip(round(times[k] * fps), 0, n_total - 1)
Its times/idx formula matches the legacy prediction_cache samples (verified against all 1468 all_mc caches).
"""
import os

import numpy as np

import common as C
from oasis.types import FramePacket

_META = {}        # vid -> (duration, fps, n_total)
ASK_TAIL = 1e5    # OVO-Bench uses time>=1e5 to mean "ask at end of video"


def _video_meta(vid):
    m = _META.get(vid)
    if m is None:
        import decord
        vr = decord.VideoReader(os.path.join(C.VIDEO_DIR, vid + ".mp4"))
        n_total = int(len(vr))
        fps = float(vr.get_avg_fps())
        del vr
        if n_total <= 0 or not (fps > 0):
            raise ValueError("invalid video metadata for %s" % vid)
        m = (round(n_total / fps, 3), fps, n_total)
        _META[vid] = m
    return m


def get_duration(vid):
    return _video_meta(vid)[0]


def get_fps(vid):
    return _video_meta(vid)[1]


def _sample_grid(vid):
    """2 fps sampling grid (identical to legacy prediction_cache samples.times/idx)."""
    dur, fps, n_total = _video_meta(vid)
    n_s = int(np.floor(dur / 0.5)) + 1
    times = np.round(np.arange(n_s) * 0.5, 3)
    idx = np.clip(np.round(times * fps).astype(int), 0, n_total - 1)
    return times, idx


def build_short_state(model, vid, dur, t_end=None, frames=None):
    """Rebuild STM/MTM up to t_end (default video end), equivalent to streaming to that moment."""
    times, idx = _sample_grid(vid)

    def pick(t_target):
        k = int(np.argmin(np.abs(times - t_target)))
        return int(idx[k]), float(times[k])

    T = dur if t_end is None else float(t_end)
    nw_t = [max(0.0, T - 3.5 + 0.5 * i) for i in range(8)]   # Now: 8 frames (0.5 s spacing, spans 3.5 s)
    bf_t = [max(0.0, T - 30.0 + 1.0 * i) for i in range(31)]  # STM: 31 frames (1 s spacing)
    picks = [pick(t) for t in nw_t + bf_t]
    uniq = sorted(set(p[0] for p in picks))
    import torch
    if frames is not None and hasattr(frames, "get_many"):
        imgs = frames.get_many(uniq)            # list[CHW float], single get_batch call
        pk = {u: FramePacket(t=None, idx=u, frame=im) for u, im in zip(uniq, imgs)}
    else:
        import decord
        vr = decord.VideoReader(os.path.join(C.VIDEO_DIR, vid + ".mp4"))
        arr = vr.get_batch(uniq).asnumpy()
        del vr
        pk = {u: FramePacket(t=None, idx=u,
                             frame=torch.from_numpy(arr[j]).permute(2, 0, 1).float())
              for j, u in enumerate(uniq)}
    nw = []
    for t, (i, tt) in zip(nw_t, picks[:len(nw_t)]):
        p = FramePacket(t=tt, idx=i, frame=pk[i].frame)
        nw.append(p)
    bf = []
    for t, (i, tt) in zip(bf_t, picks[len(nw_t):]):
        p = FramePacket(t=tt, idx=i, frame=pk[i].frame)
        bf.append(p)
    model.short_memory.now_window = nw
    model.short_memory.buf = bf
    model.short_memory.buf_for_event = []
    return dict(now_window=[round(p.t, 3) for p in nw],
                buf=[round(p.t, 3) for p in bf],
                observed_t=[round(p.t, 3) for p in nw + bf])


def ask_time(q, dur):
    """Align with lqy: t_max = min(video end, ask_t). time>=1e5 or missing -> video end."""
    t = q.get("query_timestamp")
    if t is None:
        return dur
    t = float(t)
    if t >= ASK_TAIL:
        return dur
    return max(0.0, min(t, dur))
