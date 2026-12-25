"""Offline SES -> the project's existing linear memory schema. No V-JEPA or L1/L2."""
import argparse
import gc
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import traceback

import numpy as np
from ses import ClipCLS, segment

_HERE = Path(__file__).resolve().parent
_PKG = _HERE.parent
for _p in (str(_PKG / "code"), str(_PKG), str(_PKG / "upstream_oasis"), str(_HERE)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
import common as C


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8",
                                     delete=False) as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False)
    os.replace(f.name, path)


class Video:
    """The same 2 Hz grid as common.sample_meta, without a prediction cache."""
    def __init__(self, path, limit=None):
        import decord
        self.reader = decord.VideoReader(str(path), num_threads=2)
        fps = float(self.reader.get_avg_fps())
        if not (fps > 0 and np.isfinite(fps)) or not len(self.reader):
            raise ValueError("empty video or invalid fps")
        self.duration = len(self.reader) / fps
        if limit is not None:
            self.duration = min(limit, self.duration)
        self.times = np.arange(0, self.duration, 0.5)
        self.idx = np.minimum(np.rint(self.times * fps).astype(int), len(self.reader)-1)

    def select(self, vid, t0, t1):
        mask = (self.times >= t0) & (self.times < t1)
        return self.idx[mask], self.times[mask]

    def _reader(self, vid):
        return self.reader


def build_chain(B, model, video, vid, intervals, capacity, summary_fps):
    """Reuse stage_build_linear's frame sampling, prompts, merge and embeddings."""
    model.reset()
    model.event_forest.QA_summary_all = ""
    entries, merges, leaves = [], [], []
    for i, iv in enumerate(intervals):
        t0, t1 = iv["start"], iv["end"]
        frames, anchors, count, pos = B._frames_for_event(video, vid, t0, t1, summary_fps)
        if not frames:
            raise ValueError("empty interval %s" % iv)
        # A one-frame EOF segment needs positive video duration in the VLM.
        if len(frames) == 1:
            p = frames[0]
            frames.append(B.FramePacket(t=min(t1, t0+0.5), idx=p.idx, frame=p.frame))
        text, emb = B.summarize_linear(model, frames, entries[-1]["summary"] if entries else "")
        entry = dict(id="lin_%03d" % i, t_start=t0, t_end=t1, summary=text, emb=emb,
                     frames_idx=[int(p.idx) for p in anchors], frames_t=[float(p.t) for p in anchors])
        entries.append(entry)
        leaves.append(dict(interval=iv, id=entry["id"], summary=text,
                           frames_idx=entry["frames_idx"], frames_t=entry["frames_t"],
                           n_frames=count, anchor_pos=pos))
        del frames, anchors
        while len(entries) > capacity:
            j, sim = B._pick_merge_pair(entries)
            a, b = entries[j:j+2]
            t_m = time.time()
            merged, vec = B.merge_two(model, a, b)
            if not merged:
                merged = (a["summary"] + " " + b["summary"]).strip()
                vec = B._encode(model, merged)
            merges.append(dict(left_id=a["id"], right_id=b["id"], sim=round(sim, 4),
                               t_start=a["t_start"], t_end=b["t_end"],
                               chars_before=len(a["summary"]) + len(b["summary"]),
                               chars_after=len(merged),
                               merge_s=round(time.time() - t_m, 1)))
            entries[j:j+2] = [dict(a, t_end=b["t_end"], summary=merged, emb=vec)]
    nodes = []
    for e in entries:
        vec = e.pop("emb")
        nodes.append(dict(e, embedding=[round(float(x), 6) for x in vec],
                          level=0, children=[], parent=None))
    chain = dict(video=vid, duration=video.duration, nodes=nodes, roots=[e["id"] for e in nodes],
                 merges=merges, layout="linear_event_chain", n_events=len(nodes),
                 n_raw_events=len(intervals), capacity=capacity)
    return chain, leaves


def parse():
    ap = argparse.ArgumentParser(description=__doc__)
    pick = ap.add_mutually_exclusive_group(required=True)
    pick.add_argument("--videos", nargs="+")
    pick.add_argument("--list", type=Path, help="whitespace-separated video IDs")
    ap.add_argument("--dataset", choices=["ovo", "sb"], default="ovo")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--clip", default=os.environ.get("OASIS_CLIP_PATH") or C.CLIP_PATH)
    ap.add_argument("--window", type=int, default=16)
    ap.add_argument("--tau", type=float, default=0.7)
    ap.add_argument("--max-seconds", type=int, default=0, help="0 = no forced cut")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--capacity", type=int, default=32)
    ap.add_argument("--summary-fps", type=float, default=1.0)
    ap.add_argument("--run", default="ses_v1")
    ap.add_argument("--segments-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", a.run):
        ap.error("invalid run name")
    if (a.window < 3 or min(a.batch, a.capacity) < 1 or a.max_seconds < 0 or a.tau < 0
            or a.summary_fps <= 0 or not np.isfinite([a.tau, a.summary_fps]).all()):
        ap.error("invalid parameters")
    return a


def main():
    a = parse()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    ROOT = Path(C.ROOT)
    sb = a.dataset == "sb"
    manifest = ROOT / "manifest" / ("sb_videos.jsonl" if sb else "unique_videos.jsonl")
    base = ROOT / "output" / "sb_videos" if sb else Path(C.VIDEO_DIR)
    out = ROOT / "output" / "similarity" / a.dataset / a.run
    valid = {str(json.loads(l)["video_id"]) for l in manifest.read_text().splitlines() if l.strip()}
    ids = list(dict.fromkeys(a.videos or a.list.read_text(encoding="utf-8-sig").split()))
    if not ids:
        raise SystemExit("Empty selection")
    for v in ids:
        if v not in valid or not re.fullmatch(r"[A-Za-z0-9_.-]+", v):
            raise SystemExit("Unknown video ID: " + v)
        if not (base / (v+".mp4")).is_file():
            raise SystemExit("Missing video: " + v)
    if not Path(a.clip).is_dir():
        raise SystemExit("Missing local CLIP: " + a.clip)
    cfg = dict(method="clip_ses", sample_fps=1, window=a.window, tau=a.tau,
               max_seconds=a.max_seconds, clip=a.clip, capacity=a.capacity,
               summary_fps=a.summary_fps, vlm=C.VLM, embedding=C.EMB)
    conf = out / "config.json"
    if conf.exists() and json.loads(conf.read_text()) != cfg:
        raise SystemExit("Different settings. Select a new --run.")
    seg = lambda v: out / "segments" / (v+".json")
    mem = lambda v: out / "mem_chain" / (v+".json")
    targets = [v for v in ids if not (seg(v) if a.segments_only else mem(v)).is_file()]
    todo = [v for v in targets if not seg(v).is_file()]
    print("selected=%d pending=%d need_SES=%d output=%s" % (len(ids),len(targets),len(todo),out))
    if a.dry_run or not targets:
        return
    if not conf.exists():
        dump(conf, cfg)
    import torch
    errors = []
    if todo:
        encoder = ClipCLS(a.clip, "cuda:0")
        for vid in todo:
            try:
                video = Video(base / (vid+".mp4"))
                feats = encoder.encode(video.reader, video.idx[::2], a.batch)
                events = segment(feats, video.duration, a.window, a.tau, a.max_seconds)
                dump(seg(vid), dict(video=vid, duration=video.duration, intervals=events))
                print("SES", vid, len(events), flush=True)
            except Exception:
                traceback.print_exc()
                errors.append(vid)
            finally:
                video = None
        del encoder
        gc.collect()
        torch.cuda.empty_cache()
    ready = [v for v in targets if seg(v).is_file() and not mem(v).exists()]
    if ready and not a.segments_only:
        import stage_build_linear as B
        C.quiet_oasis()
        model = C.build_oasis()
        C.apply_summary_gen_kwargs(model)
        for vid in ready:
            try:
                video = Video(base / (vid+".mp4"))
                parts = json.loads(seg(vid).read_text())
                if parts["video"] != vid or abs(parts["duration"]-video.duration) > 1e-6:
                    raise ValueError("stale segmentation: " + vid)
                chain, leaves = build_chain(B, model, video, vid, parts["intervals"],
                                            a.capacity, a.summary_fps)
                dump(out / "traces" / (vid+".json"), dict(leaves=leaves, merges=chain["merges"]))
                dump(mem(vid), chain)
                print("memory", vid, chain["n_events"], flush=True)
            except Exception:
                traceback.print_exc()
                errors.append(vid)
            finally:
                video = None
                gc.collect()
                B._malloc_trim()
                torch.cuda.empty_cache()
    if errors:
        raise SystemExit("Failed: " + " ".join(errors))


if __name__ == "__main__":
    main()
