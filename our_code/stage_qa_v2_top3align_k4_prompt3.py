#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""mem_chain (linear event chain) three-level cascade QA evaluation: full run, including questions without memory.

Pipeline: L1 NowWindow only -> L2 STM only -> L3 three-step long-term retrieval (CLIP coarse localization ->
temporal expansion -> summary rerank); each hit node contributes 3 anchor frames as evidence. Prompts and scoring
come from ``mix_lib_ref.py``; window reconstruction and sampling live in ``stage_qa_linear_top3.py``.

Notes:
  1. Default memory source: ``output/similarity/ovo/ses_v1/mem_chain/{vid}.json`` (linear event chain:
     each node = one IntervalRec with 3 KeyframeRec frames).
  2. Videos/questions without a memory file still run: empty memory -> 0 hits, still goes through the
     three-level pipeline (memory_available=False).
  3. Short memory does not replay the whole video: NowWindow (8 frames) / STM (31 frames) are rebuilt
     directly from video metadata.
  4. Three-step retrieval defaults: coarse_n=4 / fine_k=4 (L3 hit count comes from three-step retrieval;
     ``--topk`` only applies to the non-cascade two-stage branch).
  5. L3 retrieval text = raw question (``retrieve_text=bp["question"]``).
"""
import argparse
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.nn.functional as F

import common as C
import mix_lib_ref as M
import stage_qa_linear_top3 as SQ    # window reconstruction (sampled from video metadata; Now 8 / STM 31)

Q_DIR = os.path.join(C.OUTPUT, "similarity", "ovo", "ses_v1", "mem_chain")
ANS_PATH = os.path.join(C.P_QA, "chain_answers.jsonl")


class LazyFrames:
    """Random-access frame list by frame index: supports [] only, never loads the whole video into memory."""

    def __init__(self, video_path):
        import decord
        self._r = decord.VideoReader(video_path)
        self._n = len(self._r)

    def __len__(self):
        return self._n

    def __getitem__(self, i):
        # OASIS frame_to_video calls pkt.frame.unsqueeze(0), so this must be a CHW torch tensor;
        # never return numpy directly (2026-11-28: numpy made every retrieval-triggered question crash in Stage-2)
        f = self._r.get_batch([int(i)]).asnumpy()[0]
        return torch.from_numpy(f).permute(2, 0, 1).float()

    def get_many(self, idxs):
        """Batch frame fetch: one get_batch call, reused by build_short_state."""
        idxs = [int(i) for i in idxs]
        arr = self._r.get_batch(idxs).asnumpy()
        return [torch.from_numpy(a).permute(2, 0, 1).float() for a in arr]

    def close(self):
        try:
            self._r.release()
        except Exception:
            pass


def load_chain_mem(vid, embedding_model, mem_dir=Q_DIR):
    """mem_chain json -> LoadedLinearMemory; missing or empty file returns empty memory."""
    path = os.path.join(mem_dir, vid + ".json")
    if not (os.path.isfile(path) and os.path.getsize(path) > 0):
        return M.LoadedLinearMemory(path="", sample_id=vid, global_summary="")

    with open(path, encoding="utf-8") as f:
        o = json.load(f)

    kfs = {}
    ivs = []
    for n in o.get("nodes") or []:
        kids = []
        for k, (fidx, ft) in enumerate(zip(n.get("frames_idx") or [],
                                           n.get("frames_t") or [])):
            kid = "%s_k%d" % (n["id"], k)
            kfs[kid] = M.KeyframeRec(kid=kid, i=k, t=float(ft), idx=int(fidx))
            kids.append(kid)
        ivs.append(M.IntervalRec(
            id=str(n["id"]), text=(n.get("summary") or "").strip(),
            t_start=float(n["t_start"]), t_end=float(n["t_end"]), kids=kids))

    if ivs:
        # Same as lqy load_linear_memory: re-encode summaries with the same embedding model and normalize
        emb = torch.as_tensor(embedding_model.encode(
            [iv.text if iv.text else " " for iv in ivs], show_progress_bar=False))
        if emb.ndim == 1:
            emb = emb.unsqueeze(0)
        emb = F.normalize(emb.float(), dim=-1)
        for iv, e in zip(ivs, emb):
            iv.embedding = e

    return M.LoadedLinearMemory(path=path, sample_id=vid,
                                global_summary=o.get("global_summary") or "",
                                keyframes=kfs, intervals=ivs)


def bucket_of(response, err, n_opts=None):
    if err:
        return "error"
    _, ok = M.parse_answer_letter(response, n_opts)
    return "parsed" if ok else "unparsed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(C.MANIFEST, "all_mc_questions.jsonl"))
    ap.add_argument("--mem_dir", default=Q_DIR)
    ap.add_argument("--videos", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true",
                    help="rerun all questions; old result file is archived first (no duplicate records)")
    ap.add_argument("--retry_errors", action="store_true",
                    help="when resuming, also redo rows with non-empty error (skipped by default)")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--topk", type=int, default=2)
    ap.add_argument("--cascade", action="store_true",
                    help="three-level cascade evaluation: L1 Now -> L2 STM -> L3 long-term retrieval")
    ap.add_argument("--coarse_n", type=int, default=4)
    ap.add_argument("--fine_k", type=int, default=4)
    ap.add_argument("--no_expand", action="store_true")
    ap.add_argument("--vlm_7b", action="store_true",
                    help="also use Qwen2.5-VL-7B-Instruct as the answering model")
    ap.add_argument("--out_name", default="chain_answers.cascade_v2.jsonl",
                    help="result file name (under output/qa/); use it to distinguish memory libraries")
    args = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.gpu)
    if args.vlm_7b:
        import vlm7b_compat  # noqa: F401  swap model before build_oasis
    global ANS_PATH
    if args.cascade:
        ANS_PATH = os.path.join(C.P_QA, args.out_name)

    C.ensure_dirs()
    C.quiet_oasis()
    say = C.Log(os.path.join(C.P_LOG, "stage_qa_chain.log"))

    qs = [json.loads(l) for l in open(args.manifest, encoding="utf-8")]
    if args.videos:
        want = set(args.videos)
        qs = [q for q in qs if str(q["video_id"]) in want]

    if args.force and os.path.exists(ANS_PATH):
        arch = "%s.preforce-%s" % (ANS_PATH, time.strftime("%Y%m%d-%H%M%S"))
        os.replace(ANS_PATH, arch)
        C.append_jsonl(os.path.join(C.P_LOG, "force_archive.jsonl"),
                       dict(ts=C.now(), archived=arch, target=ANS_PATH))
        say("--force: old results archived -> %s" % arch)

    rows = []
    if os.path.exists(ANS_PATH):
        seen, dup = {}, 0
        for l in open(ANS_PATH, encoding="utf-8"):
            try:
                r = json.loads(l)
            except Exception:
                continue
            if r.get("question_id") in seen:
                dup += 1
            seen[r.get("question_id")] = r
        rows = list(seen.values())
        if dup:
            say("WARN %d duplicate question_ids in result file (deduped by keeping last)" % dup)
    if args.retry_errors:
        done = {r.get("question_id") for r in rows if not r.get("error")}
    else:
        done = {r.get("question_id") for r in rows}
    todo = [q for q in qs if q["question_id"] not in done]
    todo.sort(key=lambda q: (str(q["video_id"]), float(q.get("query_timestamp") or 0), q["question_id"]))
    if args.limit:
        todo = todo[: args.limit]
    if args.cascade:
        say("Todo %d questions (done %d / total %d) | coarse_n=%d, fine_k=%d" % (
            len(todo), len(done), len(qs), args.coarse_n, args.fine_k))
    else:
        say("Todo %d questions (done %d / total %d) | topk=%d" % (len(todo), len(done), len(qs), args.topk))
    if not todo:
        return

    say("Loading OASIS (VLM + Embedding, once)")
    t0 = time.time()
    model = C.build_oasis()
    # 2026-12-14: upstream mllm_gen_kwargs enables output_hidden_states=True, but _mllm_generate
    # only reads sequences -- hidden states are never used, yet memory grows at GB/s until OOM.
    model.mllm_gen_kwargs["output_hidden_states"] = False
    # 2026-12-14: cap max_new_tokens at 1024; a single runaway call can consume ~50 GB host memory
    # and be OOM-killed by the kernel (observed on MCU_sample_33#002). Truncated questions lacking
    # <answer> escalate to L2/L3 instead of crashing.
    try:
        model.mllm_gen_kwargs["max_new_tokens"] = min(
            int(model.mllm_gen_kwargs.get("max_new_tokens") or 1024), 1024)
    except Exception:
        model.mllm_gen_kwargs["max_new_tokens"] = 1024
    say("  loaded %.0fs | GPU memory %.2f GiB" % (time.time() - t0,
                                       torch.cuda.memory_allocated() / 2 ** 30))
    if args.cascade:
        from cascade_qa_v2 import CascadeV2QA
        qa = CascadeV2QA(model, event_retrieve_limit=args.topk, flank_frames=3,
                        coarse_n=args.coarse_n, fine_k=args.fine_k,
                        expand=not args.no_expand)
    else:
        qa = M.LinearQueryTwoStageQA(model, event_retrieve_limit=args.topk, flank_frames=3)
    emb_model = model.event_forest.embedding_model

    torch.cuda.reset_peak_memory_stats("cuda")
    cur_vid, cur_t, short_info, frames, dur, nat_fps = None, None, None, None, 0.0, 2.0
    n_ok = n_mem = 0

    for i, q in enumerate(todo):
        vid = str(q["video_id"])
        try:
            if vid != cur_vid:
                if frames is not None:
                    frames.close()
                dur = SQ.get_duration(vid)
                vpath = os.path.join(C.VIDEO_DIR, vid + ".mp4")
                frames = LazyFrames(vpath) if os.path.exists(vpath) else None
                nat_fps = SQ.get_fps(vid)
                cur_vid, cur_t = vid, None
                has = os.path.isfile(os.path.join(args.mem_dir, vid + ".json"))
                if has:
                    n_mem += 1
                say("  [%s] duration %.0fs | memory %s | frames %d | native %.2ffps" % (
                    vid, dur, "yes" if has else "no",
                    len(frames) if frames else 0, nat_fps))

            # Rebuild windows at the question time (2026-12-13 fix, same as stage_qa_chain.py)
            t_max = float(SQ.ask_time(q, dur))
            if cur_t is None or abs(t_max - cur_t) > 1e-6:
                short_info = SQ.build_short_state(model, vid, dur, t_max, frames=frames)
                cur_t = t_max

            mem = load_chain_mem(vid, emb_model, args.mem_dir)
            bp = dict(question=q["question"], options=q.get("options"),
                      gt=q["ground_truth"], type="multiple_choice",
                      task=q.get("task"), time=q.get("query_timestamp"))
            ask_t = q.get("query_timestamp")
            ask_t = None if ask_t is None or float(ask_t) >= 1e5 else float(ask_t)

            t_q = time.time()
            err = None
            try:
                resp, meta = qa.process_query(
                    M.build_query(bp), M.build_query_flank4(bp), mem,
                    retrieve_text=bp["question"], frame_lst=frames,
                    fps=nat_fps, ask_t=ask_t)
            except Exception as e:
                import traceback
                tb = traceback.format_exc()
                traceback.print_exc()
                resp, meta, err = "", {}, "%s: %s" % (type(e).__name__, e)
                err_tb = tb[-400:]
            else:
                err_tb = None

            pred = M.extract_answer(resp) or resp
            judged = M.judge_answer(bp, pred)
            correct = bool(judged.get("correct"))
            n_ok += int(correct)
            row = dict(
                question_id=q["question_id"], video_id=vid, task=q.get("task"),
                memory_available=bool(mem.intervals),
                n_intervals=len(mem.intervals),
                tool_called=bool(meta.get("tool_called")),
                retrieved_ids=[h.get("id") for h in (meta.get("retrieved_intervals") or [])],
                n_retrieved_frames=meta.get("n_retrieved_frames"),
                stage1=meta.get("stage1") or "",
                cascade_stage=meta.get("stage"),
                retrieval3=meta.get("retrieval3"),
                response=resp, error=err, err_tb=err_tb,
                predicted_option=pred, ground_truth=str(q.get("ground_truth")),
                correct=correct, bucket=bucket_of(resp, err, len(bp.get("options") or []) or None),
                qa_latency=round(time.time() - t_q, 2))
            C.append_jsonl(ANS_PATH, row)
            say("[%d/%d] %-6s %-4s %s gt=%s pred=%s %s %.1fs" % (
                i + 1, len(todo), vid, q.get("task"),
                "OK " if correct else "MISS", row["ground_truth"],
                pred or "-", "ERR" if err else "", row["qa_latency"]))
        except Exception as e:
            import traceback
            traceback.print_exc()
            C.append_jsonl(ANS_PATH, dict(question_id=q["question_id"], video_id=vid,
                                          error="%s: %s" % (type(e).__name__, e),
                                          correct=False, bucket="error"))
            say("  FAIL question %s: %s" % (q["question_id"], e))
        finally:
            torch.cuda.empty_cache()

    if frames is not None:
        frames.close()
    say("Done %d questions, correct %d; videos with memory %d; peak GPU memory %.2f GiB" % (
        len(todo), n_ok, n_mem, torch.cuda.max_memory_allocated() / 2 ** 30))


if __name__ == "__main__":
    main()
