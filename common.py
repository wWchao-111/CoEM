#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Common utilities: paths, logging, JSON I/O, and OASIS (VLM + Embedding) construction.

Only what EPR / CMC need is kept (V-JEPA world-model code and prediction_cache removed).
"""
import json
import os
import sys
import time

ROOT = os.environ.get("OASIS_ROOT", "/data/yfg/our/oasis_linear")
OUTPUT = os.path.join(ROOT, "output")
MANIFEST = os.path.join(ROOT, "manifest")
P_QA = os.path.join(OUTPUT, "qa")
P_LOG = os.path.join(OUTPUT, "logs")

VIDEO_DIR = "/data/lqy/OVO-Bench/chunked_videos"
VLM = "/data/yfg/model/Qwen3-VL-8B-Instruct"
EMB = "/data/yfg/model/Qwen3-Embedding-0.6B"

# CLIP path shared by build and retrieval: OASIS_CLIP_PATH first, then probe known locations
CLIP_PATH = next(
    (p for p in (os.environ.get("OASIS_CLIP_PATH", "").strip(),
                 "/data/yfg/model/clip-vit-large-patch14",
                 "/docker_back/public/lqy/model/clip-vit-large-patch14")
     if p and os.path.isdir(p)),
    "/data/yfg/model/clip-vit-large-patch14",
)

OASIS_SRC = "/data/yfg/OASIS/OASIS-main/src"
_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (OASIS_SRC,
           os.path.join(_HERE, "upstream_oasis"),
           os.path.join(_HERE, "cmc_build"),
           os.path.join(_HERE, "our_code"),
           _HERE):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

# ---- OASIS (QA + summary generation) model configuration
MAX_FRAMES_PER_NODE = 16
TPF_LLM = 256
ROOT_LIMIT = 4
RAG_EVENT = 2
RAG_QA = 1

# Repetition suppression for summary generation (build stage only: event summaries / merge)
GEN_REPETITION_PENALTY = 1.08


def apply_summary_gen_kwargs(model, penalty=GEN_REPETITION_PENALTY):
    """Add repetition penalty to build-stage summary generation; QA decoding is untouched."""
    model.mllm_gen_kwargs = dict(model.mllm_gen_kwargs,
                                 repetition_penalty=float(penalty))


def quiet_oasis():
    """Silence OASIS INFO logging (it dumps the full prompt)."""
    import logging
    logging.getLogger("oasis").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
    logging.getLogger("accelerate").setLevel(logging.WARNING)


def ensure_dirs():
    for d in (OUTPUT, P_QA, P_LOG):
        os.makedirs(d, exist_ok=True)


def now():
    return time.strftime("%F %T")


class Log:
    def __init__(self, path, echo=True):
        self.path = path
        self.echo = echo
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg=""):
        line = "[%s] %s" % (now(), msg)
        if self.echo:
            print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def append_jsonl(path, rec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")






def build_oasis(end_text=True):
    """Build OASIS (VLM + Embedding) with the same parameters as the original setup."""
    from oasis.config import OasisConfig
    from oasis.model import OasisModel
    cfg = OasisConfig()
    cfg.mllm.model_path = VLM
    cfg.embedding_model.model_path = EMB
    cfg.event_node.max_frames_per_node = MAX_FRAMES_PER_NODE
    cfg.event_node.tokens_per_frame = TPF_LLM
    cfg.event_forest.root_cnt_limit = ROOT_LIMIT
    cfg.event_forest.rag_event_retrieve_limit = RAG_EVENT
    cfg.event_forest.rag_qa_retrieve_limit = RAG_QA
    cfg.llm.model_path = VLM
    cfg.llm.max_new_tokens = 1024  # 2026-11-16: align with OASIS default (old 300 truncated upper summaries)
    cfg.llm.do_sample = False
    return OasisModel(cfg)
