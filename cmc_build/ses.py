"""CLIP [CLS] and trailing-window SES, aligned with linear.py:534-649."""
import numpy as np


def cosine(a, b):
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if min(na, nb) < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def latest_cut(sims, tau):
    # Include i on both sides, just like the reference _depth_scores.
    d = [(max(sims[:i+1]) + max(sims[i:]) - 2*c) / 2
         for i, c in enumerate(sims)]
    threshold = float(np.mean(d)) + tau * (float(np.std(d)) + 1e-8)
    for i in reversed(range(len(d))):
        if d[i] > threshold:
            return i, dict(depth=d[i], threshold=threshold, cosine=sims[i])
    return None


def segment(features, duration, window=16, tau=0.7, max_seconds=0):
    """One feature per whole second in [0,duration). No future frames at flush."""
    if window < 3 or tau < 0 or not np.isfinite(tau) or max_seconds < 0:
        raise ValueError("invalid SES parameters")
    if not np.isfinite(duration) or duration <= 0 or len(features) != int(np.ceil(duration)):
        raise ValueError("expected one feature per 1 Hz sample")
    if not np.isfinite(features).all():
        raise ValueError("non-finite features")
    start, intervals, sims = 0, [], []
    for t in range(len(features)):
        if t > start:
            sims.append(cosine(features[t-1], features[t]))
            sims = sims[-(window-1):]
        hit = latest_cut(sims, tau) if len(sims) == window-1 else None
        if hit:
            i, info = hit
            # Pair i,i+1 closes on its right frame (inclusive). The existing
            # frame provider accepts [start,end), so end is the NEXT 1 Hz tick.
            right = t - window + 1 + i + 1
            end = right + 1
            info.update(right_frame_s=right)
            source = "ses"
        elif max_seconds and t+1-start >= max_seconds:
            end, info, source = t+1, {}, "limit"
        else:
            continue
        intervals.append(dict(start=start, end=min(end, duration), source=source,
                              detected_at=t, **info))
        start = end
        keep = max(0, t-start)
        sims = sims[-keep:] if keep else []
    if start < duration:
        intervals.append(dict(start=start, end=duration, detected_at=duration, source="eof"))
    return intervals


class ClipCLS:
    def __init__(self, path, device):
        import torch
        from transformers import CLIPImageProcessor, CLIPVisionModel
        self.device = device
        self.dtype = torch.float32 if device == "cpu" else torch.float16
        self.processor = CLIPImageProcessor.from_pretrained(str(path), local_files_only=True)
        model, info = CLIPVisionModel.from_pretrained(
            str(path), local_files_only=True, output_loading_info=True)
        missing = [k for k in info["missing_keys"] if not k.endswith("position_ids")]
        if missing:
            raise RuntimeError("Missing CLIP vision weights: " + str(missing[:4]))
        self.model = model.to(device=device, dtype=self.dtype).eval()

    def encode(self, reader, indices, batch=8):
        import torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(indices), batch):
                frames = reader.get_batch([int(j) for j in indices[i:i+batch]]).asnumpy()
                pixels = self.processor(images=list(frames), return_tensors="pt").pixel_values
                cls = self.model(pixel_values=pixels.to(self.device, self.dtype)).last_hidden_state[:, 0]
                out.append(torch.nn.functional.normalize(cls.float(), dim=-1).cpu().numpy())
                del frames, pixels, cls
        return np.concatenate(out)
