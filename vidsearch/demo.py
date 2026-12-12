"""Step 7: the AI Video Investigator demo.

Upload (or pick) a video, it is indexed once with both models:
    SigLIP  one embedding per second   -> frame evidence s(t)
    X-CLIP  one embedding per 4-s clip -> activity evidence a(t)
then every typed query is answered in milliseconds with exactly the system from Step 4:
    fused f(t) = alpha * z(s) + (1 - alpha) * z(a); top-1 from threshold proposals,
    ranks 2-5 from sliding windows (the hybrid), using the settings saved in step4_summary.json.

The search logic (predict_segments) is plain numpy and is the same code path the benchmark used.
The app only shows moments whose score is at least MIN_SCORE (above the video's average evidence).
torch / transformers / gradio are imported lazily.
"""
import contextvars
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from . import curves as cv
from . import fusion as fu
from . import scene_tags as st
from . import xclip_features as xf

DEFAULT_CONFIG = {
    "alpha_top1": 0.5, "threshold_params": {"thr": 0.0, "smooth_k": 5, "rank": "mean"},
    "alpha_ranks_2_5": 0.5, "windows_params": {"ctx": 0.25, "smooth_k": 3, "min_len": 4, "max_frac": 0.6},
    "activity_model": "microsoft/xclip-base-patch16-zero-shot", "activity_variant": "plain",
    "frame_model": "google/siglip-base-patch16-224", "clip_sec": 4.0,
}
MIN_SCORE = 0.0      # the app hides moments scoring below this (0 = the video's average evidence)


def load_final_config(summary_path=None, frame_model=None):
    """Final configuration chosen on val in Step 4 (falls back to defaults if not found)."""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if summary_path and Path(summary_path).exists():
        cfg.update(json.load(open(summary_path)).get("final_config", {}))
    if frame_model:
        cfg["frame_model"] = frame_model
    if "siglip" not in str(cfg.get("frame_model", "")).lower() or "/" not in str(cfg["frame_model"]):
        cfg["frame_model"] = DEFAULT_CONFIG["frame_model"]
    return cfg


def find_model_name(feat_dir, keyword="siglip"):
    """Look for the model name notebook 01 stored next to its features (any JSON string)."""
    for p in sorted(Path(feat_dir).rglob("*.json")):
        try:
            found = []

            def walk(o):
                if isinstance(o, dict):
                    for v in o.values():
                        walk(v)
                elif isinstance(o, list):
                    for v in o:
                        walk(v)
                elif isinstance(o, str) and keyword in o.lower() and "/" in o and len(o) < 100:
                    found.append(o)
            walk(json.load(open(p)))
            if found:
                return found[0]
        except Exception:  # noqa: BLE001
            continue
    return None


def load_qid_table(feat_dir, qids, skip_prefix="xclip_"):
    """{qid: vector} for cached query embeddings (e.g. notebook 01's SigLIP text features)."""
    qids = set(qids)
    for p in sorted(Path(feat_dir).rglob("*.npz")):
        if p.name.startswith(skip_prefix):
            continue
        for m in cv._mappings(np.load(p, allow_pickle=False)):
            hit = set(m) & qids
            if hit and len(hit) >= 0.8 * len(qids) and all(np.ndim(m[q]) == 1 for q in list(hit)[:20]):
                return {q: np.asarray(m[q], np.float32) for q in hit}
    return None


# --------------------------------------------------------------------------- search (numpy)
def _pad(segs, k=fu.K):
    P = np.full((1, k, 2), np.nan)
    segs = list(segs)[:k]
    if segs:
        P[0, :len(segs)] = segs
    return P


def predict_segments(s, a, cfg, duration, k=fu.K):
    """Top-k moments for one query on one video, exactly as in the Step 4 benchmark."""
    f_top = cv.fuse(s, a, cfg["alpha_top1"])
    f_rest = cv.fuse(s, a, cfg["alpha_ranks_2_5"])
    seg_t, _ = cv.threshold_proposals(f_top, **cfg["threshold_params"])
    seg_w, _ = cv.window_proposals(f_rest, **cfg["windows_params"])
    P = fu.hybrid(_pad(cv.to_seconds(seg_t, duration, len(f_top))),
                  _pad(cv.to_seconds(seg_w, duration, len(f_rest))), k=k)[0]
    segs = [(float(x0), float(x1)) for x0, x1 in P if not np.isnan(x0)]
    z = cv.zscore(f_top)
    scores = [round(cv.seg_mean(z, x0, x1), 2) for x0, x1 in segs]
    return segs, scores, f_top


def filter_by_score(segs, scores, min_score=MIN_SCORE):
    """Keep only moments scoring at least min_score, in their original rank order."""
    kept = [(sg, sc) for sg, sc in zip(segs, scores) if sc >= min_score]
    return [sg for sg, _ in kept], [sc for _, sc in kept]


def cut_clips(video_path, segments, out_dir, pad=0.0):
    """One browser-playable mp4 per segment (H.264, no audio). Returns the paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    paths = []
    for i, (s0, s1) in enumerate(segments):
        out = out_dir / f"moment_{i + 1}_{s0:.0f}-{s1:.0f}s_{int(time.time() * 1000) % 100000}.mp4"
        start, dur = max(0.0, s0 - pad), max(0.5, s1 - s0 + 2 * pad)
        if ffmpeg:
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-i", str(video_path),
                            "-t", f"{dur:.2f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                            "-pix_fmt", "yuv420p", "-an", str(out)], check=False)
        paths.append(str(out) if out.exists() and out.stat().st_size > 0 else None)
    return paths


PLOT_COLORS = {"frame": "#7f9bb8", "activity": "#a8957a", "fused": "#d9931f", "moment": "#d9931f",
               "gt": "#3fa36b", "ink": "#6b7480"}


def plot_search(s, a, f, segs, scores, query, gt=None, transparent=False):
    """Evidence over time: frame s(t), activity a(t) and fused f(t), with the returned moments shaded
    (rank above each; #1 strongest) and the ground truth outlined in green when known.
    transparent=True blends into the app's light and dark themes (no title: the query is on screen)."""
    from matplotlib.figure import Figure          # no pyplot: no global state, works in any backend
    c = PLOT_COLORS
    s, a = cv.align(s, a)
    t = np.arange(len(f)) + 0.5
    fig = Figure(figsize=(10, 3.0))
    ax = fig.subplots()
    for i, (x0, x1) in enumerate(segs):
        ax.axvspan(x0, x1, color=c["moment"], alpha=0.24 if i == 0 else 0.08, lw=0,
                   label="returned moments" if i == 0 else None)
        ax.text((x0 + x1) / 2, 3.45 - 0.45 * (i % 2 if i else 0), f"{i + 1}", ha="center", va="center",
                fontsize=9 if i == 0 else 8, fontweight="bold" if i == 0 else "normal", color=c["moment"])
    if gt is not None:
        ax.axvspan(gt[0], gt[1], facecolor="none", edgecolor=c["gt"], lw=1.6, label="ground truth")
    ax.plot(t, cv.zscore(s), color=c["frame"], lw=1.2, label="frame (SigLIP)")
    ax.plot(t, cv.zscore(a), color=c["activity"], lw=1.2, label="activity (X-CLIP)")
    ax.plot(t, cv.zscore(f), color=c["fused"], lw=2.4, label="fused")
    ax.axhline(0, color=c["ink"], lw=0.6, alpha=0.4)
    ax.set_ylim(-3, 4); ax.set_xlim(0, max(len(f), 1))
    ax.set_xlabel("time (s)"); ax.set_ylabel("evidence (z-score)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(c["ink"]); ax.spines[side].set_alpha(0.5)
    ax.tick_params(colors=c["ink"], labelsize=8)
    ax.xaxis.label.set_color(c["ink"]); ax.yaxis.label.set_color(c["ink"])
    ax.xaxis.label.set_fontsize(9); ax.yaxis.label.set_fontsize(9)
    leg = ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=5, frameon=False,
                    handlelength=1.6, borderaxespad=0.2)
    for txt in leg.get_texts():
        txt.set_color(c["ink"])
    if transparent:
        fig.patch.set_alpha(0); ax.set_facecolor("none")
    else:
        fig.suptitle(f"\u201c{query}\u201d", fontsize=10, color="#1d232b", x=0.01, ha="left")
    fig.tight_layout()
    return fig



# --------------------------------------------------------------------------- models
def _tensor(out, *names):
    """A feature tensor from either a plain tensor or a HF ModelOutput."""
    import torch
    if torch.is_tensor(out):
        return out
    for n in names + ("pooler_output",):
        v = getattr(out, n, None)
        if v is not None:
            return v
    return out[0]


class FrameEncoder:
    """SigLIP image/text embeddings, L2-normalised, as numpy arrays."""

    def __init__(self, model_name="google/siglip-base-patch16-224", device=None, fp16=True,
                 text_padding="max_length", model=None, processor=None):
        import torch
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if model is None or processor is None:
            from transformers import AutoModel, AutoProcessor
            model = model or AutoModel.from_pretrained(model_name)
            processor = processor or AutoProcessor.from_pretrained(model_name)
        self.model = model.eval().to(self.device)
        if fp16 and self.device.startswith("cuda"):
            self.model = self.model.half()
        self.proc = processor
        self.dtype = next(self.model.parameters()).dtype
        self.model_name = model_name
        self.text_padding = text_padding        # "max_length" (SigLIP's training setup) or "longest"

    def preprocess(self, frames_bgr, batch=64):
        """SigLIP's own image preprocessing (CPU): BGR frames -> float32 pixel values (N, 3, H, W)."""
        out = []
        for i in range(0, len(frames_bgr), batch):
            rgb = [f[:, :, ::-1].copy() for f in frames_bgr[i:i + batch]]
            out.append(self.proc(images=rgb, return_tensors="pt")["pixel_values"].float().numpy())
        return np.concatenate(out) if out else np.zeros((0, 3, 224, 224), np.float32)

    def encode_pixels(self, pixel_values, batch=64):
        """Preprocessed pixel values -> L2-normalised image embeddings (N, D) float32."""
        torch, out = self.torch, []
        with torch.no_grad():
            for i in range(0, len(pixel_values), batch):
                px = torch.from_numpy(np.ascontiguousarray(pixel_values[i:i + batch])).to(self.device, self.dtype)
                out.append(_tensor(self.model.get_image_features(pixel_values=px), "image_embeds").float())
        e = torch.cat(out).cpu().numpy()
        return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-8)

    def encode_frames(self, frames_bgr, batch=64):
        return self.encode_pixels(self.preprocess(frames_bgr, batch), batch)

    def encode_text(self, texts):
        torch = self.torch
        with torch.no_grad():
            pad = "max_length" if self.text_padding == "max_length" else True
            t = self.proc(text=list(texts), padding=pad, truncation=True, max_length=64,
                          return_tensors="pt").to(self.device)
            kw = {"input_ids": t["input_ids"]}
            if "attention_mask" in t:
                kw["attention_mask"] = t["attention_mask"]
            e = _tensor(self.model.get_text_features(**kw), "text_embeds").float().cpu().numpy()
        return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-8)


class VideoSearch:
    """Index videos once with both models, then answer queries with the Step 4 configuration."""

    def __init__(self, cfg, frame_encoder, xclip_scorer, clip_dir="/tmp/demo_clips"):
        self.cfg, self.fe, self.xs, self.clip_dir = cfg, frame_encoder, xclip_scorer, Path(clip_dir)

    def index(self, path, progress=None):
        """Embed a video with both models. Cached per file, so re-picking a video is instant.
        progress: optional callable(fraction, description)."""
        p = Path(path)
        key = (str(p.resolve()), p.stat().st_size, p.stat().st_mtime) if p.exists() else str(path)
        cache = self.__dict__.setdefault("_cache", {})
        if key in cache:
            return cache[key]
        say = progress or (lambda f, d: None)
        t0 = time.time()
        say(0.05, "Reading frames")
        frames, _, duration = st.decode_1fps(path)
        say(0.25, "Frame evidence (SigLIP)")
        siglip = self.fe.encode_frames(frames)
        t1 = time.time()
        say(0.45, "Activity evidence (X-CLIP)")
        v = xf.load_video_clips(path, self.xs.frames_per_clip, self.cfg["clip_sec"], 1.0, self.xs.size)
        emb, _ = self.xs.score_video(v["frames"], v["idx"], [])
        emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
        t2 = time.time()
        say(1.0, "Ready")
        idx = {"path": str(path), "duration": float(duration), "n_sec": int(v["n_sec"]),
                "siglip": siglip, "xclip": emb, "starts": v["starts"],
                "timing": {"frame_s": round(t1 - t0, 2), "activity_s": round(t2 - t1, 2),
                           "total_s": round(t2 - t0, 2),
                           "s_per_video_minute": round((t2 - t0) / max(duration / 60, 1e-9), 2)}}
        if len(cache) >= 12:
            cache.pop(next(iter(cache)))
        cache[key] = idx
        return idx

    def curves(self, idx, query):
        s = idx["siglip"] @ self.fe.encode_text([query])[0]
        ta = self.xs.encode_text([query]).cpu().numpy()[0]
        ta = ta / max(np.linalg.norm(ta), 1e-8)
        a = xf.clip_to_curve(idx["xclip"] @ ta, idx["starts"], self.cfg["clip_sec"], idx["n_sec"])
        return s.astype(np.float64), a

    def search(self, idx, query, k=fu.K, clips=True, min_score=None):
        """min_score: drop moments scoring below it before cutting clips (None keeps all, as in the benchmark)."""
        t0 = time.time()
        s, a = self.curves(idx, query)
        segs, scores, f = predict_segments(s, a, self.cfg, idx["duration"], k)
        n_all = len(segs)
        if min_score is not None:
            segs, scores = filter_by_score(segs, scores, min_score)
        ms = 1000 * (time.time() - t0)
        paths = cut_clips(idx["path"], segs, self.clip_dir) if clips else [None] * len(segs)
        return {"segments": segs, "scores": scores, "clips": paths, "s": s, "a": a, "f": f,
                "query_ms": round(ms, 1), "n_hidden": n_all - len(segs)}


# --------------------------------------------------------------------------- demo videos
SUGGESTIONS = {
    "robbery": ["a person points a gun at someone", "a person runs out of the store"],
    "fighting": ["two people fighting", "a person falls to the ground"],
    "shoplifting": ["a person hides something in their clothes", "a person walks out of the store"],
    "burglary": ["a person breaks into a house", "a person climbs through a window"],
    "roadaccidents": ["a car crashes into another car", "a person is hit by a car"],
    "assault": ["a person attacks someone", "a person falls to the ground"],
    "vandalism": ["a person breaks a window", "a person damages a car"],
    "stealing": ["a person takes something and runs away", "a person opens a car door"],
    "arson": ["a person sets a fire", "smoke rises"],
    "explosion": ["an explosion", "people run away"],
}
GENERIC = ["a person walks into the room", "a person runs away", "two people fighting", "a car drives past"]


def find_extra_videos(root, exclude_dir=None, limit=8, max_minutes=10):
    """Short .mp4 videos attached besides Charades (e.g. UCF-Crime), with example queries."""
    out = []
    exclude = str(exclude_dir) if exclude_dir else None
    for p in sorted(Path(root).rglob("*.mp4")):
        if exclude and str(p).startswith(exclude):
            continue
        cap = cv2.VideoCapture(str(p))
        fps, n = cap.get(cv2.CAP_PROP_FPS) or 0, cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        if fps <= 0 or n <= 0 or n / fps > 60 * max_minutes:
            continue
        name = p.stem.lower()
        sugg = next((v for k, v in SUGGESTIONS.items() if k in name or k in str(p.parent).lower()), GENERIC)
        out.append({"label": f"{p.stem}  ({n / fps / 60:.1f} min)", "path": str(p), "queries": sugg})
        if len(out) >= limit:
            break
    return out


# --------------------------------------------------------------------------- app
CSS = """
.gradio-container {max-width: 1200px !important; margin: 0 auto !important; font-variant-numeric: tabular-nums;}
footer {display: none !important;}
#vi-header {padding: 28px 2px 20px; border-bottom: 1px solid var(--border-color-primary); margin-bottom: 4px;}
#vi-header h1 {font-size: 1.8rem; font-weight: 600; letter-spacing: -0.015em; margin: 0; line-height: 1.2;}
#vi-header p {margin: 8px 0 0; color: var(--body-text-color-subdued); max-width: 68ch; line-height: 1.5;}
.vi-h {display: flex; align-items: baseline; gap: 8px; margin: 22px 0 2px; font-size: 1rem; font-weight: 600;}
.vi-h .n {color: var(--color-accent); font-weight: 600;}
.vi-h .sub {color: var(--body-text-color-subdued); font-weight: 400; font-size: 0.88rem;}
.vi-status {color: var(--body-text-color-subdued); font-size: 0.92rem; min-height: 1.5em; padding: 2px 2px;}
.vi-status b {color: var(--body-text-color); font-weight: 600;}
.vi-busy::before {content: ""; display: inline-block; width: 8px; height: 8px; border-radius: 50%;
                  background: var(--color-accent); margin-right: 8px; vertical-align: 1px;
                  animation: vi-pulse 1s ease-in-out infinite;}
@keyframes vi-pulse {50% {opacity: 0.25;}}
@media (prefers-reduced-motion: reduce) {.vi-busy::before {animation: none;}}
table.vi-results {width: 100%; border-collapse: collapse; font-size: 0.93rem;}
table.vi-results th {text-align: left; font-weight: 500; font-size: 0.8rem; color: var(--body-text-color-subdued);
                     padding: 6px 12px; border-bottom: 1px solid var(--border-color-primary);}
table.vi-results td {padding: 10px 12px; border-bottom: 1px solid var(--border-color-primary); white-space: nowrap;}
table.vi-results tr.top td {font-weight: 600;}
table.vi-results tr.top td:first-child {box-shadow: inset 3px 0 0 var(--color-accent);}
table.vi-results td.num {color: var(--body-text-color-subdued);}
.vi-bar {display: inline-block; width: 64px; height: 6px; border-radius: 3px; margin-right: 10px;
         vertical-align: middle; overflow: hidden; background: var(--border-color-primary);}
.vi-bar > span {display: block; height: 100%; background: var(--color-accent);}
.vi-note, .vi-empty {color: var(--body-text-color-subdued); font-size: 0.86rem; padding: 10px 2px; line-height: 1.5;}
.vi-caption {color: var(--body-text-color-subdued); font-size: 0.82rem; padding: 0 2px;}
#vi-pick {background: transparent !important; border: none !important; padding: 0 !important;}
#vi-pick .wrap {gap: 6px !important;}
#vi-pick label {min-width: 48px; justify-content: center; border-radius: 6px !important;
                padding: 6px 14px !important; font-weight: 500;}
#vi-pick input[type="radio"] {display: none !important;}
#vi-pick label.selected, #vi-pick label:has(input:checked) {background: var(--color-accent) !important;
                border-color: var(--color-accent) !important; color: #ffffff !important;}
"""

HEADER = """<div id="vi-header"><h1>AI Video Investigator</h1>
<p>Describe a moment in plain language and jump to where it happens. Each video is read by two models:
SigLIP for what is visible in every frame, and X-CLIP for motion across short clips.</p></div>"""


def _heading(n, title, sub=""):
    sub = f"<span class='sub'>{sub}</span>" if sub else ""
    return f"<div class='vi-h'><span class='n'>{n}</span><span>{title}</span>{sub}</div>"


def fmt_time(x):
    """Seconds as m:ss.s, e.g. 8.0 -> 0:08.0."""
    m = int(x // 60)
    return f"{m}:{x - 60 * m:04.1f}"


def _status(text, busy=False):
    return f"<div class='vi-status{' vi-busy' if busy else ''}'>{text}</div>"


EMPTY_RESULTS = "<div class='vi-empty'>Results appear here after you search.</div>"


def gt_key(path, query):
    """Ground truth is looked up by file name, so it survives Gradio copying files to its cache."""
    return (Path(str(path)).name, str(query).strip().lower())


def result_table(segs, scores, gt=None, n_hidden=0):
    """The returned moments as a table: time range, length, evidence score (bar), IoU when GT is known."""
    if not segs:
        return ("<div class='vi-empty'>No part of the video stands out for this query: every candidate scored "
                "below the video's average. Try describing the moment differently.</div>")
    top = max(max(scores), 1e-6)
    head = "<th>Rank</th><th>Time</th><th>Length</th><th>Evidence</th>" + ("<th>IoU</th>" if gt else "")
    rows = []
    for i, ((x0, x1), sc) in enumerate(zip(segs, scores)):
        bar = f"<span class='vi-bar'><span style='width:{100 * max(sc, 0) / top:.0f}%'></span></span>"
        iou = ""
        if gt is not None:
            v = fu.iou_array(np.array([[[x0, x1]]]), np.array([gt]))[0, 0]
            iou = f"<td class='num'>{v:.2f}</td>"
        rows.append(f"<tr class='{'top' if i == 0 else ''}'><td>{i + 1}</td>"
                    f"<td>{fmt_time(x0)} – {fmt_time(x1)}</td><td class='num'>{x1 - x0:.1f} s</td>"
                    f"<td>{bar}<span class='num'>{sc:+.2f}</span></td>{iou}</tr>")
    note = ""
    if n_hidden:
        note = (f"<div class='vi-note'>{n_hidden} weaker candidate{'s' if n_hidden != 1 else ''} below the "
                f"video's average {'were' if n_hidden != 1 else 'was'} hidden.</div>")
    return f"<table class='vi-results'><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>{note}"


def result_cards(segs, scores, gt=None):
    """Older name for result_table (kept so existing callers keep working)."""
    return result_table(segs, scores, gt)


def run_timed(fn, tick=0.5):
    """Run fn() in a background thread. Yields ("tick", elapsed_s) while it runs,
    then ("done", result, elapsed_s). Exceptions from fn are re-raised."""
    box = {}

    def work():
        try:
            box["out"] = fn()
        except Exception as e:  # noqa: BLE001
            box["err"] = e
    ctx = contextvars.copy_context()             # Gradio's request context (ZeroGPU uses it per visitor)
    th = threading.Thread(target=lambda: ctx.run(work), daemon=True)
    t0 = time.time()
    th.start()
    while True:
        th.join(tick)
        if not th.is_alive():
            break
        yield ("tick", time.time() - t0)
    if "err" in box:
        raise box["err"]
    yield ("done", box["out"], time.time() - t0)


def _make(cls, required, optional):
    """Create a component with optional styling arguments, dropping them on older/newer Gradio."""
    try:
        return cls(**required, **optional)
    except TypeError:
        return cls(**required)


def _on(event, fn, inputs, outputs):
    """Attach a handler with Gradio's own progress timer hidden (the app shows its own)."""
    try:
        return event(fn, inputs, outputs, show_progress="hidden")
    except (TypeError, ValueError):
        return event(fn, inputs, outputs)


def make_theme(gr):
    """Quiet neutrals with one evidence-marker accent (ochre), IBM Plex Sans; light and dark variants."""
    try:
        font = [gr.themes.GoogleFont("IBM Plex Sans"), "ui-sans-serif", "system-ui", "sans-serif"]
        theme = gr.themes.Base(primary_hue="amber", neutral_hue="slate", radius_size="sm", font=font)
    except Exception:  # noqa: BLE001
        return None
    values = dict(
        body_background_fill="#f5f6f8", body_background_fill_dark="#14171b",
        body_text_color="#1d232b", body_text_color_dark="#e4e8ee",
        body_text_color_subdued="#5b6573", body_text_color_subdued_dark="#9aa4b1",
        background_fill_primary="#ffffff", background_fill_primary_dark="#1b1f25",
        background_fill_secondary="#f5f6f8", background_fill_secondary_dark="#14171b",
        block_background_fill="#ffffff", block_background_fill_dark="#1b1f25",
        block_border_color="#e1e4e8", block_border_color_dark="#2a3038", block_border_width="1px",
        block_shadow="none", block_shadow_dark="none",
        block_label_background_fill="transparent", block_label_background_fill_dark="transparent",
        block_label_text_color="#5b6573", block_label_text_color_dark="#9aa4b1",
        block_label_border_width="0px", block_title_text_color="#5b6573", block_title_text_color_dark="#9aa4b1",
        border_color_primary="#e1e4e8", border_color_primary_dark="#2a3038",
        input_background_fill="#ffffff", input_background_fill_dark="#14171b",
        input_border_color="#cfd4da", input_border_color_dark="#343b45",
        input_border_color_focus="#9a6416", input_border_color_focus_dark="#e0a43a",
        color_accent="#9a6416", color_accent_soft="#f6ead6", color_accent_soft_dark="#3a2e1c",
        button_primary_background_fill="#9a6416", button_primary_background_fill_dark="#c98a2b",
        button_primary_background_fill_hover="#83540f", button_primary_background_fill_hover_dark="#d99c3e",
        button_primary_text_color="#ffffff", button_primary_text_color_dark="#16191d",
        button_primary_border_color="#9a6416", button_primary_border_color_dark="#c98a2b",
        checkbox_label_background_fill="#ffffff", checkbox_label_background_fill_dark="#1b1f25",
        checkbox_label_border_color="#cfd4da", checkbox_label_border_color_dark="#343b45",
    )
    try:
        return theme.set(**values)
    except Exception:  # noqa: BLE001   (a key this Gradio version lacks: set them one by one)
        for k, v in values.items():
            try:
                theme = theme.set(**{k: v})
            except Exception:  # noqa: BLE001
                pass
        return theme


def build_app(searcher, examples, gt_lookup=None, max_minutes=15, min_score=MIN_SCORE, notice=None,
              config_note=None, example_label="Example from the Charades-STA test set"):
    """examples: [{"label", "path", "queries"}]; gt_lookup: {gt_key(path, query): (start, end)}.
    notice: extra line under the title; config_note: where the settings came from (shown in "How it works");
    the example list is hidden when there are no examples."""
    import gradio as gr
    gt_lookup = gt_lookup or {}
    by_label = {e["label"]: e for e in examples}
    cfg = searcher.cfg

    def _path(v):
        if isinstance(v, dict):
            v = v.get("video") or v.get("path") or v.get("name")
        return str(v) if v else None

    def processing(el):
        return _status(f"Processing… {el:.1f} s", busy=True)

    # outputs that a new video resets: plot, info, results, pick, player, clips
    cleared = (None, _status(""), EMPTY_RESULTS, gr.update(choices=[], value=None), None, [])

    def pick_example(label):
        e = by_label.get(label)
        return e["path"] if e else gr.update()

    def on_video(video):
        keep = (gr.update(),) * 6
        path = _path(video)
        if not path:
            yield (None, _status("Choose an example or upload a video to begin."), gr.update()) + cleared
            return
        cap = cv2.VideoCapture(path)
        fps, n = cap.get(cv2.CAP_PROP_FPS) or 0, cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        if fps <= 0 or n <= 0:
            yield (None, _status("<b>Could not read that video.</b> Try an .mp4 file."), gr.update()) + cleared
            return
        if n / fps > 60 * max_minutes:
            yield (None, _status(f"<b>That video is {n / fps / 60:.0f} minutes long.</b> "
                                 f"Use one under {max_minutes} minutes."), gr.update()) + cleared
            return
        yield (gr.update(), processing(0.0), gr.update()) + cleared
        try:
            for ev in run_timed(lambda: searcher.index(path)):
                if ev[0] == "tick":
                    yield (gr.update(), processing(ev[1]), gr.update()) + keep
                else:
                    idx, el = ev[1], ev[2]
                    yield (idx, _status(f"<b>Ready.</b> {Path(path).name}, {fmt_time(idx['duration'])} long, "
                                        f"processed in {el:.1f} s."), gr.update(value="")) + keep
        except Exception as e:  # noqa: BLE001
            yield (None, _status(f"<b>Could not process this video.</b> {e}"), gr.update()) + keep

    def do_search(idx, video, query):
        path = _path(video)
        if not path:
            yield (None, _status("Choose an example or upload a video first.")) + cleared[2:]
            return
        if not query or not str(query).strip():
            yield (None, _status("Describe the moment you are looking for.")) + cleared[2:]
            return
        q = str(query).strip()

        def work():
            i = idx
            if i is None or Path(i["path"]).name != Path(path).name:
                i = searcher.index(path)
            return searcher.search(i, q, min_score=min_score)

        keep = (gr.update(),) * 6
        events = run_timed(work)
        while True:
            try:
                ev = next(events)
            except StopIteration:
                return
            except Exception as e:  # noqa: BLE001
                yield keep[:1] + (_status(f"<b>Could not search this video.</b> {e}"),) + keep[2:]
                return
            if ev[0] == "tick":
                yield keep[:1] + (processing(ev[1]),) + keep[2:]
                continue
            res, el = ev[1], ev[2]
            gt = gt_lookup.get(gt_key(path, q))
            fig = plot_search(res["s"], res["a"], res["f"], res["segments"], res["scores"], q, gt,
                              transparent=True)
            n = len(res["segments"])
            msg = f"<b>{n} moment{'s' if n != 1 else ''}</b> found in {el:.1f} s."
            if gt is not None:
                msg += f" Ground truth: {fmt_time(gt[0])} – {fmt_time(gt[1])} (green outline)."
            names = [f"#{i + 1}" for i in range(n)]
            clips = res["clips"]
            yield (fig, _status(msg), result_table(res["segments"], res["scores"], gt, res["n_hidden"]),
                   gr.update(choices=names, value=names[0] if names else None),
                   clips[0] if clips else None, clips)

    def play_moment(choice, clips):
        if not choice or not clips:
            return gr.update()
        i = int(str(choice).split()[0].lstrip("#")) - 1
        return clips[i] if 0 <= i < len(clips) else gr.update()

    theme = make_theme(gr)
    try:
        major = int(str(gr.__version__).split(".")[0])
    except Exception:  # noqa: BLE001
        major = 0
    app_ctx = None
    if major < 6:                                   # Gradio 4-5: theme and css belong to Blocks
        try:
            app_ctx, launch_kw = gr.Blocks(title="AI Video Investigator", theme=theme, css=CSS), {}
        except TypeError:
            app_ctx = None
    if app_ctx is None:                             # Gradio 6+: theme and css go to launch()
        app_ctx, launch_kw = gr.Blocks(title="AI Video Investigator"), {"theme": theme, "css": CSS}

    with app_ctx as app:
        gr.HTML(HEADER if not notice else HEADER.rsplit("</div>", 1)[0] + f"<p>{notice}</p></div>")
        idx_state, clips_state = gr.State(None), gr.State([])
        with gr.Row():
            with gr.Column(scale=5):
                gr.HTML(_heading(1, "Video", "an example or your own"))
                choice = _make(gr.Dropdown, {"choices": list(by_label), "value": None, "label": example_label},
                               {"visible": bool(by_label)})
                up = "Or upload a video" if by_label else "Upload a video"
                video = _make(gr.Video, {"label": f"{up} (up to {max_minutes} min)"}, {"height": 300})
                status = gr.HTML(_status("Choose an example or upload a video to begin."))
            with gr.Column(scale=6):
                gr.HTML(_heading(2, "Describe the moment"))
                with gr.Row():
                    query = _make(gr.Textbox, {"label": "Query"},
                                  {"show_label": False, "placeholder": "e.g. a person opens the door",
                                   "lines": 1, "scale": 5, "container": False})
                    search_btn = _make(gr.Button, {"value": "Find moments"},
                                       {"variant": "primary", "scale": 1, "min_width": 140})
                info = gr.HTML(_status(""))
                results = gr.HTML(EMPTY_RESULTS)
        with gr.Row():
            with gr.Column(scale=5):
                gr.HTML(_heading(3, "Review", "pick a moment to play it"))
                pick = _make(gr.Radio, {"choices": [], "value": None, "label": "Moment"},
                             {"show_label": False, "elem_id": "vi-pick", "container": False})
                player = _make(gr.Video, {"label": "Selected moment"},
                               {"interactive": False, "autoplay": True, "height": 300, "show_label": False})
            with gr.Column(scale=6):
                gr.HTML(_heading("", "Evidence over time"))
                plot = _make(gr.Plot, {"label": "Evidence over time"}, {"show_label": False})
                gr.HTML("<div class='vi-caption'>Shaded: returned moments, numbered by rank. "
                        "Green outline: ground truth, shown for Charades examples when the query matches "
                        "an annotated sentence.</div>")
        with gr.Accordion("How it works", open=False):
            gr.Markdown(
                f"Each video is indexed once: **SigLIP** embeds one frame per second (what is visible) and "
                f"**X-CLIP** embeds {cfg['clip_sec']:.0f}-second clips (what is happening). For a query, both give a "
                f"score over time; they are standardised and mixed as *f(t) = α·frame + (1 − α)·activity*, "
                f"with α = {cfg['alpha_top1']} for the top moment and {cfg['alpha_ranks_2_5']} for the alternatives, "
                f"values chosen on the validation set. The top moment comes from thresholding f(t); the "
                f"alternatives come from multi-scale sliding windows.\n\n"
                f"A moment's **evidence score** is how far the fused curve inside it sits above the video's "
                f"average (0 = average). Moments scoring below {min_score:+.1f} are not shown."
                + (f"\n\n{config_note}" if config_note else ""))

        video_outputs = [idx_state, status, query, plot, info, results, pick, player, clips_state]
        search_outputs = [plot, info, results, pick, player, clips_state]
        choice.change(pick_example, [choice], [video])
        _on(video.change, on_video, [video], video_outputs)
        _on(search_btn.click, do_search, [idx_state, video, query], search_outputs)
        _on(query.submit, do_search, [idx_state, video, query], search_outputs)
        pick.change(play_moment, [pick, clips_state], [player])
    app._vi_launch_kw = launch_kw
    return app


def launch_app(app, **kw):
    """Launch, passing theme/css here when this Gradio version wants them at launch time,
    and dropping keyword arguments an older Gradio does not know."""
    opts = {**getattr(app, "_vi_launch_kw", {}), **kw}
    while True:
        try:
            return app.launch(**opts)
        except TypeError as e:
            bad = next((k for k in opts if f"'{k}'" in str(e)), None)
            if bad is None:
                raise
            opts.pop(bad)
