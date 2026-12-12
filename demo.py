#!/usr/bin/env python3
"""AI Video Investigator: demo script.

Finds the moment in a video that matches a text description, using the final system from the report:
frame evidence from SigLIP (one embedding per second) and activity evidence from X-CLIP (one embedding
per 4-second clip), fused with the settings tuned on the validation set (step4_summary.json).

For every query it prints the top 5 moments, saves a plot of the evidence over time and cuts each moment
into a short clip. When the ground truth is known (Charades-STA examples) it also reports the IoU.

No training happens here and there are no weights to download by hand: both models are pretrained and are
downloaded from Hugging Face automatically on the first run (about 1.6 GB, cached afterwards).

Usage
  python demo.py                                    # run every example listed in demo/demo_queries.json
  python demo.py --video demo/F7TG5.mp4 --query "person they throw their clothes on to a nearby desk"
  python demo.py --video my_clip.mp4 --query "a person opens the door" --query "a person sits down"

Options
  --gt START END        ground truth in seconds (single query), to report the IoU
  --annotations FILE    Charades-STA test.jsonl: looks up the ground truth automatically
                        (demo/test.jsonl is used when present)
  --config FILE         tuned settings (default: step4_summary.json in this folder or demo/)
  --device DEVICE       auto (default), cpu or cuda
  --out DIR             where results go (default: demo_output)
  --no-clips            do not cut the moments into clips (clips need ffmpeg on the PATH)
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from vidsearch import curves as cv          # noqa: E402
from vidsearch import demo as vs            # noqa: E402
from vidsearch import fusion as fu          # noqa: E402

DEMO_DIR = ROOT / "demo"
MANIFEST = DEMO_DIR / "demo_queries.json"


# --------------------------------------------------------------------------- setup
def find_config(path=None):
    if path:
        p = Path(path)
        if not p.exists():
            sys.exit(f"Config file not found: {p}")
        return p
    for p in (ROOT / "step4_summary.json", DEMO_DIR / "step4_summary.json", ROOT / "results" / "step4_summary.json"):
        if p.exists():
            return p
    return None


def load_annotations(path):
    """{(video id, query in lower case): (start, end)} from a Charades-STA .jsonl file."""
    return {(r["vid"], r["query"].strip().lower()): (r["start"], r["end"]) for r in cv.load_jsonl(path)}


def pick_device(name):
    import torch
    if name and name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_searcher(cfg, device, clip_dir):
    """Load both pretrained models (downloaded from Hugging Face on first use)."""
    from vidsearch.xclip_features import XClipScorer
    fp16 = device.startswith("cuda")
    fe = vs.FrameEncoder(cfg["frame_model"], device=device, fp16=fp16)
    xs = XClipScorer(cfg["activity_model"], device=device, fp16=fp16)
    return vs.VideoSearch(cfg, fe, xs, clip_dir=clip_dir)


def slug(text, n=48):
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:n].rstrip("-") or "query"


def jobs_from_manifest(path):
    """[(video path, [(query, gt or None), ...]), ...] from demo/demo_queries.json."""
    data = json.loads(Path(path).read_text())
    jobs = []
    for ex in data.get("examples", []):
        video = Path(ex["video"])
        if not video.is_absolute():                 # look next to the manifest (demo/) first, then the repo root
            here, root = Path(path).parent / video, ROOT / video
            video = root if (root.exists() and not here.exists()) else here
        queries = []
        for q in ex.get("queries", []):
            if isinstance(q, str):
                queries.append((q, None))
            else:
                queries.append((q["query"], tuple(q["gt"]) if q.get("gt") else None))
        jobs.append((video, queries))
    return jobs


# --------------------------------------------------------------------------- one query
def run_query(searcher, idx, query, gt, out_dir, make_clips):
    t0 = time.time()
    s, a = searcher.curves(idx, query)
    segs, scores, f = vs.predict_segments(s, a, searcher.cfg, idx["duration"])
    query_ms = 1000 * (time.time() - t0)
    ious = [float(fu.iou_array(np.array([[seg]]), np.array([gt]))[0, 0]) for seg in segs] if gt else None

    print(f'\n  Query: "{query}"   (answered in {query_ms:.0f} ms)')
    print("    rank  time               length   evidence" + ("   IoU" if gt else ""))
    for i, ((x0, x1), sc) in enumerate(zip(segs, scores)):
        line = f"    #{i + 1:<3} {vs.fmt_time(x0)} - {vs.fmt_time(x1)}   {x1 - x0:4.1f} s   {sc:+.2f}"
        if gt:
            line += f"     {ious[i]:.2f}"
        if sc < 0:
            line += "   (below the video's average)"
        print(line)
    if gt:
        hit = "hit" if ious and ious[0] >= 0.5 else "miss"
        print(f"    ground truth: {vs.fmt_time(gt[0])} - {vs.fmt_time(gt[1])}  ->  top answer IoU {ious[0]:.2f} "
              f"({hit} at IoU 0.5)")

    out_dir.mkdir(parents=True, exist_ok=True)
    fig = vs.plot_search(s, a, f, segs, scores, query, gt)
    fig.savefig(out_dir / "evidence.png", dpi=130, bbox_inches="tight")
    clips = []
    if make_clips:
        clips = [str(Path(p).name) for p in vs.cut_clips(idx["path"], segs, out_dir) if p]
        if not clips:
            print("    (no clips: install ffmpeg to get them)")
    print(f"    saved: {out_dir / 'evidence.png'}" + (f" and {len(clips)} clips" if clips else ""))
    return {"query": query, "ground_truth": list(gt) if gt else None, "query_ms": round(query_ms, 1),
            "moments": [{"rank": i + 1, "start": round(x0, 2), "end": round(x1, 2), "evidence": sc,
                         **({"iou": round(ious[i], 3)} if gt else {})}
                        for i, ((x0, x1), sc) in enumerate(zip(segs, scores))],
            "plot": "evidence.png", "clips": clips}


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description="Find moments in a video from a text description.")
    ap.add_argument("--video", help="video file (otherwise the examples in demo/demo_queries.json are run)")
    ap.add_argument("--query", action="append", help="what to look for (repeat for several queries)")
    ap.add_argument("--gt", nargs=2, type=float, metavar=("START", "END"), help="ground truth in seconds")
    ap.add_argument("--annotations", help="Charades-STA test.jsonl, to look up the ground truth")
    ap.add_argument("--config", help="tuned settings (step4_summary.json)")
    ap.add_argument("--device", default="auto", help="auto, cpu or cuda")
    ap.add_argument("--out", default=str(ROOT / "demo_output"), help="output folder")
    ap.add_argument("--no-clips", action="store_true", help="do not cut clips")
    args = ap.parse_args(argv)

    # what to run
    if args.video:
        if not args.query:
            ap.error("--video needs at least one --query")
        gt = tuple(args.gt) if args.gt else None
        if gt and len(args.query) > 1:
            ap.error("--gt can only be used with a single --query")
        jobs = [(Path(args.video), [(q, gt) for q in args.query])]
    elif MANIFEST.exists():
        jobs = jobs_from_manifest(MANIFEST)
    else:
        ap.error(f"give --video and --query, or create {MANIFEST.relative_to(ROOT)}")

    ann_path = args.annotations or (DEMO_DIR / "test.jsonl" if (DEMO_DIR / "test.jsonl").exists() else None)
    annotations = load_annotations(ann_path) if ann_path else {}

    cfg_path = find_config(args.config)
    cfg = vs.load_final_config(cfg_path)
    print("AI Video Investigator demo")
    print(f"  settings : {cfg_path.name if cfg_path else 'built-in defaults (step4_summary.json not found)'}"
          f"  (alpha = {cfg['alpha_top1']} for the top moment, {cfg['alpha_ranks_2_5']} for ranks 2-5)")
    device = pick_device(args.device)
    print(f"  models   : {cfg['frame_model']} + {cfg['activity_model']} on {device}")
    print("             (downloaded from Hugging Face on the first run, about 1.6 GB)")
    t0 = time.time()
    out_root = Path(args.out)
    searcher = build_searcher(cfg, device, out_root / "_clips")
    print(f"  loaded in {time.time() - t0:.1f} s")

    summary = []
    for video, queries in jobs:
        if not video.exists():
            print(f"\n== {video.name}: not found at {video}, skipped. Put the video file there "
                  f"(Charades-STA clips: Kaggle dataset charades-sta-vidsearch, folder videos).")
            continue
        print(f"\n== {video.name} ==")
        t0 = time.time()
        idx = searcher.index(str(video))
        el = time.time() - t0
        print(f"  indexed {idx['duration']:.0f} s of video ({len(idx['siglip'])} frames, "
              f"{len(idx['starts'])} clips) in {el:.1f} s on {device}")
        for q, gt in queries:
            gt = gt or annotations.get((video.stem, q.strip().lower()))
            res = run_query(searcher, idx, q, gt, out_root / video.stem / slug(q), not args.no_clips)
            res["video"] = str(video)
            res["index_s"] = round(el, 1)
            summary.append(res)

    if not summary:
        sys.exit("\nNothing was run: check the video paths.")
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "results.json").write_text(json.dumps(summary, indent=2))
    scored = [r for r in summary if r["ground_truth"]]
    n = len(summary)
    print(f"\nDone: {n} quer{'y' if n == 1 else 'ies'}. All results: {out_root / 'results.json'}")
    if scored:
        hits = sum(r["moments"][0]["iou"] >= 0.5 for r in scored if r["moments"])
        print(f"Queries with ground truth: top answer correct (IoU >= 0.5) in {hits} of {len(scored)}.")


if __name__ == "__main__":
    main()