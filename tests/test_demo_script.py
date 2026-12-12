"""Runs demo.py end to end with stand-in models (no downloads). `python tests/test_demo_script.py`"""
import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import demo as script                                     # noqa: E402  (the root demo.py)
from vidsearch import curves as cv                       # noqa: E402
from vidsearch import demo as vs                         # noqa: E402


class _Search(vs.VideoSearch):
    """Real VideoSearch logic with stand-in encoders: evidence peaks in the middle of the video."""
    def __init__(self, cfg, clip_dir):
        super().__init__(cfg, None, None, clip_dir)

    def index(self, path, progress=None):
        return {"path": path, "duration": 20.0, "n_sec": 20, "siglip": np.zeros((20, 4)),
                "xclip": np.zeros((17, 4)), "starts": np.arange(17.0), "timing": {"total_s": 0.1}}

    def curves(self, idx, query):
        t = np.arange(20)
        bump = np.exp(-0.5 * ((t - 9.5) / 2.5) ** 2)
        return bump + 0.05 * np.cos(t), bump + 0.05 * np.sin(t)


def _video(path):
    import cv2
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    if not w.isOpened():
        return False
    for i in range(200):
        w.write(np.full((48, 64, 3), i % 255, np.uint8))
    w.release()
    return True


def test_demo_script():
    script.pick_device = lambda name: "cpu"
    script.build_searcher = lambda cfg, device, clip_dir: _Search(cfg, clip_dir)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        vid = d / "ABCDE.mp4"
        if not _video(vid):
            print("SKIP demo script (no mp4 encoder)")
            return
        out = d / "out"
        buf = io.StringIO()
        with redirect_stdout(buf):                         # single video, ground truth on the command line
            script.main(["--video", str(vid), "--query", "a person opens the door", "--gt", "7", "12",
                         "--out", str(out)])
        text = buf.getvalue()
        assert "#1" in text and "ground truth" in text and "hit at IoU 0.5" in text, text
        res = json.loads((out / "results.json").read_text())
        assert res[0]["moments"][0]["iou"] >= 0.5 and (out / "ABCDE" / "a-person-opens-the-door" / "evidence.png").exists()
        # manifest mode with ground truth looked up from an annotations file
        (d / "ann.jsonl").write_text(json.dumps({"vid": "ABCDE", "query": "Person turns a light on",
                                                 "start": 6.0, "end": 13.0, "duration": 20.0}) + "\n")
        (d / "demo_queries.json").write_text(json.dumps({"examples": [
            {"video": str(vid), "queries": ["person turns a light on", "a person sits down"]},
            {"video": str(d / "missing.mp4"), "queries": ["x"]}]}))
        script.MANIFEST = d / "demo_queries.json"
        buf = io.StringIO()
        with redirect_stdout(buf):
            script.main(["--annotations", str(d / "ann.jsonl"), "--out", str(out), "--no-clips"])
        text = buf.getvalue()
        res = json.loads((out / "results.json").read_text())
        assert len(res) == 2 and res[0]["ground_truth"] == [6.0, 13.0] and res[1]["ground_truth"] is None
        assert "missing.mp4: file not found" in text and "top answer correct (IoU >= 0.5) in 1 of 1" in text, text
    print("PASS demo.py end to end (single video + manifest, ground truth, plot, results.json)")


if __name__ == "__main__":
    test_demo_script()
