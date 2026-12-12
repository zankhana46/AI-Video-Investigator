# AI Video Investigator

Find **when** something happens in a video by describing it in plain language, for example
*"a person opens the door"* → `0:08.0 – 0:14.5`.

CS 5330 project · Mithun Dineshkumar & Zankhana Mehta ·
[Live demo on Hugging Face](https://huggingface.co/spaces/zankhana46/AI-Video-Investigator)

## How it works

The system is **training-free**: it combines two pretrained vision-language models and tunes only a
handful of settings.

1. **Frame evidence.** SigLIP embeds one frame per second; its similarity to the query gives a score
   curve s(t): *what is visible* at each moment.
2. **Activity evidence.** X-CLIP embeds 4-second clips (32 frames), one starting every second; this gives
   a curve a(t): *what is happening*, including motion.
3. **Fusion.** Both curves are standardised per video and mixed: f(t) = α·s(t) + (1 − α)·a(t).
4. **Temporal aggregation.** The top moment comes from thresholding f(t) and merging neighbouring
   seconds; up to four alternatives come from multi-scale sliding windows.

α and the proposal settings were chosen on a validation split and are stored in `step4_summary.json`.
A video is indexed once; every query after that takes a few milliseconds.

## Quick demo

```bash
pip install -r requirements.txt
python demo.py
```

This runs the examples in `demo/demo_queries.json` (two Charades-STA test videos). To try your own video:

```bash
python demo.py --video my_clip.mp4 --query "a person opens the door" --query "a person sits down"
```

For each query the script prints the top 5 moments (time range, evidence score, and IoU when the ground
truth is known) and saves, in `demo_output/<video>/<query>/`, a plot of s(t), a(t) and f(t) plus one clip
per moment. A summary of every run goes to `demo_output/results.json`.

* **No weights to download by hand.** The models (`google/siglip-base-patch16-224` and
  `microsoft/xclip-base-patch16-zero-shot`, about 1.6 GB) are fetched from Hugging Face on the first run
  and cached. There are no trained weights in this project.
* **CPU is fine.** Indexing a 30-second video takes about 1–2 minutes on a laptop; use `--device cuda`
  on a GPU.
* Other options: `--gt START END` (ground truth for one query), `--out DIR`, `--no-clips`
  (clips need `ffmpeg`).
* The demo videos and their annotations (`demo/*.mp4`, `demo/test.jsonl`) are included in the
  submission zip but not in the public repository, because Charades is licensed for research use only.

## Results

Charades-STA test set: 3,720 queries over 1,334 videos. **R1@0.5** is the percentage of queries whose
top answer overlaps the ground truth by at least half (IoU ≥ 0.5); **R5@0.5** counts a hit if any of the
top 5 answers does; **mIoU** is the mean IoU of the top answer.

| System | R1@0.5 | R1@0.7 | R5@0.5 | mIoU |
|---|---|---|---|---|
| Random segments | 11.7 | 2.7 | 37.6 | 23.7 |
| Prior (average moment position) | 13.8 | 4.5 | – | 17.4 |
| Frame only (SigLIP) | 39.3 | **22.4** | 74.1 | 39.5 |
| Activity only (X-CLIP) | 36.0 | 19.9 | 70.6 | 36.4 |
| **Fused (ours)** | **40.9** | 21.9 | **76.3** | **40.3** |

* **Fusion beats each model alone.** Against frame only, the gain in top-5 recall (+2.3 R5@0.5) is
  statistically significant (95% confidence interval, resampling whole videos); the top-1 gain (+1.5)
  is positive but not significant. Against activity only, every gain is significant.
* **The gains are largest where single frames are least informative**: moments where no person is
  clearly visible (+11.4 R1@0.5) and the darkest 10% of scenes (+6.7), both significant.
* **Limitations.** Very short moments (under 3 s) remain hard for every system; neither model reliably
  tells opposite actions apart (opening vs closing); results come from one benchmark.
* **Efficiency** (Kaggle T4 GPU): indexing takes 0.53 s (SigLIP) + 5.75 s (X-CLIP) per minute of video;
  a query takes about 9 ms.

## Reproducing the experiments

The notebooks run on Kaggle's free GPU. Each one clones this repository, runs the unit tests, and saves
its output as a Kaggle dataset that the next notebook reads. The GPU is used only to extract features;
tuning and evaluation run on CPU. Settings are always tuned on validation and evaluated once on test.

| Notebook | What it does | Compute | Output |
|---|---|---|---|
| `00_setup_and_data` | Annotations, validation split, video download, sanity baselines | CPU | `charades-sta-vidsearch` |
| `01_frame_baseline` | SigLIP features, frame-only results | GPU, ~10 min | `vidsearch-features` |
| `02_activity_features` | X-CLIP features, activity-only results | GPU, ~80 min | `vidsearch-activity` |
| `03_fusion` | Tunes α and proposals on validation, test results, confidence intervals | CPU, ~5 min | `vidsearch-fusion` |
| `04_challenging_cases` | Results by condition (people via YOLOv8n, brightness, viewpoint changes, moment length) | GPU, ~6 min | tables and figures |
| `05_demo` | Interactive Gradio app (same engine as `demo.py`) | GPU | temporary public link |

## Repository layout

```
demo.py              demo script (see Quick demo)
demo/                example queries (+ demo videos and annotations in the submission zip)
step4_summary.json   settings tuned on the validation split
vidsearch/           all reusable code; notebooks only call it
  data.py, video_io.py, download.py      annotations, frame sampling, video download
  metrics.py, baselines.py               R@k, mIoU, NMS; random / prior / oracle baselines
  features.py, proposals.py, search.py   SigLIP frame baseline
  xclip_features.py                      X-CLIP activity evidence
  curves.py, fusion.py                   proposals, fusion, tuning, bootstrap confidence intervals
  scene_tags.py                          challenging-case tagging
  demo.py                                search engine and Gradio app
notebooks/           00–05, see above
tests/               unit tests, none need a GPU or model downloads
```

Run all tests with `for t in tests/test_*.py; do python "$t"; done`.

## Acknowledgements

Built on pretrained SigLIP (Zhai et al., 2023), X-CLIP (Ni et al., 2022) and YOLOv8n (Ultralytics), and
evaluated on Charades-STA (Gao et al., 2017), which builds on Charades (Sigurdsson et al., 2016).