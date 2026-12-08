# LogRevive AI — v0.1

Research prototype for recovering single unwrapped well-log curves from raster scans with transparent quality control. The initial engine uses color/dark-ink segmentation and dynamic programming, not a trained neural network. No field accuracy claim is made.

## Deploy on Streamlit Community Cloud
1. Create a new GitHub repository `logrevive-ai` (public for straightforward deployment).
2. Upload `app.py`, `engine.py`, `requirements.txt`, `README.md`, `test_engine.py`, and optionally `benchmark.txt` to the repository root. Commit.
3. At https://share.streamlit.io/ select Create app, select the repository and branch `main`, and use `app.py` as the main file path.
4. Deploy. The built-in synthetic demo runs without an upload.

Local run: `pip install -r requirements.txt` then `streamlit run app.py`.
Core tests: `python -m unittest -v test_engine`.

## Workflow
Upload PNG/JPG/TIFF/PDF or use the benchmark. Select one track, set its exact depth and value endpoints, select ink color, and inspect the overlay. Adjust thresholds; optionally correct samples in the review table. Compare with a same-run, depth-aligned LAS or CSV reference in matching units. Download CSV, LAS, audit JSON and overlay. LAS alone does not carry sample provenance. Missing values are null by default; interpolated data and manual corrections are separately labelled in CSV. The overlay shows automatic results only.

## Limitations
Straight, uniformly scaled depth and single unwrapped curves only. No automatic header OCR, perspective correction, multi-curve separation, or deep-learning model yet. Dark-grid suppression can remove flat curve sections; evidence score is heuristic, not calibrated uncertainty. PDF/raster may be downsampled. Metrics compare recovered samples only, with coverage separately reported. Do not use for operational decisions without independent verification.

## Field validation plan
KGS API 15-011-20285: https://chasm.kgs.ku.edu/ords/qualified.well_page.DisplayWell?f_kid=1002887261 — lists a 1977 gamma ray/density/resistivity TIFF and LAS records. Confirm matching curve, run, depth datum and units; establish manually verified control points and compare error/coverage on held-out wells. The built-in demo is synthetic, not field data. Research context: VeerNet (2023), https://doi.org/10.3390/jimaging9070136.
