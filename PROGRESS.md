# PCB Repair Assistant: progress

MS course project (first semester). **Final submission: Monday 30 Nov 2026.** The class demo uses the Streamlit web app.

- **Status:** Simplified for the class (29 Nov). Two code files, `app.py` (screens) and `pcb_ai.py` (all AI/ML logic). Remaining: literature review v2, slides and rehearsal.
- **The advanced version** (tiled YOLOv8s detector, chip OCR, BOM, tests, training notebook, briefing docs) is kept on the git branch `advanced-version` and in the folder `E:\claudecode\PCB_Repair_Asst - Advance - 29 Nov`. The older Android version is on the `full-version` branch.
- **Repo:** `xasxasxas/pcb-repair-assistant` (private). **Live demo:** https://pcb-repair-assistant-b7yfndd6wrb2vbxtzvpszz.streamlit.app/

## What the app does (simple version)

1. **AI: read the asset tag.** Find the yellow tag by colour, clean it (Otsu threshold), OCR it with Tesseract, pull out board type and serial number.
2. **AI: find the components.** YOLOv8n (fine-tuned by us) boxes and counts the parts in one pass.
3. **Board history.** Lookup by serial number (age, previous repairs).
4. **ML: classify the fault** from the technician note (TF-IDF + Logistic Regression), showing the words that decided it.
5. **ML: repair or scrap?** Random Forests predict BER risk and repair hours, and a chart shows how much each input pushed the answer.
6. **Save the job card** to the repair log.

## Scores (held-out test data)

| Model | Score |
|---|---|
| Tag OCR (50 demo photos) | serial and board type read correctly 50/50 |
| YOLOv8n part detector (22 unseen boards, 4,709 labelled parts) | mAP@50 0.41 (5 common types), precision 46%, recall 34%, 0.12 s per board |
| Fault classifier (120 test notes) | accuracy 95%, macro F1 0.95 |
| BER Random Forest | accuracy 72% (always "Repair": 70%), BER boards caught 69%, ROC AUC 0.78 |
| Hours Random Forest | mean error 0.49 h (guessing the average: 1.15 h) |

## Known limitations

- Repair records are synthetic (600 generated jobs), so the ML scores show the pipeline works, not real-workshop accuracy.
- The detector misses many small parts (resistors, capacitors), and the training labels are incomplete.
- The BER risk is a model score, not a calibrated probability.

## Work log

### 2026-11-23 (Mon)
- Migrated from the previous assistant. Read the old conversation and the repo snapshot. The snapshot zip predated the trained detector; the live repo had it.
- Created the new private repo `xasxasxas/pcb-repair-assistant` and pushed the full history (Actions were off during the push to avoid a 5 h training run).
- Local environment: `.venv`, Tesseract and ffmpeg (winget). Baseline: 39 tests pass, 2 skipped (they need espeak-ng, used in CI only).
- Archived voice input in the web app. `faster-whisper` moved to `requirements-voice.txt`, which CI still installs.
- **Track A step 1:** `PartDetector.detect_tiled`, vectorised class-wise NMS, `eval_tiling.py`. Result: mAP@50 (5 common types) 0.405 → 0.455, parts per board 96 → 181. Added the "Detailed detection (tiles)" toggle and the comparison table on the Model Evaluation tab.
- Built the tiled training set and the Kaggle notebook; `train.py` gained `--data/--device/--no-install`. The training workflow is now manual-only.
- Fix: a long-running local server kept a detector built from old code (`AttributeError: detect_tiled`). The detector cache now reloads when `detector_utils.py` changes.
- Fix: Kaggle rejected `pcb_tiles.zip` because Windows' Compress-Archive wrote `\` inside the zip paths. Rebuilt it with `/`; `prepare_tiles.py --zip` now does this.
- Tests: 42 pass; CI green.
- **Track A step 3, IC marking OCR** (while Kaggle trains): `ic_ocr.py`, a parts catalogue, 91 hand-labelled chip crops, `tools/eval_ic_ocr.py`.
  - Plain Tesseract identifies 4/36 readable chips; ours identifies 24/36, with 0 wrong parts and 0 false claims on 55 non-readable crops.
  - What it took: three image clean-ups × four rotations (16 → 20), look-alike folding (→ 26, but 3 false claims), then line-restricted, digit-checked fuzzy matching (→ 24, 0 false claims).
  - App: a "Chip markings" panel under Components, cached per photo, plus the IC list in the saved job card and a results table on the Model Evaluation tab.
  - Tests: 50 pass.
- Kaggle run failed at the first cell: the notebook's Internet was off (`Failed to resolve 'pypi.org'`), so `ultralytics` never installed. The notebook now checks for Internet. Online it installs from pip; offline it installs from a `kaggle_offline` input dataset (`data/kaggle_offline.zip`: ultralytics wheels, YOLOv8s starting weights, the AMP-check model and the plot font). ONNX export is optional there, and can be done locally from `best.pt`.
- Kaggle run 2: training started (YOLOv8s, 1024 px tiles, about 50 s per epoch on a T4, so about 1.5 h for 100 epochs). It then crashed after epoch 1 in ultralytics' Ray Tune hook (`ray.train._internal.session` has no `_get_session`): Kaggle pre-installs a newer `ray`. The notebook now switches off all ultralytics third-party integrations (Ray Tune, W&B, MLflow, Comet, ClearML, DVC, Neptune, TensorBoard, HUB) before training.
- **Deployment prep:** dropped ffmpeg from `packages.txt` (only needed for the archived voice input). A headless run of the full bench flow on 3 boards took 8–11 s per new board and about 0.5 GB of memory, within Streamlit Cloud's free tier. I tried to deploy through the browser, but it isn't signed in to share.streamlit.io, and signing in means accepting Streamlit's terms and granting GitHub access, which only the account owner should do. I stopped there and wrote the steps in `docs/DEPLOY.md`.
- **Class briefing:** `docs/BRIEFING.md`, written for the MS AI class (submit and present). It covers the problem, the system flow, the AI vs ML parts with held-out results, this week's work (tiled detection, IC marking OCR, retrain in progress), limitations, data licences, the plan, and the demo script.
- Demo fact-check while writing the briefing: board_8601 (17 years old) is BER whatever the note says, so the Repairable → BER flip has to be shown on board_1686 (31% → 71% with the corrosion note). On board_8601, tiled detection finds 273 parts against 195 for a single pass.
- **Deployed** on Streamlit Community Cloud: https://pcb-repair-assistant-b7yfndd6wrb2vbxtzvpszz.streamlit.app/ (deployed by the account owner).
  - Checked on the live site: the health endpoint returns ok.
  - Default board_1075: tag read (S/N 1075), tiled detection 368 parts, chip reading identifies a Realtek RTL8110.
  - Board history fills in; the corrosion note gives Corrosion at 99% → BER 59%, 5.6 h.
  - All Model Evaluation sections render.
- Fix after the live check: chips with no catalogue match used to show raw OCR noise (e.g. "GHALOUS46A") as if it were a part number. They now show "Not identified", and the raw text and unconfirmed reading stay in the "OCR text" expander.

### 2026-11-24 (Tue)
- The first completed Kaggle run was lost: it was an interactive draft session, and the PC turned off, which ends the session and wipes `/kaggle/working`. Re-ran it and downloaded `detector_export.zip` while the session was still live. Lesson: use Save Version → "Save & Run All (Commit)" for long runs, because its output is kept.
- Kaggle result: 112 epochs in 89 min (early stop, best epoch 87). Test tiles: mAP@50 0.473, P 0.535, R 0.469. ONNX export failed on Kaggle (`onnxscript` missing), as allowed for.
- Exported ONNX locally in `data/export_venv` (outside the repo). ONNX vs PyTorch max difference 0.0007, opset 18. Installed in web and Android. The old nano model is backed up in `data/old_model_v8n/`.
- Whole-board evaluation (`eval_tiling.py --zooms 1.5,2,2.5`): tiled ×2 is best, at mAP@50 0.522 on the 5 common types (old best 0.455), recall 0.49, precision 0.51. Single pass with the new model drops to 0.358. Full table under Track A step 2.
- App: the detector name now comes from `parts.json` (`"model": "YOLOv8s"`). The Model Evaluation table shows both models with a Model column and marks the row the app uses.
- Tests: the detector quality floor is raised (mAP@50 ≥ 0.40, resistor ≥ 0.40, capacitor ≥ 0.35). The tiling test now checks tiling helps each model, that the app's row is the best, and that its zoom matches `parts.json`. 50 pass, 2 skipped.
- New `tools/make_detection_figure.py` regenerates `docs/tiling_before_after.jpg` (old single pass 97 parts vs new tiled 203 on board_1686).
- Demo check with the new model: board_8601 has 282 parts tiled / 194 single, and 82437FX and 82371FB are named; board_9387 has 5CEBA4F23 named; board_1686 has no chip named (same as before).
- Docs updated: README detector section, BRIEFING (retraining section with results, plan, demo numbers), DEPLOY (memory, timing), Android model labels.
- Track A/B explainer with figures: `docs/TRACKS_EXPLAINED.md`. The figures in `docs/figures/` (tile grid, what the network sees per mode, results chart, chip OCR stages, Track A vs B, golden-board diagram) are made from project data by `tools/make_explainer_figures.py`. The Track B diagram is marked as an illustration: the part was erased digitally and the heat map drawn by hand.
- Track B (PatchCore on VisA pcb1–pcb4) is waiting for the go-ahead on downloading the dataset (VisA_20220922.tar, 1.93 GB, from the official Amazon bucket, CC BY 4.0) and the ResNet-18 weights (about 45 MB).
- Looked at `pcb_wacv_2019.zip` (Kuo et al., WACV 2019: 47 boards, 9,011 component boxes in 31 types, plus 9,190 silkscreen text boxes with their text). All 47 boards are already in the Roboflow 100 set we train on: 42 in train/valid and 5 in test (ATTIOT_Bottom, Arty_Bottom, Arty_Top, DuetWIFI_Top, XCM-307A_Top), with the same label names. So it adds no new boards for training, and using it as an extra test set would leak training boards. Kept outside the repo (no licence is stated; the authors ask for a citation). Added the citation to ATTRIBUTION.md as the original source of those boards. Possible future use: its silkscreen text labels (R30, C27, ...) are ground truth for reading designators, e.g. highlighting "R15" from a technician note.
- Decision: Track B (golden-board anomaly detection) dropped. It needs many photos of each board design, and the workshop sees thousands of designs with new ones arriving all the time. Replacement: explain each BER/hours prediction (per-feature contributions from the Random Forest). Noted for later, not this week: similar past jobs (TF-IDF nearest neighbours), and linking designators in the note (e.g. "R15") to the photo using silkscreen OCR (the WACV text boxes would be its ground truth).
- Detector error analysis on the 22 test boards (tiled ×2, score ≥ 0.30): 49% of labelled parts found with the right type; 41% missed outright; 6% boxed loosely (IoU 0.1–0.5); 4% wrong type (mostly resistor↔capacitor). Recall by size (short side in a single 1024 px pass): <4 px 17%, 4–8 px 51%, 8–16 px 61%, 16–32 px 66%, >32 px 73%. Of 2,119 unmatched boxes, 66% sit where nothing is labelled. On pcb12rec1 (92 labels for about 300 visible parts) most of those boxes are on real, unlabelled parts, so measured precision is understated and the training labels are incomplete too. Quality also varies a lot by board: from 6% to 93% found.
- The fedoration Roboflow set (base zip) looks like FICS-PCB close-ups: 1,422 training images at 640 px, median 11 boxes each, 68 numeric class names. By eye: 0 = capacitor, 67 = resistor, 11 = IC, 22 = transistor, 33 = inductor, 4/44 = connector, 53 = fuse. Usable only after mapping classes by hand; its labels also look incomplete.
- **Explain each repair decision (done).** New `explain_utils.contributions()` follows every tree's path and credits each split's change to its input. It sums over trees, folds the one-hot columns back into the original inputs, and the result is starting point + contributions = prediction exactly (a test checks this to 1e-9 on 3 jobs, for both BER and hours). The app shows two bar charts under step 5 ("Why this recommendation": red raises, green lowers) and a one-line summary. The job card saves `why_ber`. Example: board 1075 (DISPLAY-DRV, 6 yrs, 1 repair) with the salt-corrosion note gives 50% start, corrosion +22, age −8, repairs −3, type −2 → 59% BER; hours 3.6 + 2.3 (corrosion) → 5.6 h. No new dependency, and it ports to Android because the trees are already exported as JSON.
- **Bill of materials (done).** New `bom.build_bom(parts, chips)`: one line per identified chip (part number, manufacturer, description), then counts per part type, with unidentified ICs as "(not identified)". Shown under Chip markings with a CSV download (`bom_<serial>.csv`). The caption says the counts are a starting point to check (detector recall about 49%). The job card saves `bom_lines`.
- Chip reading now covers the 6 largest ICs (was 4). With the retrained detector, board_1075's RTL8110 had dropped to the 5th largest IC, so the default demo board showed no chip names. Across the boards with labelled chips, 6 identifies 24 labelled chips vs 21 with 4 (one extra name isn't in the labels, which only cover the 2 biggest chips per board), at about 3 s more per new board (12.9 vs 10.1 s, cached afterwards). Chips are shown 3 per row.
- Tests: `tests/test_explain_bom.py` (contributions add up, age effect has the right sign, BOM lines and totals, empty BOM), plus app tests for the BOM and the "Why" section. 57 pass, 2 skipped.
- Checked in a local browser: BOM table and CSV button, RTL8110 line on board 1075, and both "Why" charts (sorted by size, full labels).
- **Scope closed (user decision):** no further detector work. Track B dropped. Similar past jobs and note-to-photo designator linking are noted for later.
- **Clean-up for presentation (user request).** The project is now three code files:
  - `app.py`: the screens (642 → 415 lines).
  - `pcb_ai.py`: tag OCR, part detector with tiling, chip OCR, BOM and prediction explanations (merged from `ocr_utils.py`, `detector_utils.py`, `ic_ocr.py`, `bom.py`, `explain_utils.py`).
  - `train.py`: synthetic data, ML training, detector tiles, detector and chip-OCR evaluation (merged from `generate_data.py`, `train_models.py`, `detector/prepare_dataset.py`, `detector/prepare_tiles.py`, `detector/eval_tiling.py`, `tools/eval_ic_ocr.py`), one command per step.
  - Plus `test_project.py` (28 checks, merged from 10 test files) and `train_detector_kaggle.ipynb`.
- Removed from `main` and preserved on the pushed `full-version` branch: the Android app (89 files), voice input, the 403-file copy of the detector dataset, the old CPU training script, the demo-photo and figure scripts, and the Android and detector-training CI workflows.
- Removed from the app as superfluous: camera input, voice input, the BOM and repair-log CSV downloads, the "Read IC markings" switch (chips are always read), the per-tile YOLO metric tiles and chart on the evaluation tab, and extra job-card columns.
- Re-verified after the merge:
  - `python train.py data` reproduces `repair_records.csv` byte for byte.
  - `python train.py ml` reproduces every score in `metrics.json` (only the order of tied keywords differs between Windows and Linux, so the original model files are kept).
  - `python train.py eval-detector` reproduces all four detector rows exactly (tiled ×2: 0.522, recall 0.486, precision 0.509).
  - `python train.py eval-chips` gives 24/36 identified, 0 wrong, 0 false claims (baseline 4/36).
  - `pytest test_project.py`: 28 pass. The app was also checked in a local browser.

### 2026-11-29 (Sun)
- Literature review written: `docs/Literature_Review.docx` (18 pages, about 4,900 words, 11 sections, Table 1, 66 IEEE-style references in order of first citation). Written in a plain beginner-MS-student voice; name, ID, course and supervisor are placeholders on the title page.
- How the sources were checked: 8 research agents found candidate sources by theme. Each source then had two independent checks: one confirmed it exists and that its bibliographic details match Crossref or the publisher page; one read the abstract or full text to confirm it supports the claim. That kept 53 unique sources and dropped 7. A gap check added 13 more (e.g. Kuo et al. WACV 2019, FICS-PCB, soft sampling, calibration), each checked the same way. A final per-reference check of the finished draft (66 agents) corrected 19 statements (e.g. the SAHI full-image pass is for large objects; the LIME "trust" experiment used simulated users; VisA PCB sets have about 1,000 normal images each) and completed 2 references (COCO and Palczewska series volumes).
- Honest limits stated in the review: synthetic repair records, incomplete component labels, an uncalibrated BER risk score, and that the decision-path explanation can be inconsistent (Lundberg et al. 2020) and has not been tested with technicians.
- **Simplified for the class (user decision, 29 Nov).** Everything is now in two files: `pcb_ai.py` (390 lines: tag OCR, part detector, synthetic data, ML training, explanation) and `app.py` (228 lines). The code was 1,743 lines in 4 files.
  - Kept: tag OCR, a single-pass part detector, the fault classifier with the words that decided it, both Random Forests with per-prediction explanations, the repair log, and a 3-section evaluation tab.
  - Removed (still on the `advanced-version` branch and in the user's copy `PCB_Repair_Asst - Advance - 29 Nov`): chip-marking OCR and its catalogue, tiled detection, BOM, `train.py`, `test_project.py`, the Kaggle notebook, the CI workflow, `docs/BRIEFING.md`, `docs/TRACKS_EXPLAINED.md` and the figures.
  - Detector swapped back to the **YOLOv8n trained on whole boards** (13 MB). Single pass, it scores mAP@50 0.405, recall 0.34 and precision 0.46, at 0.12 s per board. The YOLOv8s trained on tiles drops to mAP@50 0.358 and recall 0.20 without tiling. Its whole-board scores are now stored in `models/parts.json`.
  - ML models retrained with `python pcb_ai.py train`; the data generator was rewritten more simply, so the 600 records differ. Fault classifier 95%; BER accuracy 72% (baseline 70%), recall 69%, AUC 0.78; hours MAE 0.49 h (baseline 1.15 h). All three models are saved in one file, `models/ml_models.joblib`.
  - `pcb_ai.py` uses the Windows Tesseract install automatically if it is not on PATH.
- Verified after simplifying:
  - Tag OCR reads the serial and board type on 50/50 demo photos (the old version read 49/50).
  - The detector finds exactly the same parts as the scored model on all 50 photos (same count and types per board; box edges are no longer trimmed at the photo border).
  - Explanation: start + contributions = prediction for 300 jobs (50 boards × 6 faults), both models, max error 5e-15.
  - Headless app run (Streamlit AppTest): every step, a second photo, a different note, saving a job card, and the evaluation tab ran with no errors.
- Independent code review (3 reviewers plus a verifier per finding; 20 findings, all confirmed and fixed):
  - Phone photos with an EXIF rotation flag are now turned upright first. Before the fix, a rotated phone photo read no tag; now it reads 8411.
  - The BER explanation no longer calls its 50% start "the average job". It says BER and repairable jobs were weighted equally in training, and that only 28% of jobs are BER.
  - The detector headline now says "mAP@50 (5 common types)", and the per-type chart leaves out the two rare types (inductors and switches), as the mAP does.
  - Captions corrected: the cross-validation comparison runs on training data; the app explains why Logistic Regression is used (it gives probabilities); the README marks the 50/50 tag-OCR result as measured on the photos the tag finder was tuned on.
  - Clearer code for class: no lambda, no next(), and no dense one-liners in detect/find_tag/explain; the model comparison is a plain loop.
  - Re-verified after the fixes: OCR 50/50, detector counts unchanged, explanation exact (5e-15), AppTest clean.
- **Literature review v2** (user feedback: v1 was too long; aim for at most 1,500 words excluding references, at most 25 references, beginner level, surface level, focused on the project): `docs/Literature_Review_v2.docx`. It is a complete rewrite for the simplified app. 8 short sections plus Table 1, 23 IEEE references, 6 pages, 1,493 words before References by Word's own count (title page included). v1 (`docs/Literature_Review.docx`) is kept unchanged. New versions will be separate files (v3, ...).
  - All 23 references are reused from v1's verified set. A new check ran: one agent per reference re-read the source and judged every sentence citing it, and a second agent confirmed each flag. 22 references were supported as written; Kohavi's page range was fixed (pp. 1137–1143) and its claim limited to "datasets like the ones he tested"; Adadi's "the main motivation" became "a key problem"; Stretton's "people doing it" became "everyone involved". A whole-document review removed claims without a source (e.g. "most PCB vision work is…"), explained the 50% start of the BER explanation, and added the real per-type detector scores.
  - The generator scripts are kept outside the repo in `E:\claudecode\PCB_Repair_Asst\litrev_work\` (`litrev_v2_text.py` holds the text, `build_docx_v2.py` builds the .docx).
- **Literature review v3 (final for review):** `docs/Literature_Review_v3.docx`. Read the user's saved Word comments on v1: intro at most 150 words and coherent, drop the search-method paragraph, drop the "alternatives" section, at most 25 references. v2 already met all four, so v3 only changes two things the user asked for in chat: a short header on top of page 1 instead of a title page, and a smoother intro (114 words). 1,495 words before References by Word's count (header included), 23 references, 6 pages.
- **Literature review v4 (final):** `docs/Literature_Review_v4.docx`. Applied the user's 3 comments on v3: "asset tag" became "ID tag" everywhere; "shop"/"workshop" became "setup" everywhere; one sentence added on how YOLOv8n was fine-tuned (labels merged into 7 part types, 137 board photos at 1024 × 1024, up to 120 epochs, 40 validation boards; facts from `models/parts.json`). To stay under the limit, the summary table cells were shortened and two clauses trimmed. 1,491 words before References by Word's count (header included), 23 references, 6 pages.
- **Project introduction:** `docs/Project_Introduction.docx` (one page, 402 words): background and problem, aim and objectives, methods and data, scope and limitations. Same header style as the review. Its source is `E:\claudecode\PCB_Repair_Asst\litrev_work\build_intro.py`.
- **Class demo slides:** `docs/Class_Demo_Slides.pptx` (12 slides, about 15 minutes, speaker notes on every slide). Flow: title → problem → what the app does (5 steps) → the code (2 files) → Step 1 ID tag → Step 2 detector → Step 3 fault → Step 4 repair or scrap with explanation → results → live demo checklist → limitations and next steps → questions. All images and numbers are real: board 8411 with the first example note (89 parts, PSU-CTRL / 8411, power supply 75%, BER risk 51% (a close call), 3.0 h), with scores from `models/metrics.json` and `models/parts.json`. Generator (outside the repo): `E:\claudecode\PCB_Repair_Asst\slides_work\` (`make_assets.py` makes the images and demo numbers, `build_slides.js` builds the deck with pptxgenjs). Checked by PowerPoint's own render; the file passes validation.
- **Class demo slides v2:** `docs/Class_Demo_Slides_v2.pptx` (v1 kept). User asked for a board with a clearly low BER risk. I scored all 50 sample boards with the 4 example notes and chose **board 1492** (SENSOR-IF, 2 years old, 0 previous repairs) with the same note as v1. Results: tag read correctly, 68 parts, power supply 75%, **BER risk 18% → repair**, 2.5 h. All 4 inputs lower the risk (age −14.9, previous repairs −8.8, fault −4.2, board type −4.1 points from the 50% start). Board-specific values on the slides are now read from `slides_work/assets/demo.json` (`python make_assets.py <serial>`), not typed in. The demo notes suggest showing 8411 afterwards as a close call (51%).
  - Independent check (2 agents). One re-ran the app's logic for 1492 and 8411: all numbers matched. The other reviewed all 12 renders. Fixed what they found: the detector is labelled "fine-tuned by me" (it was "pretrained AI"); the weakest part type is named correctly (transistors/diodes 0.21, not resistors); "on a laptop CPU" was removed (hardware not recorded); the Live demo title now lines up with the other slides; list items were shortened so the spacing is even.
