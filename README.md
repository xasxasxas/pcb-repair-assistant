# PCB Repair Assistant

MS Artificial Intelligence course project. A helper for the circuit-board repair bench: the technician photographs a faulty board and types one line about the fault, and the app fills in the job card.

**Live demo:** https://pcb-repair-assistant-b7yfndd6wrb2vbxtzvpszz.streamlit.app/

## What it does

1. **Reads the asset tag** on the photo (board type and serial number) with OCR.
2. **Finds the components** on the board with an object detector and counts them by type.
3. **Looks up the board's history** (age, previous repairs) by serial number.
4. **Classifies the fault** from the technician's note and shows which words decided it.
5. **Recommends repair or scrap** (BER: beyond economic repair) with an estimated repair time, and shows how much each input pushed the answer.
6. **Saves the job card** to a repair log.

## The code: two files

| File | What is in it |
|---|---|
| `pcb_ai.py` | All AI and ML logic, in five parts: tag OCR, part detector, synthetic repair data, the ML models, and the explanation of each prediction. |
| `app.py` | The Streamlit screens: Repair Bench, Model Evaluation, Repair Log. |

## The AI and ML parts

| | Technique | Result |
|---|---|---|
| AI, pretrained | Tesseract OCR, after finding the yellow tag by colour and cleaning it with Otsu's threshold | 50/50 serial numbers read on the 50 demo photos (the tag finder was tuned on these photos, so this is not a held-out test) |
| AI, fine-tuned by us | YOLOv8n object detector, trained on 137 photographed boards (Roboflow 100 PCB dataset) | mAP@50 0.41 (5 common part types) on 22 unseen boards |
| ML, trained by us | Fault classifier: TF-IDF + Logistic Regression (compared with Naive Bayes and a linear SVM) | 95% accuracy on held-out synthetic notes |
| ML, trained by us | Random Forest classifier: BER risk | ROC AUC 0.78, 69% of BER boards caught |
| ML, trained by us | Random Forest regressor: repair hours | mean error 0.49 h (guessing the average: 1.15 h) |

The ML models are trained on 600 **synthetic** repair records made by `pcb_ai.py`, because no real workshop data was available.

## Run it

```
pip install -r requirements.txt        # and install Tesseract OCR
python pcb_ai.py train                 # optional: remake the data and retrain the ML models (a few seconds)
streamlit run app.py
```

## Folders

- `data/`: board registry (serial numbers of the 50 demo boards) and the synthetic repair records
- `models/`: the trained ML models, the detector (`parts.onnx`) and their scores
- `sample_images/`: 50 real PCB photos with a demo asset tag added
- `docs/`: literature review

An advanced version (tiled detection, chip-marking OCR, bill of materials, tests) is kept on the `advanced-version` branch. Sources and licences are in [ATTRIBUTION.md](ATTRIBUTION.md); the work log is in [PROGRESS.md](PROGRESS.md).
