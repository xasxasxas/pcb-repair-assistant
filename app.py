"""
PCB Repair Assistant - the screens (Streamlit).        Run:  streamlit run app.py

A technician photographs a faulty board and types one line about the fault.
The app reads the board's tag, finds its components, classifies the fault and
recommends "repair" or "scrap (BER)", explaining why. All the AI/ML logic is in pcb_ai.py.
"""
import io
import json
from datetime import datetime

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import pcb_ai

st.set_page_config(page_title="PCB Repair Assistant", page_icon="🔧", layout="wide")

FAULT_NAMES = {"short_circuit": "Short circuit", "open_circuit": "Open circuit",
               "component_failure": "Component failure", "corrosion": "Corrosion",
               "connector_fault": "Connector fault", "power_supply": "Power supply"}
INPUT_NAMES = {"board_type": "Board type", "fault": "Fault", "age_years": "Board age",
               "previous_repairs": "Previous repairs"}
EXAMPLE_NOTES = ["No output on the 5V rail, visible corrosion near the connector, regulator is hot.",
                 "Dead short on the 3.3V rail, capacitor shorted to ground, will replace and retest.",
                 "Connector pins bent and loose contact, cable intermittent at the plug.",
                 "Green deposits on the pins, salt residue across the lower edge, moisture ingress."]


# ------------------------------------------------------------------ load models once
@st.cache_resource(show_spinner="Loading models...")
def load_models():
    """The ML models are retrained (a few seconds) if they were saved with another scikit-learn version."""
    import sklearn
    path = pcb_ai.MODELS / "metrics.json"
    if not path.exists() or json.loads(path.read_text())["sklearn_version"] != sklearn.__version__:
        pcb_ai.train_models()
    return joblib.load(pcb_ai.MODELS / "ml_models.joblib"), pcb_ai.PartDetector()


models, detector = load_models()
metrics = json.loads((pcb_ai.MODELS / "metrics.json").read_text())
registry = pd.read_csv(pcb_ai.DATA / "board_registry.csv", dtype={"serial": str})


def open_photo(photo_bytes):
    """Open the photo upright: phone cameras store a rotation flag (EXIF) instead of rotating the pixels."""
    return ImageOps.exif_transpose(Image.open(io.BytesIO(photo_bytes)))


@st.cache_data(show_spinner="Reading the tag and finding the components...")
def analyse_photo(photo_bytes):
    """AI part: OCR on the tag + part detection. Cached, so it runs once per photo."""
    img = open_photo(photo_bytes)
    return pcb_ai.read_tag(img, list(registry["board_type"].unique())), detector.detect(img)


if "log" not in st.session_state:
    st.session_state.log = []


def bar_chart(values, title="", percent=False):
    """Horizontal bars, longest first."""
    df = pd.DataFrame({"name": list(values), "value": list(values.values())})
    return alt.Chart(df, title=title).mark_bar(color="#2a78d6").encode(
        x=alt.X("value:Q", title=None, axis=alt.Axis(format="%" if percent else "")),
        y=alt.Y("name:N", title=None, sort="-x"))


def why_chart(parts, labels, scale, unit):
    """One bar per input: red if it pushed the prediction up, green if it pushed it down."""
    df = pd.DataFrame({"input": [labels[k] for k in parts], "effect": [v * scale for v in parts.values()]})
    df["text"] = df["effect"].map(lambda v: f"{v:+.1f} {unit}")
    return alt.Chart(df).mark_bar().encode(
        x=alt.X("effect:Q", title=f"effect ({unit})"),
        y=alt.Y("input:N", title=None, sort=alt.EncodingSortField("effect", op="max", order="descending")),
        color=alt.condition("datum.effect > 0", alt.value("#d64541"), alt.value("#2e9e5b")),
        tooltip=["input", "text"])


st.sidebar.title("🔧 PCB Repair Assistant")
st.sidebar.markdown("""
**AI models (deep learning)**
- OCR (Tesseract) reads the board tag
- YOLOv8n finds the components

**ML models (trained by us)**
- Fault classifier: TF-IDF + Logistic Regression
- Repair predictor: Random Forest (BER risk + hours)
""")
st.sidebar.caption(f"The ML models are trained on {metrics['records']} synthetic repair records.")

bench, evaluation, log = st.tabs(["🛠️ Repair Bench", "📊 Model Evaluation", "📋 Repair Log"])

# ================================================================== REPAIR BENCH
def repair_bench():
    # ---- Step 1: photo -> tag OCR + part detection
    st.header("1 · Photograph the board")
    photos = sorted((pcb_ai.ROOT / "sample_images").glob("*.jpg"))
    upload = st.file_uploader("Upload a board photo, or use a sample photo below", type=["jpg", "jpeg", "png"])
    sample = st.selectbox("Sample photo", photos, format_func=lambda p: p.stem, disabled=upload is not None)
    photo_bytes = upload.getvalue() if upload else sample.read_bytes()
    img = open_photo(photo_bytes)
    tag, parts = analyse_photo(photo_bytes)
    counts = pd.Series([p["name"] for p in parts], dtype=str).value_counts()

    c1, c2 = st.columns([2, 1])
    c1.image(detector.draw(img, parts), width="stretch", caption=f"YOLOv8n found {len(parts)} components")
    c2.subheader("Tag (OCR)")
    c2.image(pcb_ai.find_tag(img), caption="The tag, found by its yellow colour")
    c2.markdown(f"**Board:** {tag['board_type'] or '?'}  \n**Serial:** {tag['serial'] or 'not found'}")
    c2.subheader("Parts on the board")
    for name, n in counts.items():
        c2.markdown(f"<span style='color:{detector.colour(name)}'>■</span> {name}: {n}", unsafe_allow_html=True)

    # ---- Step 2: board history (a simple lookup by serial number)
    st.header("2 · Board history")
    serials = list(registry["serial"])
    serial = st.selectbox("Serial number (filled in by OCR)", serials,
                          index=serials.index(tag["serial"]) if tag["serial"] in serials else None)
    if serial is None:
        return
    board = registry.set_index("serial").loc[serial]
    h1, h2, h3 = st.columns(3)
    h1.metric("Board type", board["board_type"])
    h2.metric("Age", f"{board['age_years']} years")
    h3.metric("Previous repairs", int(board["previous_repairs"]))

    # ---- Step 3: technician note -> fault classifier
    st.header("3 · Technician note")
    note = st.text_area("What did the technician find?", st.selectbox("Example notes", EXAMPLE_NOTES))
    if not note.strip():
        return
    fault_model = models["fault"]
    probabilities = fault_model.predict_proba([note])[0]
    best = probabilities.argmax()
    fault = fault_model.classes_[best]
    # words that pushed the classifier towards this fault: TF-IDF weight x the model's weight for the word
    words = fault_model["tfidf"].get_feature_names_out()
    note_weights = fault_model["tfidf"].transform([note]).toarray()[0]
    model_weights = fault_model["clf"].coef_[best]
    weights = note_weights * model_weights
    top_words = [words[i] for i in np.argsort(-weights)[:5] if weights[i] > 0]

    f1, f2 = st.columns(2)
    f1.metric("Predicted fault", FAULT_NAMES[fault], f"{probabilities[best]:.0%} sure", delta_color="off")
    f1.markdown("**Words that decided it:** " + ", ".join(f"`{w}`" for w in top_words))
    f2.altair_chart(bar_chart({FAULT_NAMES[c]: p for c, p in zip(fault_model.classes_, probabilities)},
                              percent=True), width="stretch")

    # ---- Step 4: Random Forests -> BER risk + repair hours, with the reasons
    st.header("4 · Repair or scrap?")
    job = pd.DataFrame([{"board_type": board["board_type"], "fault": fault,
                         "age_years": int(board["age_years"]), "previous_repairs": int(board["previous_repairs"])}])
    ber_start, ber_parts, ber_risk = pcb_ai.explain(models["ber"], job)
    hours_start, hours_parts, hours = pcb_ai.explain(models["hours"], job)
    decision = "BER (scrap)" if ber_risk >= 0.5 else "Repair"

    r1, r2, r3 = st.columns(3)
    r1.metric("Recommendation", ("⛔ " if ber_risk >= 0.5 else "✅ ") + decision)
    r2.metric("BER risk", f"{ber_risk:.0%}")
    r3.metric("Estimated repair time", f"{hours:.1f} h")

    labels = {"board_type": f"Board type {board['board_type']}", "fault": FAULT_NAMES[fault],
              "age_years": f"Age {board['age_years']} years", "previous_repairs": f"{board['previous_repairs']} previous repairs"}
    w1, w2 = st.columns(2)
    w1.markdown(f"**Why this BER risk?** The model starts at {ber_start:.0%}, because in training BER and "
                f"repairable jobs were weighted equally (in the data only {metrics['ber_share']:.0%} of jobs are BER, "
                f"so this score runs high and is not a true probability). Each input moves it, ending at {ber_risk:.0%}.")
    w1.altair_chart(why_chart(ber_parts, labels, 100, "points"), width="stretch")
    w2.markdown(f"**Why this repair time?** The average job takes {hours_start:.1f} h; "
                f"the inputs move it to {hours:.1f} h.")
    w2.altair_chart(why_chart(hours_parts, labels, 1, "hours"), width="stretch")

    # ---- Step 5: save the job card
    if st.button("💾 Save job card", type="primary"):
        st.session_state.log.append({
            "time": datetime.now().strftime("%Y-%m-%d %H:%M"), "serial": serial, "board": board["board_type"],
            "note": note, "fault": FAULT_NAMES[fault], "decision": decision, "BER risk": f"{ber_risk:.0%}",
            "hours": round(hours, 1), "parts found": len(parts)})
        st.success("Saved. See the Repair Log tab.")


with bench:
    repair_bench()

# ================================================================== MODEL EVALUATION
with evaluation:
    st.caption(f"Test scores use data the models never saw in training ({metrics['test_jobs']} test jobs for the "
               "ML models, 22 unseen boards for the detector). The algorithm comparison uses 5-fold "
               "cross-validation on the training data.")

    st.header("ML model 1 · Fault classifier (TF-IDF + Logistic Regression)")
    e1, e2 = st.columns(2)
    e1.metric("Test accuracy", f"{metrics['fault_accuracy']:.0%}")
    e1.markdown("**Three algorithms compared** (5-fold cross-validation, macro F1)")
    e1.altair_chart(bar_chart(metrics["fault_comparison"]), width="stretch")
    e1.caption("Logistic Regression and Linear SVM score almost the same. We use Logistic Regression because it "
               "also gives a probability for each fault (the '% sure' on the Repair Bench); Linear SVM does not.")
    names = [FAULT_NAMES[x] for x in metrics["fault_labels"]]
    e2.markdown("**Confusion matrix** (rows = true fault, columns = predicted)")
    e2.dataframe(pd.DataFrame(metrics["fault_confusion"], index=names, columns=names))

    st.header("ML model 2 · Repair predictor (Random Forest)")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("BER accuracy", f"{metrics['ber_accuracy']:.0%}",
              f"always saying 'Repair': {metrics['ber_baseline_accuracy']:.0%}", delta_color="off")
    k2.metric("BER boards caught", f"{metrics['ber_recall']:.0%}")
    k3.metric("ROC AUC", f"{metrics['ber_auc']:.2f}")
    k4.metric("Repair time error", f"{metrics['hours_mae']:.2f} h",
              f"guessing the average: {metrics['hours_baseline_mae']:.2f} h", delta_color="off")
    i1, i2 = st.columns(2)
    for col, key, title in [(i1, "ber_importance", "What matters for BER"),
                            (i2, "hours_importance", "What matters for repair time")]:
        col.altair_chart(bar_chart({INPUT_NAMES[k]: v for k, v in metrics[key].items()}, title, percent=True),
                         width="stretch")

    st.header("AI model · Part detector (YOLOv8n)")
    d = detector.info["test_on_whole_boards"]
    st.markdown("YOLOv8n, pretrained on everyday photos (COCO) and fine-tuned by us on 137 photographed boards "
                f"from the Roboflow 100 PCB dataset. Tested on {d['boards']} unseen boards with {d['labelled_parts']:,} labelled parts.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("mAP@50 (5 common types)", f"{d['map50_5_common_types']:.2f}")
    m2.metric("Precision", f"{d['precision']:.0%}")
    m3.metric("Recall", f"{d['recall']:.0%}")
    m4.metric("Time per board", f"{d['seconds_per_board']} s")
    common = {k: v for k, v in d["per_class_ap50"].items() if k not in ("Inductor", "Switch")}
    st.altair_chart(bar_chart(common, "AP@50 per part type (the 5 types in the mAP)"), width="stretch")
    st.caption("Inductors and switches are left out: the 22 test boards have too few of them to score. Small parts "
               "score lowest (transistors/diodes, then capacitors and resistors): after the photo is shrunk to "
               "1024 pixels they are only a few pixels wide.")

# ================================================================== REPAIR LOG
with log:
    if st.session_state.log:
        st.dataframe(pd.DataFrame(st.session_state.log), hide_index=True)
    else:
        st.info("No job cards saved yet.")
