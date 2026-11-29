"""
PCB Repair Assistant - all the AI and ML logic (the screens are in app.py).

  Part 1  TAG OCR          read board type and serial number from the photo   AI (Tesseract, pretrained)
  Part 2  PART DETECTOR    find the components on the board                   AI (YOLOv8n, fine-tuned by us)
  Part 3  REPAIR DATA      make 600 synthetic repair records                  (our own generator)
  Part 4  ML MODELS        fault classifier + BER risk + repair hours         ML (trained by us)
  Part 5  EXPLANATION      why the Random Forest gave this answer

Train the ML models:   python pcb_ai.py train      (a few seconds)
"""
import difflib
import json
import os
import random
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytesseract
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage

ROOT = Path(__file__).parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
SEED = 42
os.environ.setdefault("OMP_THREAD_LIMIT", "1")   # Tesseract is faster on small images with one thread
WINDOWS_TESSERACT = Path("C:/Program Files/Tesseract-OCR/tesseract.exe")
if WINDOWS_TESSERACT.exists():                    # the usual install place on Windows
    pytesseract.pytesseract.tesseract_cmd = str(WINDOWS_TESSERACT)


# =====================================================================
# Part 1. TAG OCR - read the asset tag
# =====================================================================
# OCR on the whole board photo reads the tag badly (silkscreen and chip text get
# in the way). So we first find the yellow tag by its colour, crop it, turn it
# into clean black-and-white text, and only then run OCR.

def find_tag(img):
    """Crop the photo to the yellow asset tag (or return the whole photo if none is found)."""
    rgb = img.convert("RGB")
    scale = min(1.0, 700 / max(rgb.size))                      # work on a small copy (faster)
    small = np.asarray(rgb.resize((int(rgb.width * scale), int(rgb.height * scale)))).astype(int)
    r, g, b = small[..., 0], small[..., 1], small[..., 2]
    yellow = (r > 170) & (g > 140) & (b < 110) & (r - b > 100) & (g - b > 70)

    # join the yellow pixels into regions and keep the biggest one shaped like a tag
    mask = ndimage.binary_fill_holes(ndimage.binary_closing(yellow, iterations=4))
    labels, _ = ndimage.label(mask)
    best, best_area = None, 0.004 * mask.size
    for i, box in enumerate(ndimage.find_objects(labels), start=1):
        h, w = box[0].stop - box[0].start, box[1].stop - box[1].start
        area = (labels[box] == i).sum()
        tag_shaped = 1.6 <= w / max(h, 1) <= 3.6 and area / (h * w) >= 0.6   # a filled, wide rectangle
        if tag_shaped and area > best_area:
            best, best_area = box, area
    if best is None:
        return rgb
    y0, y1 = max(best[0].start - 4, 0), best[0].stop + 4      # rows of the tag (+4 px margin)
    x0, x1 = max(best[1].start - 4, 0), best[1].stop + 4      # columns of the tag (+4 px margin)
    # back to the full-size photo; PIL wants (left, top, right, bottom)
    return rgb.crop((int(x0 / scale), int(y0 / scale), int(x1 / scale), int(y1 / scale)))


def clean_for_ocr(img):
    """Grayscale -> enlarge -> stretch contrast -> black/white with Otsu's threshold."""
    g = ImageOps.grayscale(img)
    if g.width < 1600:
        g = g.resize((1600, int(g.height * 1600 / g.width)), Image.LANCZOS)
    arr = np.asarray(ImageOps.autocontrast(g, cutoff=2))
    # Otsu: try every threshold and keep the one that best separates dark and light pixels
    hist = np.bincount(arr.ravel(), minlength=256)
    best_t, best_score = 128, 0
    for t in range(1, 256):
        dark, light = hist[:t], hist[t:]
        if dark.sum() == 0 or light.sum() == 0:
            continue
        mean_dark = (np.arange(t) * dark).sum() / dark.sum()
        mean_light = (np.arange(t, 256) * light).sum() / light.sum()
        score = dark.sum() * light.sum() * (mean_dark - mean_light) ** 2
        if score > best_score:
            best_t, best_score = t, score
    return Image.fromarray(((arr >= best_t) * 255).astype(np.uint8))


SERIAL = r"S\s*[/I1L|]?\s*N\s*[:.\-]?\s*([0-9OQ]{4,6})"       # "S/N: 8411", also when OCR reads S|N or 84O1


def read_tag(img, known_boards):
    """OCR the tag and return {'board_type', 'serial', 'text'}."""
    text = pytesseract.image_to_string(clean_for_ocr(find_tag(img)), config="--psm 6")
    if not re.search(SERIAL, text.upper()):                    # tag not found: try the whole photo
        text += "\n" + pytesseract.image_to_string(img.convert("RGB"), config="--psm 11")
    up = text.upper()
    m = re.search(SERIAL, up)
    serial = m.group(1).replace("O", "0").replace("Q", "0") if m else None
    board = None
    for word in re.findall(r"[A-Z0-9]{2,}\s*-\s*[A-Z0-9]{2,}", up):      # e.g. "PSU-CTRL"
        match = difflib.get_close_matches(re.sub(r"\s", "", word), known_boards, n=1, cutoff=0.6)
        if match:
            board = match[0]
            break
    return {"board_type": board, "serial": serial, "text": text}


# =====================================================================
# Part 2. PART DETECTOR - YOLOv8n, fine-tuned by us on real PCB photos
# =====================================================================
# The network takes a 1024 x 1024 image and returns thousands of candidate
# boxes, each with a score per part type. We keep the confident ones and remove
# duplicates with non-maximum suppression (NMS).

COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]


class PartDetector:
    def __init__(self):
        import onnxruntime
        self.info = json.loads((MODELS / "parts.json").read_text())
        self.names = self.info["names"]                         # the 7 part types
        self.size = self.info["imgsz"]                          # 1024
        self.session = onnxruntime.InferenceSession(str(MODELS / "parts.onnx"))

    def detect(self, img, min_score=0.30):
        """Returns a list of parts: {'name', 'score', 'box': (x1, y1, x2, y2)}."""
        # 1. shrink the photo to fit in the middle of a 1024 x 1024 grey square (keeping its shape)
        img = img.convert("RGB")
        w, h = img.size
        s = self.size / max(w, h)
        dx, dy = (self.size - round(w * s)) // 2, (self.size - round(h * s)) // 2     # grey border
        square = Image.new("RGB", (self.size, self.size), (114, 114, 114))
        square.paste(img.resize((round(w * s), round(h * s)), Image.BILINEAR), (dx, dy))

        # 2. run the network: output is (4 box numbers + 7 class scores) x 21504 candidates
        x = np.asarray(square, dtype=np.float32) / 255     # pixels 0-255 -> 0-1, shape (1024, 1024, 3)
        x = x.transpose(2, 0, 1)                            # colour first: (3, 1024, 1024)
        x = x[np.newaxis]                                   # a batch of one photo: (1, 3, 1024, 1024)
        outputs = self.session.run(None, {self.session.get_inputs()[0].name: x})
        out = outputs[0][0]                                 # first output, first photo: (11, 21504)
        out = out.T                                         # one row per candidate box: (21504, 11)

        # 3. keep confident candidates and convert (centre x, centre y, width, height) to corners
        scores, classes = out[:, 4:].max(1), out[:, 4:].argmax(1)
        keep = scores > min_score
        cx, cy, bw, bh = out[keep, :4].T
        cx = (cx - dx) / s     # back to photo pixels: remove the grey border, then undo the shrink
        cy = (cy - dy) / s
        bw = bw / s            # width and height have no border, only the shrink
        bh = bh / s
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
        scores, classes = scores[keep], classes[keep]

        # 4. remove duplicate boxes of the same part
        return [{"name": self.names[classes[i]], "score": float(scores[i]), "box": tuple(boxes[i])}
                for i in nms(boxes, scores, classes)]

    def draw(self, img, parts):
        """The photo with a coloured box around each part."""
        out = img.convert("RGB").copy()
        pen = ImageDraw.Draw(out)
        for p in parts:
            pen.rectangle(p["box"], outline=self.colour(p["name"]), width=max(2, max(out.size) // 500))
        return out

    def colour(self, name):
        return COLOURS[self.names.index(name)]


def nms(boxes, scores, classes, max_overlap=0.45):
    """Non-maximum suppression: take boxes from most to least confident, and drop
    any box that overlaps an already-kept box of the same type too much."""
    keep = []
    for i in np.argsort(-scores):
        duplicate = any(classes[k] == classes[i] and iou(boxes[k], boxes[i]) > max_overlap for k in keep)
        if not duplicate:
            keep.append(i)
    return keep


def iou(a, b):
    """Intersection over union: how much two boxes overlap (0 = not at all, 1 = identical)."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


# =====================================================================
# Part 3. REPAIR DATA - 600 synthetic repair jobs
# =====================================================================
# We have no real workshop data, so we generate it. Each job has a short
# technician note, the true fault, and an outcome (Repairable / BER) and repair
# time that depend on board type, age, repair history and fault, plus random
# noise so the models cannot be perfect.

BOARD_TYPES = {                      # complexity -> longer repairs; risk -> more often BER
    "PSU-CTRL": (1.0, 0.0), "MCU-MAIN": (1.4, 0.3), "SENSOR-IF": (1.1, 0.1),
    "RF-COMM": (1.8, 0.7), "MOTOR-DRV": (1.2, 0.2), "DISPLAY-DRV": (1.3, 0.2),
}
FAULTS = {                           # fault: (typical hours, extra BER risk, phrases a technician might write)
    "short_circuit": (2.5, 0.2, ["capacitor shorted to ground", "dead short on the 5V rail",
                                 "supply goes into current limit at power up", "mosfet drain shorted to source",
                                 "solder bridge between adjacent pins", "near zero ohms between VCC and ground",
                                 "chip running hot, internal short suspected", "burn mark under the shorted capacitor"]),
    "open_circuit": (2.0, 0.0, ["open track near the mounting hole", "cracked solder joint on the resistor",
                                "no continuity on the trace to the connector", "resistor measures open",
                                "lifted pad, track broken", "via has no continuity between layers",
                                "intermittent signal, hairline crack in track", "dry joint found under magnification"]),
    "component_failure": (1.8, -0.2, ["IC failed, no output on the pin", "electrolytic capacitor bulging, high ESR",
                                      "diode failed open on diode test", "crystal oscillator not starting",
                                      "op amp output stuck high", "mosfet gate damaged, not switching",
                                      "relay coil open, relay not clicking", "optocoupler not responding"]),
    "corrosion": (4.0, 1.4, ["visible corrosion near the connector", "green deposits on the pins",
                             "salt residue across the lower edge", "moisture ingress, tracks eaten away",
                             "white crusty oxidation around the vias", "conformal coating peeled, corrosion underneath",
                             "corroded legs on the IC", "board shows water damage and rust on the shield"]),
    "connector_fault": (1.2, -0.8, ["connector pins bent", "loose contact in the connector",
                                    "cable harness intermittent at the plug", "connector housing cracked",
                                    "pin 3 of the header pushed back", "header pins worn, poor mating",
                                    "ribbon cable socket latch broken", "contact resistance high on the plug"]),
    "power_supply": (2.2, 0.0, ["no output on the 5V rail", "3.3V regulator output low",
                                "regulator is hot, output drooping", "fuse blown on the input",
                                "ripple on the supply too high", "switching regulator not starting up",
                                "input voltage present but no rail out", "power LED off, supply dead"]),
}
OPENERS = ["Board received from unit,", "Checked on the bench,", "Initial inspection done,", ""]
CLOSERS = ["will replace and retest.", "replaced and tested ok.", "needs further testing.", "parts ordered."]


def make_note(fault):
    """1-2 phrases about the true fault and, in a quarter of the notes, one extra phrase
    about a randomly chosen fault (usually a different one: real notes are not always clear-cut)."""
    phrases = random.sample(FAULTS[fault][2], k=random.choice([1, 2]))
    if random.random() < 0.25:
        phrases.append(random.choice(FAULTS[random.choice(list(FAULTS))][2]))
    random.shuffle(phrases)
    note = " ".join([random.choice(OPENERS), ", ".join(phrases) + ",", random.choice(CLOSERS)]).strip()
    return note[0].upper() + note[1:]


def make_records(n=600):
    random.seed(SEED)
    rng = np.random.default_rng(SEED)
    rows = []
    for i in range(n):
        board, fault = random.choice(list(BOARD_TYPES)), random.choice(list(FAULTS))
        complexity, board_risk = BOARD_TYPES[board]
        fault_hours, fault_risk = FAULTS[fault][:2]
        age = int(np.clip(rng.gamma(3, 2.5), 1, 25))
        previous = int(np.clip(rng.poisson(0.15 * age), 0, 8))
        # chance of BER rises with age, previous repairs, a risky fault and a complex board
        risk = -3.2 + 0.16 * age + 0.45 * previous + fault_risk + board_risk + rng.normal(0, 0.6)
        ber = rng.random() < 1 / (1 + np.exp(-risk))
        hours = fault_hours * complexity + 0.05 * age + 0.3 * previous + rng.normal(0, 0.5)
        rows.append({"board_type": board, "age_years": age, "previous_repairs": previous,
                     "note": make_note(fault), "fault": fault, "outcome": "BER" if ber else "Repairable",
                     "repair_hours": round(float(np.clip(hours, 0.5, 12)), 1)})
    return pd.DataFrame(rows)


# =====================================================================
# Part 4. ML MODELS
# =====================================================================
# Model 1 - fault classifier:  note text -> fault         (TF-IDF + Logistic Regression)
# Model 2 - repair predictor:  board type, fault, age, previous repairs
#              -> BER risk     (Random Forest classifier)
#              -> repair hours (Random Forest regressor)
# Test scores use a 20% test set the models never saw in training; the algorithm
# comparison uses 5-fold cross-validation on the other 80%.

INPUTS = ["board_type", "fault", "age_years", "previous_repairs"]


def train_models():
    from sklearn import __version__ as sklearn_version
    from sklearn.compose import ColumnTransformer
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, recall_score, roc_auc_score
    from sklearn.model_selection import cross_val_score, train_test_split
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.svm import LinearSVC

    df = make_records()
    df.to_csv(DATA / "repair_records.csv", index=False)
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["fault"])
    metrics = {"records": len(df), "test_jobs": len(test), "ber_share": round((df["outcome"] == "BER").mean(), 2),
               "sklearn_version": sklearn_version}

    # ---- Model 1: fault classifier. Compare three text classifiers with 5-fold cross-validation.
    def text_model(classifier):
        # TF-IDF turns a note into numbers: words and word pairs that are frequent in
        # this note but rare in other notes get high weights
        return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
                         ("clf", classifier)])

    candidates = {"Naive Bayes": MultinomialNB(),
                  "Logistic Regression": LogisticRegression(C=5, max_iter=2000),
                  "Linear SVM": LinearSVC()}
    metrics["fault_comparison"] = {}
    for name, clf in candidates.items():
        scores = cross_val_score(text_model(clf), train["note"], train["fault"], cv=5, scoring="f1_macro")
        metrics["fault_comparison"][name] = round(scores.mean(), 3)

    # we use Logistic Regression, not the SVM: it also gives a probability for each fault
    fault_model = text_model(LogisticRegression(C=5, max_iter=2000)).fit(train["note"], train["fault"])
    predicted = fault_model.predict(test["note"])
    metrics["fault_accuracy"] = round(accuracy_score(test["fault"], predicted), 3)
    metrics["fault_f1"] = round(f1_score(test["fault"], predicted, average="macro"), 3)
    metrics["fault_labels"] = list(fault_model.classes_)
    metrics["fault_confusion"] = confusion_matrix(test["fault"], predicted, labels=fault_model.classes_).tolist()

    # ---- Model 2: Random Forests on the four job inputs
    def forest(model):
        one_hot = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), ["board_type", "fault"]),
                                     ("num", "passthrough", ["age_years", "previous_repairs"])],
                                    sparse_threshold=0)       # plain table, not a sparse matrix
        return Pipeline([("prep", one_hot), ("model", model)])

    ber_train = (train["outcome"] == "BER").astype(int)     # 1 = BER, 0 = Repairable
    ber_test = (test["outcome"] == "BER").astype(int)
    ber_model = forest(RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=5,
                                              class_weight="balanced", random_state=SEED))
    ber_model.fit(train[INPUTS], ber_train)
    risk = ber_model.predict_proba(test[INPUTS])[:, 1]
    always_repairable = DummyClassifier().fit(train[INPUTS], ber_train)     # the baseline to beat
    metrics["ber_accuracy"] = round(accuracy_score(ber_test, risk >= 0.5), 3)
    metrics["ber_baseline_accuracy"] = round(always_repairable.score(test[INPUTS], ber_test), 3)
    metrics["ber_auc"] = round(roc_auc_score(ber_test, risk), 3)
    metrics["ber_recall"] = round(recall_score(ber_test, risk >= 0.5), 3)     # share of BER boards caught

    hours_model = forest(RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=5, random_state=SEED))
    hours_model.fit(train[INPUTS], train["repair_hours"])
    average_guess = DummyRegressor().fit(train[INPUTS], train["repair_hours"])  # the baseline to beat
    metrics["hours_mae"] = round(mean_absolute_error(test["repair_hours"], hours_model.predict(test[INPUTS])), 2)
    metrics["hours_baseline_mae"] = round(mean_absolute_error(test["repair_hours"], average_guess.predict(test[INPUTS])), 2)

    for name, model in [("ber_importance", ber_model), ("hours_importance", hours_model)]:
        metrics[name] = {k: round(v, 3) for k, v in importance(model).items()}

    MODELS.mkdir(exist_ok=True)
    joblib.dump({"fault": fault_model, "ber": ber_model, "hours": hours_model}, MODELS / "ml_models.joblib")
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def input_of(column):
    """Which of the 4 inputs a model column belongs to ('cat__board_type_RF-COMM' -> 'board_type')."""
    after_prefix = column.split("__")[1]        # 'cat__board_type_RF-COMM' -> 'board_type_RF-COMM'
    for name in INPUTS:
        if after_prefix.startswith(name):
            return name


def importance(model):
    """Random Forest feature importance, with the one-hot columns added back up per input."""
    total = dict.fromkeys(INPUTS, 0.0)
    for column, value in zip(model["prep"].get_feature_names_out(), model["model"].feature_importances_):
        total[input_of(column)] += float(value)
    return total


# =====================================================================
# Part 5. EXPLANATION - why did the Random Forest give this answer?
# =====================================================================
# Each tree asks yes/no questions about the job ("age <= 7.5?"). Every answer
# moves the tree's estimate from one node to the next, and we credit that change
# to the input the question was about. Averaged over all 200 trees:
#
#     prediction = starting value + contribution of each input        (exactly)

def explain(model, job):
    """job: one-row DataFrame. Returns (starting value, {input: contribution}, prediction)."""
    row = model["prep"].transform(job)
    columns = [input_of(c) for c in model["prep"].get_feature_names_out()]
    is_classifier = hasattr(model["model"], "predict_proba")
    trees = model["model"].estimators_
    start, parts = 0.0, dict.fromkeys(INPUTS, 0.0)
    for tree in trees:
        t = tree.tree_
        if is_classifier:
            estimate = t.value[:, 0, 1]             # at each node: the (weighted) share of BER jobs
        else:
            estimate = t.value[:, 0, 0]             # at each node: the average repair hours
        node = 0
        start += estimate[0]
        while t.children_left[node] != -1:         # walk down until we reach a leaf
            go_left = row[0, t.feature[node]] <= t.threshold[node]
            child = t.children_left[node] if go_left else t.children_right[node]
            parts[columns[t.feature[node]]] += estimate[child] - estimate[node]
            node = child
    start /= len(trees)
    parts = {k: v / len(trees) for k, v in parts.items()}
    return start, parts, start + sum(parts.values())


if __name__ == "__main__":
    if sys.argv[1:] == ["train"]:
        print(json.dumps(train_models(), indent=2))
    else:
        print(__doc__)
