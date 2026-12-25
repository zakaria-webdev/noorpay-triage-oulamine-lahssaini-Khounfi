"""NoorPay Checkpoint 3: local supervised intent classifier.

Train:    python -m src.classifier train
Compare:  python -m src.classifier evaluate
Optional: python -m src.classifier train --backend embeddings

The model predicts one of the 77 intents, then uses the supplied taxonomy
mapping to determine category, urgency and team. Only text is a feature.
"""

import argparse
import json
import re
import time
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODEL = ROOT / "models" / "noorpay_classifier.joblib"
FRAUD = "suspected_fraud"
ENCODER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CATEGORIES = [
    "transfer_problem",
    "card_problem",
    "fee_dispute",
    "account_access",
    FRAUD,
    "other",
]
URGENCIES = ["low", "normal", "high"]
SEED = 42


def normalize(text):
    """Keep English words and Arabic letters while normalizing spelling variants."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"[\u064B-\u0652\u0640]", "", text)
    text = re.sub(r"[أإآ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه").replace("’", "'")
    return " ".join(text.split())


def vectorizer():
    # Word n-grams capture phrases; character n-grams cover spelling variants.
    common = dict(min_df=2, sublinear_tf=True, dtype=np.float32)
    return FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), **common)),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(2, 5), max_features=70000, **common
                ),
            ),
        ]
    )


def load_encoder(name=ENCODER):
    # Optional planned semantic-embedding method. Downloads public weights only.
    # Complaint text is encoded locally on CPU, no external inference API.
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Install sentence-transformers for --backend embeddings."
        ) from exc
    return SentenceTransformer(name, device="cpu")


def encode(encoder, messages):
    return encoder.encode(
        messages,
        batch_size=64,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )


def fit_model(texts, labels, backend, encoder=None, c=20):
    if backend == "tfidf":
        features = vectorizer()
        x = features.fit_transform(texts)
    else:
        features = None
        x = encode(encoder, texts)

    # One-vs-rest gives 77 binary logistic classifiers and intent probabilities.
    # Restrict native threads to prevent CPU oversubscription on laptops.
    model = OneVsRestClassifier(
        LogisticRegression(C=c, solver="liblinear", max_iter=1000, random_state=SEED)
    )
    with threadpool_limits(limits=1):
        model.fit(x, labels)
    return features, model


def probabilities(features, model, texts, encoder=None):
    x = features.transform(texts) if features is not None else encode(encoder, texts)
    return model.predict_proba(x)


def group_probabilities(p, classes, mapping):
    # Sum probabilities for all intents belonging to each of the 6 categories.
    cats = np.array([mapping[c]["category"] for c in classes])
    cat_probs = np.column_stack([p[:, cats == c].sum(axis=1) for c in CATEGORIES])
    return cats, cat_probs


def category_choices(cat_probs, fraud_threshold):
    idx = cat_probs.argmax(axis=1)
    fraud_idx = CATEGORIES.index(FRAUD)
    # Prioritize plausible fraud cases. This threshold is chosen on train only.
    idx[cat_probs[:, fraud_idx] >= fraud_threshold] = fraud_idx
    return idx


def select_threshold(cat_probs, targets):
    rows = []
    actual = targets == FRAUD
    for threshold in [0.12, 0.16, 0.20, 0.24, 0.28, 0.32, 0.40, 0.50, 1.0]:
        idx = category_choices(cat_probs, threshold)
        predicted = np.array(CATEGORIES)[idx]
        fraud = predicted == FRAUD
        recall = (actual & fraud).sum() / max(1, actual.sum())
        precision = (actual & fraud).sum() / max(1, fraud.sum())
        macro = f1_score(
            targets, predicted, labels=CATEGORIES, average="macro", zero_division=0
        )
        rows.append(
            dict(
                threshold=threshold,
                recall=float(recall),
                precision=float(precision),
                macro_f1=float(macro),
            )
        )
    # Prefer >=95% recall and >=85% precision on the internal validation split.
    # If no candidate meets both, maximize macro F1 among >=85% precision.
    eligible = [r for r in rows if r["recall"] >= 0.95 and r["precision"] >= 0.85]
    if not eligible:
        eligible = [r for r in rows if r["precision"] >= 0.85]
    if not eligible:
        eligible = rows
    chosen = max(eligible, key=lambda r: (r["macro_f1"], r["recall"]))
    return chosen


def train(backend="tfidf", path=MODEL):
    start = time.perf_counter()
    df = pd.read_json(DATA / "train.jsonl", lines=True)
    if (
        df.groupby("intent")[["category", "urgency", "team"]]
        .nunique()
        .gt(1)
        .any()
        .any()
    ):
        raise ValueError("An intent has conflicting taxonomy labels.")
    if df["intent"].nunique() != 77 or set(df.category) != set(CATEGORIES):
        raise ValueError("Unexpected supplied training taxonomy.")
    mapping = (
        df.groupby("intent")[["category", "urgency", "team"]].first().to_dict("index")
    )

    # Hold out 20% of train for thresholds. dev.jsonl is untouched during training.
    a, v = train_test_split(
        df, test_size=0.20, random_state=SEED, stratify=df.intent + "_" + df.lang
    )
    encoder = load_encoder() if backend == "embeddings" else None
    f, m = fit_model(a.text.map(normalize).tolist(), a.intent, backend, encoder)
    vp = probabilities(f, m, v.text.map(normalize).tolist(), encoder)
    _, cp = group_probabilities(vp, m.classes_, mapping)
    selected = select_threshold(cp, v.category.to_numpy())
    idx = category_choices(cp, selected["threshold"])
    confidence = cp[np.arange(len(idx)), idx]
    # Target about 15% human review on internal validation, not dev.
    review_threshold = float(np.quantile(confidence, 0.15))

    f, m = fit_model(df.text.map(normalize).tolist(), df.intent, backend, encoder)
    artifact = {
        "backend": backend,
        "features": f,
        "model": m,
        "mapping": mapping,
        "encoder_name": ENCODER if backend == "embeddings" else None,
        "fraud_threshold": selected["threshold"],
        "review_threshold": review_threshold,
        "validation": selected,
        "validation_size": len(v),
        "train_size": len(df),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path, compress=3)
    print(f"Trained on {len(df)} complaints in {time.perf_counter()-start:.1f} s")
    print(
        "Validation-only thresholds:", selected, "review:", round(review_threshold, 4)
    )
    print(f"Saved local model to {path}")


class ComplaintClassifier:
    """Load the local model once and reuse it for all micro-batches."""

    def __init__(self, path=MODEL):
        # Load models you trained locally. Never load an untrusted pickle file.
        self.artifact = joblib.load(path)
        self.model = self.artifact["model"]
        self.features = self.artifact["features"]
        self.mapping = self.artifact["mapping"]
        self.encoder = (
            load_encoder(self.artifact["encoder_name"])
            if self.artifact["backend"] == "embeddings"
            else None
        )

    def predict(self, df):
        """Input DataFrame: id, text. Output category, urgency, team, confidence, needs_human and intent."""
        rows = []
        valid = df.text.map(lambda x: isinstance(x, str) and bool(x.strip()))
        valid_positions = np.flatnonzero(valid.to_numpy())
        predictions = {}
        if len(valid_positions):
            messages = df.iloc[valid_positions].text.map(normalize).tolist()
            p = probabilities(self.features, self.model, messages, self.encoder)
            cats, cp = group_probabilities(p, self.model.classes_, self.mapping)
            idx = category_choices(cp, self.artifact["fraud_threshold"])
            for i, pos in enumerate(valid_positions):
                category = CATEGORIES[idx[i]]
                candidates = np.flatnonzero(cats == category)
                intent = str(self.model.classes_[candidates[p[i, candidates].argmax()]])
                mapped = self.mapping[intent]
                confidence = float(cp[i, idx[i]])
                # Confidence is a probability estimate, not a guarantee of correctness.
                predictions[pos] = {
                    "intent": intent,
                    "category": category,
                    "urgency": mapped["urgency"],
                    "team": mapped["team"],
                    "confidence": confidence,
                    "needs_human": confidence < self.artifact["review_threshold"],
                }
        for pos, complaint_id in enumerate(df.id):
            record = predictions.get(
                pos,
                {
                    "intent": None,
                    "category": "other",
                    "urgency": "normal",
                    "team": "general",
                    "confidence": 0.0,
                    "needs_human": True,
                },
            ).copy()
            if record["category"] == FRAUD:  # R2
                record["urgency"], record["team"] = "high", "fraud"
            rows.append({"id": complaint_id, **record})
        return pd.DataFrame(
            rows,
            columns=[
                "id",
                "intent",
                "category",
                "urgency",
                "team",
                "confidence",
                "needs_human",
            ],
        )


def measure(df, predictions):
    m = df.merge(predictions, on="id", suffixes=("", "_pred"), validate="one_to_one")
    if len(m) != len(df):
        raise ValueError("Expected one prediction per development complaint.")
    result = {}
    for key, g in [
        ("all", m),
        ("en", m[m.lang == "en"]),
        ("darija", m[m.lang == "darija"]),
    ]:
        result[key] = {
            "n": len(g),
            "accuracy": float((g.category == g.category_pred).mean()),
            "macro_f1": float(
                f1_score(
                    g.category,
                    g.category_pred,
                    labels=CATEGORIES,
                    average="macro",
                    zero_division=0,
                )
            ),
            "fraud_recall": float(
                recall_score(
                    g.category,
                    g.category_pred,
                    labels=[FRAUD],
                    average="macro",
                    zero_division=0,
                )
            ),
            "fraud_precision": float(
                precision_score(
                    g.category,
                    g.category_pred,
                    labels=[FRAUD],
                    average="macro",
                    zero_division=0,
                )
            ),
            "urgency_accuracy": float((g.urgency == g.urgency_pred).mean()),
            "team_accuracy": float((g.team == g.team_pred).mean()),
            "human_review_rate": float(g.needs_human.mean()),
            "recall_per_category": dict(
                zip(
                    CATEGORIES,
                    map(
                        float,
                        recall_score(
                            g.category,
                            g.category_pred,
                            labels=CATEGORIES,
                            average=None,
                            zero_division=0,
                        ),
                    ),
                )
            ),
        }
        if "intent_pred" in g:
            result[key]["intent_accuracy"] = float((g.intent == g.intent_pred).mean())
    return result


def evaluate(path=MODEL):
    from src.baseline_keywords import predict as keyword_predict

    df = pd.read_json(DATA / "dev.jsonl", lines=True)
    inputs = df[["id", "text"]]
    keyword = keyword_predict(inputs)
    classifier = ComplaintClassifier(path)
    start = time.perf_counter()
    pred = classifier.predict(inputs)
    elapsed = time.perf_counter() - start
    results = {
        "dataset": "dev.jsonl",
        "classifier_backend": classifier.artifact["backend"],
        "keyword": measure(df, keyword),
        "ml": measure(df, pred),
        "ml_batch_seconds": elapsed,
        "fraud_threshold": classifier.artifact["fraud_threshold"],
        "review_threshold": classifier.artifact["review_threshold"],
    }
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "ml_comparison.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    pred.to_json(
        out / "ml_predictions.jsonl", orient="records", lines=True, force_ascii=False
    )
    for key in ("all", "en", "darija"):
        print(f"\n{key.upper()} — {results['ml'][key]['n']} complaints")
        for metric in (
            "accuracy",
            "macro_f1",
            "fraud_recall",
            "fraud_precision",
            "urgency_accuracy",
            "human_review_rate",
        ):
            print(
                f"{metric:22s} keyword={results['keyword'][key][metric]:.1%}  "
                f"ML={results['ml'][key][metric]:.1%}"
            )
    print(
        f"ML inference: {len(df)} records in {elapsed:.2f} seconds (model already loaded)"
    )
    print("Saved results/ml_comparison.json and results/ml_predictions.jsonl")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "evaluate"])
    parser.add_argument("--backend", choices=["tfidf", "embeddings"], default="tfidf")
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    if args.command == "train":
        train(args.backend, args.model)
    else:
        evaluate(args.model)
