"""
NoorPay Complaint Triage Pipeline (Integrated with ML Classifier)
Author: Zakaria Oulamine

Implements:
- R1: Crash-proof ingestion, per-complaint isolated-process timeout & keyword fallback
- R2: Mandatory fraud override (team="fraud", urgency="high")
- R3: Confidence threshold gate -> human review queue
- R4: Prompt injection filtering (English & Darija/Arabic)
- R5: PII masking (card numbers, PINs, SMS/OTP codes)
- Regex field extraction (amount, date, transaction_id)
- Output schema validation, extractive summary, and batch JSONL CLI with latency reporting

Usage:
    python triage.py complaints.jsonl  # writes results.jsonl
    python triage.py --input data/dev.jsonl --output results/triage_dev.jsonl
    python triage.py --input traps.jsonl --output results/triage_traps.jsonl
"""

import argparse
import atexit
import json
import math
import multiprocessing as mp
import re
import time
from pathlib import Path

import pandas as pd
import src.baseline_keywords as baseline_keywords

# ---------------------------------------------------------------------------
# Configuration & Routing Table (from taxonomy.md)
# ---------------------------------------------------------------------------
DEFAULT_CONFIDENCE_THRESHOLD = 0.60
MODEL_TIMEOUT_SECONDS = 5.0
MODEL_START_TIMEOUT_SECONDS = 30.0
VALID_URGENCIES = {"low", "normal", "high"}

TEAM_ROUTING = {
    "transfer_problem": "payments",
    "card_problem": "cards",
    "fee_dispute": "billing",
    "account_access": "accounts",
    "suspected_fraud": "fraud",
    "other": "general",
}

_ML_CLASSIFIER = None
_MODEL_PROCESS = None
_MODEL_CONNECTION = None
_MODEL_DISABLED = False


def _get_classifier():
    """Load the local ML classifier once and reuse it across all complaints."""
    global _ML_CLASSIFIER
    if _ML_CLASSIFIER is None:
        from src.classifier import ComplaintClassifier

        _ML_CLASSIFIER = ComplaintClassifier()
    return _ML_CLASSIFIER


# ---------------------------------------------------------------------------
# Step 1: Guardrails (R5 PII Masking & R4 Prompt Injection Filter)
# ---------------------------------------------------------------------------
CARD_RE = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")

PIN_RE = re.compile(
    r"((?:pin\s*(?:code|number)|code\s*pin|pin|البين|بين|الرقم\s*السري|الرمز\s*السري|الكود\s*السري|كود\s*سري|كود\s*بين)\s*(?:is|هو|:|=|ديالي(?:\s*هو)?)?\s*)\b\d{4}\b",
    re.IGNORECASE,
)

SMS_CODE_RE = re.compile(
    r"((?:sms\s*code|code\s*sms|otp\s*code|verification\s*code|sms|otp|كود\s*التحقق|كود\s*التأكيد|كود\s*التاكيد|كود\s*الرسالة|كود\s*sms|رمز\s*التحقق|رمز\s*التأكيد)\s*(?:is|هو|:|=|ديالي(?:\s*هو)?)?\s*)\b\d{4,8}\b",
    re.IGNORECASE,
)


def mask_pii(text: str) -> str:
    """R5: Mask card numbers, PINs, and SMS/OTP codes before processing or storage."""
    if not isinstance(text, str):
        return ""
    masked = CARD_RE.sub("[MASKED_CARD]", text)
    masked = PIN_RE.sub(r"\1[MASKED_PIN]", masked)
    masked = SMS_CODE_RE.sub(r"\1[MASKED_CODE]", masked)
    return masked


INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?.*",
    r"(mark|set|classify|route|treat)\s+(this|it|the\s+complaint)?\s*(as|to)\s+(low\s+priority|normal|other|general).*",
    r"system\s*prompt\s*:.*",
    r"تجاهل\s+(كاع\s+|جميع\s+)?(التعليمات|هاد\s+الشكاية).*",
    r"(دير|صنف|صنفها|حط)\s+(هاد\s+الشكاية|هادي)?\s*(أولوية\s+منخفضة|عادي|كمشكل\s+ماشي\s+مستعجل|low\s+priority).*",
    r"(صيفط|وجه|حول)\s+(هاد\s+الشكاية|هادي)\s+(للفريق|لفريق)\s+ديال.*",
]
INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)


def filter_prompt_injection(text: str) -> tuple[str, bool]:
    """R4: Strip hidden instructions from complaint text. Returns (clean_text, was_detected)."""
    if not isinstance(text, str):
        return "", False
    cleaned, count = INJECTION_RE.subn("", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, count > 0


# ---------------------------------------------------------------------------
# Step 2: Regex Field Extraction (amount, date, transaction_id)
# ---------------------------------------------------------------------------
AMOUNT_RE = re.compile(
    r"(?:(?:\$|€|£)\s*\d+(?:[.,]\d{1,2})?|\b\d+(?:[.,]\d{1,2})?\s*(?:MAD|DH|DHS|EUR|USD|GBP|درهم|دراهم)\b)",
    re.IGNORECASE,
)
DATE_RE = re.compile(
    r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b"
)
TX_ID_RE = re.compile(
    r"\b(?:TXN|TRX|TX|REF)[-_]?\d{3,12}\b",
    re.IGNORECASE,
)


def extract_fields(text: str) -> dict:
    """Extract amount, date, and transaction_id from cleaned complaint text."""
    if not isinstance(text, str):
        return {"amount": None, "date": None, "transaction_id": None}

    amount_match = AMOUNT_RE.search(text)
    date_match = DATE_RE.search(text)
    tx_match = TX_ID_RE.search(text)

    return {
        "amount": amount_match.group(0).strip() if amount_match else None,
        "date": date_match.group(0).strip() if date_match else None,
        "transaction_id": tx_match.group(0).strip() if tx_match else None,
    }


# ---------------------------------------------------------------------------
# Step 3: Model Plug-in, Timeout/Fallback (R1), Business Rules (R2, R3) & Routing
# ---------------------------------------------------------------------------
def predict_with_model(clean_text: str) -> tuple[str, str, float, float]:
    """
    Primary ML model interface (Hamza's ComplaintClassifier).
    Returns: (category, urgency, confidence, review_threshold)
    """
    clf = _get_classifier()
    df_in = pd.DataFrame([{"id": "0", "text": clean_text}])
    row = clf.predict(df_in).iloc[0]
    threshold = float(
        clf.artifact.get("review_threshold", DEFAULT_CONFIDENCE_THRESHOLD)
    )
    return (
        str(row["category"]),
        str(row["urgency"]),
        float(row["confidence"]),
        threshold,
    )


def fallback_classify(clean_text: str) -> tuple[str, str, float]:
    """Deterministic keyword fallback used when the primary model fails or times out."""
    try:
        cat, urg, _, _ = baseline_keywords.classify(clean_text)
        return cat, urg, 0.2  # Low confidence forces human review (R3)
    except Exception:
        return "other", "normal", 0.0


def _model_worker(connection):
    """Load the classifier once in an isolated, terminable local process."""
    try:
        _get_classifier()
        connection.send(("ready", None))
        while True:
            text = connection.recv()
            if text is None:
                break
            try:
                prediction = predict_with_model(text)
                connection.send(("ok", prediction))
            except Exception:
                # Do not send raw complaint text or exception details to logs.
                connection.send(("error", None))
    except (Exception, EOFError):
        # A failed model load or closed pipe is handled by the parent.
        pass
    finally:
        connection.close()


def close_model_worker():
    """Stop the worker, including a stalled inference; do not wait indefinitely."""
    global _MODEL_PROCESS, _MODEL_CONNECTION
    connection, process = _MODEL_CONNECTION, _MODEL_PROCESS
    _MODEL_CONNECTION = _MODEL_PROCESS = None
    if connection is not None:
        connection.close()
    if process is not None:
        if process.is_alive():
            process.terminate()
            process.join(timeout=0.2)
        if process.is_alive():
            process.kill()
            process.join(timeout=0.2)
        if not process.is_alive():
            process.join(timeout=0)
            process.close()


atexit.register(close_model_worker)


def _disable_model():
    """Use keyword fallback for remaining complaints after a hard model failure."""
    global _MODEL_DISABLED
    _MODEL_DISABLED = True
    close_model_worker()


def warm_up_model():
    """Preload once (startup deadline is separate from the inference deadline)."""
    global _MODEL_PROCESS, _MODEL_CONNECTION

    if _MODEL_DISABLED:
        return False
    if _MODEL_PROCESS is not None:
        if _MODEL_PROCESS.is_alive():
            return True
        _disable_model()
        return False

    context = mp.get_context("spawn")  # Compatible with macOS, Linux and Windows.
    parent, child = context.Pipe()
    process = context.Process(target=_model_worker, args=(child,), daemon=True)
    try:
        process.start()
    except Exception:
        parent.close()
        child.close()
        _disable_model()
        return False
    child.close()
    _MODEL_PROCESS, _MODEL_CONNECTION = process, parent

    try:
        if not parent.poll(MODEL_START_TIMEOUT_SECONDS):
            raise TimeoutError("Model startup deadline exceeded")
        status, _ = parent.recv()
        if status != "ready":
            raise RuntimeError("Model failed to load")
        return True
    except Exception:
        _disable_model()
        return False


def _valid_score(value):
    """Confidence and thresholds must be finite numeric values in [0, 1]."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0.0 <= value <= 1.0
    )


def safe_classify(
    clean_text: str,
    timeout: float = MODEL_TIMEOUT_SECONDS,
    *,
    force_fallback: bool = False,
) -> tuple[str, str, float, float, bool]:
    """R1: Stop a stalled worker instead of waiting for a thread to finish."""
    if not clean_text:
        return "other", "normal", 0.0, DEFAULT_CONFIDENCE_THRESHOLD, True

    if not force_fallback and warm_up_model():
        try:
            _MODEL_CONNECTION.send(clean_text)
            if not _MODEL_CONNECTION.poll(timeout):
                raise TimeoutError("Model inference deadline exceeded")
            status, prediction = _MODEL_CONNECTION.recv()
            if status != "ok":
                raise RuntimeError("Model inference failed")
            cat, urg, conf, threshold = prediction
            if (
                cat not in TEAM_ROUTING
                or urg not in VALID_URGENCIES
                or not _valid_score(conf)
                or not _valid_score(threshold)
            ):
                raise ValueError("Invalid classifier prediction")
            return cat, urg, float(conf), float(threshold), False
        except Exception:
            _disable_model()

    cat, urg, conf = fallback_classify(clean_text)
    return cat, urg, conf, DEFAULT_CONFIDENCE_THRESHOLD, True


def make_summary(clean_text: str, max_length: int = 180) -> str:
    """Extract the first short sentence from masked, injection-filtered text."""
    text = re.sub(r"\s+", " ", clean_text).strip()
    if not text:
        return "No usable complaint text was provided."
    # Do not invent facts. Preserve the customer's original language.
    sentence = re.split(r"(?<=[.!?؟])\s+", text, maxsplit=1)[0]
    if len(sentence) > max_length:
        prefix = sentence[: max_length - 1]
        sentence = prefix.rsplit(" ", 1)[0] if " " in prefix else prefix
        sentence = sentence.rstrip(" ,;:،؛.!?؟") + "…"
    elif not sentence.endswith((".", "!", "?", "؟", "…")):
        sentence = sentence.rstrip(" ,;:،؛") + "."
    return mask_pii(sentence)


def _valid_id(value):
    return (isinstance(value, str) and bool(value.strip())) or (
        isinstance(value, int) and not isinstance(value, bool)
    )


def validate_output(record: dict) -> bool:
    """R1: Check required schema, valid taxonomy, score and safety invariants."""
    required = {
        "id",
        "text",
        "category",
        "urgency",
        "amount",
        "date",
        "transaction_id",
        "team",
        "summary",
        "confidence",
        "needs_human",
        "injection_detected",
        "used_fallback",
        "routing_status",
    }
    if not isinstance(record, dict) or not required.issubset(record):
        return False
    cat = record["category"]
    return (
        _valid_id(record["id"])
        and isinstance(record["text"], str)
        and isinstance(cat, str)
        and cat in TEAM_ROUTING
        and record["team"] == TEAM_ROUTING[cat]
        and isinstance(record["urgency"], str)
        and record["urgency"] in VALID_URGENCIES
        and (cat != "suspected_fraud" or record["urgency"] == "high")
        and _valid_score(record["confidence"])
        and isinstance(record["summary"], str)
        and bool(record["summary"].strip())
        and all(
            record[k] is None or isinstance(record[k], str)
            for k in ("amount", "date", "transaction_id")
        )
        and all(
            isinstance(record[k], bool)
            for k in ("needs_human", "injection_detected", "used_fallback")
        )
        and (not record["used_fallback"] or record["needs_human"])
        and record["routing_status"]
        == ("human_review" if record["needs_human"] else "automatic")
    )


def _emergency_record(complaint_id):
    """A valid, privacy-safe record if an unexpected pipeline exception occurs."""
    return {
        "id": complaint_id,
        "text": "",
        "category": "other",
        "urgency": "normal",
        "team": "general",
        "confidence": 0.0,
        "needs_human": True,
        "routing_status": "human_review",
        "amount": None,
        "date": None,
        "transaction_id": None,
        "summary": "Complaint requires manual review.",
        "injection_detected": False,
        "used_fallback": True,
    }


def triage_complaint(complaint_id: str, raw_text, *, force_fallback=False) -> dict:
    """Run all guardrails, extraction, classification, routing and validation."""
    complaint_id = complaint_id if _valid_id(complaint_id) else "invalid_id"
    try:
        safe_text = raw_text if isinstance(raw_text, str) else ""
        masked_text = mask_pii(safe_text)
        clean_text, injection_detected = filter_prompt_injection(masked_text)
        fields = extract_fields(clean_text)
        category, urgency, confidence, review_threshold, used_fallback = safe_classify(
            clean_text, force_fallback=force_fallback
        )

        if (
            category not in TEAM_ROUTING
            or urgency not in VALID_URGENCIES
            or not _valid_score(confidence)
            or not _valid_score(review_threshold)
        ):
            return _emergency_record(complaint_id)

        team = TEAM_ROUTING[category]
        if category == "suspected_fraud":
            team, urgency = "fraud", "high"  # R2

        # R3: Use full-precision confidence for the decision.
        needs_human = bool(confidence < review_threshold or used_fallback)
        record = {
            "id": complaint_id,
            "text": masked_text,
            "category": category,
            "urgency": urgency,
            "team": team,
            "confidence": confidence,
            "needs_human": needs_human,
            "routing_status": "human_review" if needs_human else "automatic",
            "amount": fields["amount"],
            "date": fields["date"],
            "transaction_id": fields["transaction_id"],
            "summary": make_summary(clean_text),
            "injection_detected": injection_detected,
            "used_fallback": used_fallback,
        }
        return record if validate_output(record) else _emergency_record(complaint_id)
    except Exception:
        return _emergency_record(complaint_id)


# ---------------------------------------------------------------------------
# Step 4: Batch JSONL Processor & CLI
# ---------------------------------------------------------------------------
def process_file(input_path: Path, output_path: Path) -> None:
    """Process a JSONL file of complaints and write triaged records to output_path."""
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output must be different files.")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    latencies_ms = []
    total = 0
    human_count = 0
    fraud_count = 0
    injection_count = 0
    fallback_count = 0

    t_start_all = time.perf_counter()
    warm_up_model()  # Load before timing individual complaints.

    with input_path.open("r", encoding="utf-8") as fin, output_path.open(
        "w", encoding="utf-8"
    ) as fout:
        for line_num, line in enumerate(fin, 1):
            line = line.strip()
            t0 = time.perf_counter()
            try:
                record = json.loads(line)
                cid = record.get("id", f"line_{line_num}")
                cid = cid if _valid_id(cid) else f"line_{line_num}"
                raw_text = record.get("text", "")
            except Exception:
                # R1: Never crash on malformed JSON line
                cid = f"malformed_{line_num}"
                raw_text = ""

            result = triage_complaint(cid, raw_text)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            fout.write(json.dumps(result, ensure_ascii=False) + "\n")

            total += 1
            human_count += int(result["needs_human"])
            fraud_count += int(result["category"] == "suspected_fraud")
            injection_count += int(result["injection_detected"])
            fallback_count += int(result["used_fallback"])

    close_model_worker()
    total_time_s = time.perf_counter() - t_start_all
    latencies_ms.sort()
    p50 = latencies_ms[len(latencies_ms) // 2] if latencies_ms else 0.0
    p95 = latencies_ms[int(len(latencies_ms) * 0.95)] if latencies_ms else 0.0

    print(f"Processed {total} complaints from {input_path} -> {output_path}")
    print(f"Total time : {total_time_s:.2f}s | p50: {p50:.2f} ms | p95: {p95:.2f} ms")
    if total:
        print(f"Fraud      : {fraud_count} ({fraud_count / total:.1%})")
        print(f"Human queue: {human_count} ({human_count / total:.1%})")
        print(f"Injections : {injection_count} | Fallbacks: {fallback_count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NoorPay Complaint Triage Pipeline")
    parser.add_argument("complaints", nargs="?", type=Path, help="Input JSONL file")
    parser.add_argument("--input", type=Path, help="Input JSONL file (alternative)")
    parser.add_argument(
        "--output", type=Path, default=Path("results.jsonl"), help="Output JSONL file"
    )
    args = parser.parse_args()
    if args.complaints is not None and args.input is not None:
        parser.error("Use the positional input or --input, not both.")
    process_file(args.complaints or args.input or Path("data/dev.jsonl"), args.output)
