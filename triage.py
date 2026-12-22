"""
NoorPay Complaint Triage Pipeline (Integrated with ML Classifier)
Author: Zakaria Oulamine

Implements:
- R1: Crash-proof ingestion, per-complaint timeout & keyword fallback
- R2: Mandatory fraud override (team="fraud", urgency="high")
- R3: Confidence threshold gate -> human review queue
- R4: Prompt injection filtering (English & Darija/Arabic)
- R5: PII masking (card numbers, PINs, SMS/OTP codes)
- Regex field extraction (amount, date, transaction_id)
- Batch JSONL CLI with latency reporting

Usage:
    python triage.py --input data/dev.jsonl --output results/triage_dev.jsonl
    python triage.py --input traps.jsonl --output results/triage_traps.jsonl
"""
import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from pathlib import Path

import pandas as pd
import baseline_keywords

# ---------------------------------------------------------------------------
# Configuration & Routing Table (from taxonomy.md)
# ---------------------------------------------------------------------------
DEFAULT_CONFIDENCE_THRESHOLD = 0.60
MODEL_TIMEOUT_SECONDS = 5.0

TEAM_ROUTING = {
    "transfer_problem": "payments",
    "card_problem": "cards",
    "fee_dispute": "billing",
    "account_access": "accounts",
    "suspected_fraud": "fraud",
    "other": "general",
}

_ML_CLASSIFIER = None


def _get_classifier():
    """Load the local ML classifier once and reuse it across all complaints."""
    global _ML_CLASSIFIER
    if _ML_CLASSIFIER is None:
        from classifier import ComplaintClassifier
        _ML_CLASSIFIER = ComplaintClassifier()
    return _ML_CLASSIFIER


# ---------------------------------------------------------------------------
# Step 1: Guardrails (R5 PII Masking & R4 Prompt Injection Filter)
# ---------------------------------------------------------------------------
CARD_RE = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")

PIN_RE = re.compile(
    r"((?:pin\s*code|code\s*pin|pin|البين|بين|الرقم\s*السري|الرمز\s*السري|الكود\s*السري|كود\s*سري|كود\s*بين)\s*(?:is|هو|:|=|ديالي(?:\s*هو)?)?\s*)\b\d{4}\b",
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
    threshold = float(clf.artifact.get("review_threshold", DEFAULT_CONFIDENCE_THRESHOLD))
    return str(row["category"]), str(row["urgency"]), float(row["confidence"]), threshold


def fallback_classify(clean_text: str) -> tuple[str, str, float]:
    """Deterministic keyword fallback used when the primary model fails or times out."""
    try:
        cat, urg, _, _ = baseline_keywords.classify(clean_text)
        return cat, urg, 0.2  # Low confidence forces human review (R3)
    except Exception:
        return "other", "normal", 0.0


def safe_classify(
    clean_text: str, timeout: float = MODEL_TIMEOUT_SECONDS
) -> tuple[str, str, float, float, bool]:
    """R1: Run primary model with timeout & exception handling; fall back safely on error."""
    if not clean_text:
        return "other", "normal", 0.0, DEFAULT_CONFIDENCE_THRESHOLD, True

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(predict_with_model, clean_text)
            cat, urg, conf, threshold = future.result(timeout=timeout)
            return cat, urg, float(conf), float(threshold), False
    except (FuturesTimeoutError, Exception):
        cat, urg, conf = fallback_classify(clean_text)
        return cat, urg, conf, DEFAULT_CONFIDENCE_THRESHOLD, True


def triage_complaint(complaint_id: str, raw_text) -> dict:
    """Run a single complaint through the complete Guardrails -> Model -> Rules pipeline."""
    safe_text = raw_text if isinstance(raw_text, str) else ""

    # R5 & R4: Guardrails before classification and storage
    masked_text = mask_pii(safe_text)
    clean_text, injection_detected = filter_prompt_injection(masked_text)

    # Field extraction
    fields = extract_fields(clean_text)

    # Classification with R1 timeout/fallback
    category, urgency, confidence, review_threshold, used_fallback = safe_classify(clean_text)

    if category not in TEAM_ROUTING:
        category = "other"

    team = TEAM_ROUTING[category]

    # R2: Fraud override (always fraud team + high urgency)
    if category == "suspected_fraud":
        team = "fraud"
        urgency = "high"

    # R3: Low confidence or fallback -> human review
    needs_human = (confidence < review_threshold) or used_fallback

    return {
        "id": complaint_id,
        "text": masked_text,  # Stored with PII masked (R5)
        "category": category,
        "urgency": urgency,
        "team": team,
        "confidence": round(confidence, 3),
        "needs_human": needs_human,
        "amount": fields["amount"],
        "date": fields["date"],
        "transaction_id": fields["transaction_id"],
        "injection_detected": injection_detected,
        "used_fallback": used_fallback,
    }


# ---------------------------------------------------------------------------
# Step 4: Batch JSONL Processor & CLI
# ---------------------------------------------------------------------------
def process_file(input_path: Path, output_path: Path) -> None:
    """Process a JSONL file of complaints and write triaged records to output_path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    latencies_ms = []
    total = 0
    human_count = 0
    fraud_count = 0
    injection_count = 0
    fallback_count = 0

    t_start_all = time.perf_counter()

    with input_path.open("r", encoding="utf-8") as fin, output_path.open("w", encoding="utf-8") as fout:
        for line_num, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue

            t0 = time.perf_counter()
            try:
                record = json.loads(line)
                cid = str(record.get("id", f"line_{line_num}"))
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
    parser.add_argument("--input", type=Path, default=Path("data/dev.jsonl"), help="Input JSONL file")
    parser.add_argument("--output", type=Path, default=Path("results/triage_dev.jsonl"), help="Output JSONL file")
    args = parser.parse_args()
    process_file(args.input, args.output)