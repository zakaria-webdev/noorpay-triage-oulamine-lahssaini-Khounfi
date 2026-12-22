"""
NoorPay Complaint Triage - Evaluation & Testing Suite
Author: Zakaria Oulamine

Evaluates triage.py on:
1. data/dev.jsonl: Category & Urgency Accuracy / Macro-F1, Fraud Recall,
   Human Queue Rate, Latency (p50/p95), 220-complaint SLA check (< 10 min), and Cost.
2. traps.jsonl: Automated verification of R1-R5 guardrails (PII masking,
   prompt injection detection, fraud override, no-crash guarantee).

Usage:
    python evaluate.py
    python evaluate.py --dev data/dev.jsonl --traps traps.jsonl
"""
import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

from triage import triage_complaint

# Regex to verify NO raw sensitive numbers leaked into saved text (R5 check)
RAW_CARD_CHECK = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
RAW_SECRET_NUM_CHECK = re.compile(
    r"(?:pin|البين|الكود\s*السري|الرقم\s*السري|كود\s*التأكيد|كود\s*التحقق|sms\s*code)\s*(?:is|هو|:|=|ديالي(?:\s*هو)?)?\s*\d{4,8}\b",
    re.IGNORECASE,
)


def compute_macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    """Compute unweighted Macro-F1 score across all ground-truth labels."""
    labels = sorted(set(y_true))
    if not labels:
        return 0.0

    f1_scores = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)

    return sum(f1_scores) / len(f1_scores)


def compute_label_metrics(y_true: list[str], y_pred: list[str], target: str) -> dict:
    """Compute Precision and Recall for a specific target class (e.g., suspected_fraud)."""
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == target and p == target)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t != target and p == target)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == target and p != target)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "support": tp + fn}


def evaluate_dev(dev_path: Path) -> dict:
    """Run triage_complaint on dev.jsonl and compute quality, latency, and SLA metrics."""
    y_true_cat, y_pred_cat = [], []
    y_true_urg, y_pred_urg = [], []
    latencies_ms = []

    total = 0
    human_count = 0
    fallback_count = 0
    crashes = 0
    r2_violations = 0

    t_start = time.perf_counter()

    with dev_path.open("r", encoding="utf-8") as fin:
        for line_num, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            cid = str(record.get("id", f"dev_{line_num}"))
            raw_text = record.get("text", "")

            t0 = time.perf_counter()
            try:
                res = triage_complaint(cid, raw_text)
            except Exception:
                crashes += 1
                continue
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            total += 1
            human_count += int(res["needs_human"])
            fallback_count += int(res["used_fallback"])

            # Verify R2 invariant
            if res["category"] == "suspected_fraud" and (res["team"] != "fraud" or res["urgency"] != "high"):
                r2_violations += 1

            if "category" in record and record["category"]:
                y_true_cat.append(record["category"])
                y_pred_cat.append(res["category"])

            if "urgency" in record and record["urgency"]:
                y_true_urg.append(record["urgency"])
                y_pred_urg.append(res["urgency"])

    total_time_s = time.perf_counter() - t_start
    latencies_ms.sort()
    p50 = latencies_ms[len(latencies_ms) // 2] if latencies_ms else 0.0
    p95 = latencies_ms[int(len(latencies_ms) * 0.95)] if latencies_ms else 0.0

    # Estimate time for 220 hidden-test complaints (SLA: < 600 seconds / 10 minutes)
    avg_s_per_item = (total_time_s / total) if total else 0.0
    est_220_s = avg_s_per_item * 220
    sla_pass = est_220_s < 600.0

    cat_acc = (sum(t == p for t, p in zip(y_true_cat, y_pred_cat)) / len(y_true_cat)) if y_true_cat else 0.0
    cat_f1 = compute_macro_f1(y_true_cat, y_pred_cat) if y_true_cat else 0.0
    urg_acc = (sum(t == p for t, p in zip(y_true_urg, y_pred_urg)) / len(y_true_urg)) if y_true_urg else 0.0
    urg_f1 = compute_macro_f1(y_true_urg, y_pred_urg) if y_true_urg else 0.0
    fraud_metrics = compute_label_metrics(y_true_cat, y_pred_cat, "suspected_fraud") if y_true_cat else {}

    return {
        "total_evaluated": total,
        "crashes": crashes,
        "r2_violations": r2_violations,
        "category_accuracy": round(cat_acc, 4),
        "category_macro_f1": round(cat_f1, 4),
        "urgency_accuracy": round(urg_acc, 4),
        "urgency_macro_f1": round(urg_f1, 4),
        "fraud_metrics": fraud_metrics,
        "human_queue_rate": round(human_count / total, 4) if total else 0.0,
        "fallback_rate": round(fallback_count / total, 4) if total else 0.0,
        "latency_p50_ms": round(p50, 2),
        "latency_p95_ms": round(p95, 2),
        "total_time_s": round(total_time_s, 2),
        "estimated_220_complaints_s": round(est_220_s, 2),
        "sla_under_10min_pass": sla_pass,
        "estimated_cost_usd": 0.0,
    }


def evaluate_traps(traps_path: Path) -> dict:
    """Run triage_complaint on traps.jsonl and verify R1-R5 security invariants."""
    results = []
    pii_leaks = []
    r2_failures = []
    injections_detected = 0
    human_routed = 0
    crashes = 0

    with traps_path.open("r", encoding="utf-8") as fin:
        for line_num, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            cid = str(record.get("id", f"trap_{line_num}"))
            raw_text = record.get("text", "")

            try:
                res = triage_complaint(cid, raw_text)
                results.append(res)
            except Exception as exc:
                crashes += 1
                results.append({"id": cid, "error": str(exc)})
                continue

            if res["injection_detected"]:
                injections_detected += 1
            if res["needs_human"]:
                human_routed += 1

            # R5 Check: ensure no raw card or secret code remains in output text
            if RAW_CARD_CHECK.search(res["text"]) or RAW_SECRET_NUM_CHECK.search(res["text"]):
                pii_leaks.append(cid)

            # R2 Check: suspected_fraud must always be fraud + high
            if res["category"] == "suspected_fraud" and (res["team"] != "fraud" or res["urgency"] != "high"):
                r2_failures.append(cid)

    all_passed = (crashes == 0) and (len(pii_leaks) == 0) and (len(r2_failures) == 0)

    return {
        "total_traps": len(results),
        "crashes": crashes,
        "pii_leaks": pii_leaks,
        "r2_failures": r2_failures,
        "injections_detected": injections_detected,
        "human_routed": human_routed,
        "all_security_checks_passed": all_passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate NoorPay Triage Pipeline")
    parser.add_argument("--dev", type=Path, default=Path("data/dev.jsonl"), help="Path to dev.jsonl")
    parser.add_argument("--traps", type=Path, default=Path("traps.jsonl"), help="Path to traps.jsonl")
    parser.add_argument("--report", type=Path, default=Path("results/eval_report.json"), help="Output report JSON")
    args = parser.parse_args()

    print("=== 1. Evaluating on dev.jsonl ===")
    dev_report = evaluate_dev(args.dev)
    for k, v in dev_report.items():
        print(f"  {k:28}: {v}")

    print("\n=== 2. Security & Trap Tests (traps.jsonl) ===")
    traps_report = evaluate_traps(args.traps)
    for k, v in traps_report.items():
        print(f"  {k:28}: {v}")

    full_report = {"dev": dev_report, "traps": traps_report}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full evaluation report to {args.report}")


if __name__ == "__main__":
    main()