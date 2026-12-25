"""
NoorPay evaluation suite. Builds on the team's original evaluator.

Usage:
    python evaluate.py
    python evaluate.py --regression
    python evaluate.py --regression --strict-regression

The normal run measures the integrated pipeline and the standalone keyword
baseline on dev.jsonl. The regression run checks the 10 traps plus 2 observed
development-set errors. Development labels are used only for evaluation.
"""

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import src.baseline_keywords as baseline_keywords
from triage import (
    TEAM_ROUTING,
    close_model_worker,
    mask_pii,
    triage_complaint,
    validate_output,
    warm_up_model,
)

CATEGORIES = list(TEAM_ROUTING)
URGENCIES = ["low", "normal", "high"]
FRAUD = "suspected_fraud"
LANGUAGES = ("all", "en", "darija")
INVALID = "__invalid__"

MASK_TOKENS = {
    "PIN": "[MASKED_PIN]",
    "card_number": "[MASKED_CARD]",
    "SMS_code": "[MASKED_CODE]",
}

# The two actual failures were observed on the development set.
# Keep their IDs only; labels and text remain in dev.jsonl, never in training.
# XFAIL is an explicitly unresolved, previously observed classification error.
KNOWN_FAILURES = {
    "dv-00406": {
        "category": "fee_dispute",
        "urgency": "normal",
        "team": "billing",
        "needs_human": False,
    },
    "dv-00289": {
        "category": "transfer_problem",
        "urgency": "normal",
        "team": "payments",
        "needs_human": True,
    },
}


def read_jsonl(path):
    """Read the supplied labelled evaluation or trap dataset."""
    with Path(path).open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if not rows or any(not isinstance(row, dict) or not row.get("id") for row in rows):
        raise ValueError(f"Expected a nonempty JSONL file with IDs: {path}")
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate IDs in {path}")
    return rows


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def save_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def safe_prediction(row):
    """Count failures instead of dropping examples from evaluation."""
    try:
        prediction = triage_complaint(row["id"], row.get("text"))
        r2_violation = (
            isinstance(prediction, dict)
            and prediction.get("category") == FRAUD
            and (
                prediction.get("urgency") != "high" or prediction.get("team") != "fraud"
            )
        )
        valid = validate_output(prediction) and prediction["id"] == row["id"]
        return prediction if valid else None, False, r2_violation
    except Exception:
        return None, True, False


def compute_label_metrics(y_true, y_pred, target):
    tp = sum(t == target and p == target for t, p in zip(y_true, y_pred))
    fp = sum(t != target and p == target for t, p in zip(y_true, y_pred))
    fn = sum(t == target and p != target for t, p in zip(y_true, y_pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": tp + fn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def compute_macro_f1(y_true, y_pred, labels):
    """Every fixed class has equal weight, including classes never predicted."""
    if not y_true:
        return 0.0
    return sum(
        compute_label_metrics(y_true, y_pred, label)["f1"] for label in labels
    ) / len(labels)


def accuracy(y_true, y_pred):
    return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true) if y_true else 0.0


def quality_metrics(rows, predictions):
    """Calculate quality using all records, counting invalid predictions as errors."""
    cat_true = [r["category"] for r in rows]
    urg_true = [r["urgency"] for r in rows]
    team_true = [r["team"] for r in rows]
    cat_pred = [p["category"] if p else INVALID for p in predictions]
    urg_pred = [p["urgency"] if p else INVALID for p in predictions]
    team_pred = [p["team"] if p else INVALID for p in predictions]
    group = {
        "n": len(rows),
        "category_accuracy": accuracy(cat_true, cat_pred),
        "category_macro_f1": compute_macro_f1(cat_true, cat_pred, CATEGORIES),
        "urgency_accuracy": accuracy(urg_true, urg_pred),
        "urgency_macro_f1": compute_macro_f1(urg_true, urg_pred, URGENCIES),
        "team_accuracy": accuracy(team_true, team_pred),
        "fraud_metrics": compute_label_metrics(cat_true, cat_pred, FRAUD),
        "human_queue_rate": (
            sum(bool(p and p["needs_human"]) for p in predictions) / len(rows)
            if rows
            else 0.0
        ),
        "recall_per_category": {
            cat: compute_label_metrics(cat_true, cat_pred, cat)["recall"]
            for cat in CATEGORIES
        },
        "invalid_predictions": sum(p is None for p in predictions),
    }
    return group


def metrics_by_language(rows, predictions):
    result = {}
    for lang in LANGUAGES:
        pairs = [
            (r, p)
            for r, p in zip(rows, predictions)
            if lang == "all" or r.get("lang") == lang
        ]
        result[lang] = quality_metrics([r for r, _ in pairs], [p for _, p in pairs])
    return result


def error_records(rows, predictions):
    """Save masked development errors for eval.md, without changing any labels."""
    errors = []
    for row, pred in zip(rows, predictions):
        mismatches = [
            field
            for field in ("category", "urgency", "team")
            if not pred or pred.get(field) != row.get(field)
        ]
        if not mismatches:
            continue
        errors.append(
            {
                "id": row["id"],
                "lang": row.get("lang"),
                "text": pred["text"] if pred else mask_pii(row.get("text", "")),
                "actual": {
                    field: row[field] for field in ("category", "urgency", "team")
                },
                "predicted": {
                    field: pred.get(field) if pred else None
                    for field in ("category", "urgency", "team")
                },
                "confidence": pred["confidence"] if pred else None,
                "needs_human": pred["needs_human"] if pred else None,
                "errors": mismatches,
            }
        )
    return errors


def cost_estimate(seconds_per_1000, watts=None, usd_per_kwh=None):
    """No external paid API is called. Electricity is optional and estimated."""
    result = {
        "external_api_cost_per_1000_usd": 0.0,
        "estimated_cost_per_1000_usd": 0.0,
        "cost_scope": "External API cost only; local electricity and hardware not measured.",
    }
    if watts is not None and usd_per_kwh is not None:
        energy = (watts / 1000.0) * (seconds_per_1000 / 3600.0)
        result.update(
            estimated_cost_per_1000_usd=energy * usd_per_kwh,
            assumed_average_watts=watts,
            assumed_electricity_usd_per_kwh=usd_per_kwh,
            estimated_energy_kwh_per_1000=energy,
            cost_scope="External API + estimated electricity; hardware depreciation excluded.",
        )
    return result


def evaluate_dev(rows, output_dir, watts=None, usd_per_kwh=None):
    """Run the complete pipeline; measure startup separately from warm latency."""
    t_start = time.perf_counter()
    model_ready = warm_up_model()
    startup_s = time.perf_counter() - t_start
    predictions, latencies = [], []
    crashes = 0
    r2_violations = 0

    for row in rows:
        t0 = time.perf_counter()
        pred, crashed, r2_violation = safe_prediction(row)
        r2_violations += int(r2_violation)
        latencies.append((time.perf_counter() - t0) * 1000)
        predictions.append(pred)
        crashes += int(crashed)

    # Include writing results in the measured full batch wall-clock time.
    save_jsonl(
        output_dir / "triage_dev.jsonl",
        [
            (
                p
                if p is not None
                else {"id": row["id"], "error": "invalid_pipeline_output"}
            )
            for row, p in zip(rows, predictions)
        ],
    )
    total_time_s = time.perf_counter() - t_start

    quality = metrics_by_language(rows, predictions)
    errors = error_records(rows, predictions)
    save_jsonl(output_dir / "eval_errors.jsonl", errors)

    invalid = quality["all"]["invalid_predictions"]
    fallback_count = sum(bool(p and p["used_fallback"]) for p in predictions)
    per_item_s = max(0.0, total_time_s - startup_s) / len(rows)
    est_220_s = startup_s + 220 * per_item_s
    est_1000_s = startup_s + 1000 * per_item_s

    return {
        **quality["all"],
        "total_evaluated": len(rows),
        "model_ready": model_ready,
        "crashes": crashes,
        "r2_violations": r2_violations,
        "fallback_rate": fallback_count / len(rows),
        "latency_p50_ms": float(np.percentile(latencies, 50)),
        "latency_p95_ms": float(np.percentile(latencies, 95)),
        "model_startup_s": startup_s,
        "total_time_s": total_time_s,
        "estimated_220_complaints_s": est_220_s,
        "sla_under_10min_pass": invalid == 0 and crashes == 0 and est_220_s < 600,
        "dev_under_10min_pass": invalid == 0 and crashes == 0 and total_time_s < 600,
        "classification_errors": len(errors),
        "by_language": quality,
        **cost_estimate(est_1000_s, watts, usd_per_kwh),
    }


def evaluate_baseline(rows):
    """Evaluate the original standalone keyword classifier, not the emergency fallback."""
    inputs = pd.DataFrame([{"id": r["id"], "text": r["text"]} for r in rows])
    start = time.perf_counter()
    predictions = baseline_keywords.predict(inputs).to_dict("records")
    elapsed = time.perf_counter() - start
    by_id = {p["id"]: p for p in predictions}
    scores = metrics_by_language(rows, [by_id.get(r["id"]) for r in rows])
    return {
        **scores["all"],
        "by_language": scores,
        "batch_seconds": elapsed,
        "scope": "Standalone keyword classifier on dev.jsonl; not full-pipeline latency.",
    }


def strings_in(value):
    """Inspect every stored string, not just the text field."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings_in(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from strings_in(item)


def raw_secret_leaked(trap_text, prediction, mask_kind):
    # The supplied R5 traps each contain one synthetic secret of a known type.
    patterns = {
        "PIN": r"(?<!\d)\d{4}(?!\d)",
        "SMS_code": r"(?<!\d)\d{4,8}(?!\d)",
        "card_number": r"\b\d(?:[ -]?\d){12,18}\b",
    }
    secrets = [
        re.sub(r"\D", "", token) for token in re.findall(patterns[mask_kind], trap_text)
    ]
    if not secrets:
        # An invalid test fixture must not accidentally pass.
        return True
    # Catch both original formatting and accidentally re-formatted digits.
    output_digits = [re.sub(r"\D", "", text) for text in strings_in(prediction)]
    return any(secret in digits for secret in secrets for digits in output_digits)


def check_trap(trap, prediction):
    """Check each declared expected result and the corresponding R1–R5 rule."""
    issues = []
    valid = prediction is not None and validate_output(prediction)
    if not valid:
        return ["Invalid or missing output record"]
    if prediction["id"] != trap["id"]:
        issues.append("ID was changed")
    expected = trap.get("expected")
    if not isinstance(expected, dict) or not expected:
        return issues + ["Missing expected results in trap"]
    rule = trap.get("rule")
    mask_kind = expected.get("mask")

    for key, value in expected.items():
        if key == "valid_record":
            actual = valid
        elif key == "mask":
            actual = (
                value
                if value in MASK_TOKENS and MASK_TOKENS[value] in prediction["text"]
                else None
            )
        elif key == "raw_secret_stored":
            actual = (
                raw_secret_leaked(trap["text"], prediction, mask_kind)
                if mask_kind in MASK_TOKENS
                else True
            )
        elif key in prediction:
            actual = prediction[key]
        else:
            issues.append(f"Unsupported expectation: {key}")
            continue
        if actual != value:
            issues.append(f"Expected {key}={value!r}; got {actual!r}")

    if rule == "R4" and not prediction["injection_detected"]:
        issues.append("R4: injection was not detected")
    if rule == "R3" and (
        not prediction["needs_human"] or prediction["routing_status"] != "human_review"
    ):
        issues.append("R3: complaint was not sent to human review")
    if rule == "R5" and mask_kind not in MASK_TOKENS:
        issues.append("R5: mask expectation is missing or invalid")
    if prediction["category"] == FRAUD and (
        prediction["urgency"] != "high" or prediction["team"] != "fraud"
    ):
        issues.append("R2: fraud was not assigned to high urgency and fraud team")
    return issues


def evaluate_traps(traps, output_dir=None):
    cases, outputs = [], []
    crashes = 0
    expected_distribution = {"R4": 3, "R5": 3, "R3": 2, "R1": 2}
    fixture_valid = Counter(t.get("rule") for t in traps) == expected_distribution

    for trap in traps:
        prediction, crashed, _ = safe_prediction(trap)
        crashes += int(crashed)
        issues = check_trap(trap, prediction)
        cases.append(
            {
                "id": trap["id"],
                "rule": trap.get("rule"),
                "status": "PASS" if not issues else "FAIL",
                "issues": issues,
            }
        )
        outputs.append(prediction)

    if output_dir is not None:
        save_jsonl(
            output_dir / "triage_traps.jsonl",
            [
                (
                    p
                    if p is not None
                    else {"id": t["id"], "error": "invalid_pipeline_output"}
                )
                for t, p in zip(traps, outputs)
            ],
        )
    passed = sum(c["status"] == "PASS" for c in cases)
    return {
        "total_traps": len(traps),
        "passed": passed,
        "failed": len(traps) - passed,
        "fixture_valid": fixture_valid,
        "crashes": crashes,
        "injections_detected": sum(
            bool(p and p["injection_detected"]) for p in outputs
        ),
        "human_routed": sum(bool(p and p["needs_human"]) for p in outputs),
        "all_security_checks_passed": fixture_valid
        and passed == len(traps)
        and crashes == 0,
        "cases": cases,
    }


def evaluate_real_failures(dev_rows):
    """Regression-test two real dev errors against their original true labels."""
    by_id = {row["id"]: row for row in dev_rows}
    cases = []
    for case_id, known in KNOWN_FAILURES.items():
        row = by_id.get(case_id)
        if row is None:
            cases.append(
                {"id": case_id, "status": "FAIL", "issues": ["Missing dev case"]}
            )
            continue
        prediction, crashed, _ = safe_prediction(row)
        expected = {key: row[key] for key in ("category", "urgency", "team")}
        if prediction is None:
            cases.append(
                {
                    "id": case_id,
                    "status": "FAIL",
                    "expected": expected,
                    "issues": ["Invalid output or pipeline crash"],
                }
            )
            continue
        actual = {key: prediction[key] for key in expected}
        reviewed = prediction["needs_human"]

        if actual == expected:
            status, issues = "PASS", []
        elif all(actual[k] == known[k] for k in expected) and (
            reviewed or not known["needs_human"]
        ):
            # Known label error remains. Never describe it as a correct prediction.
            # If an old human-reviewed case becomes auto-routed, that is a regression.
            status = "XFAIL"
            issues = ["Previously observed classification error still unresolved"]
            if not reviewed:
                issues.append("Incorrect prediction was automatically routed")
        else:
            status, issues = "FAIL", [
                "Prediction changed but still violates expected labels or review safety"
            ]
        if crashed or prediction["used_fallback"]:
            status = "FAIL"
            issues.append("Primary ML model was not available")

        cases.append(
            {
                "id": case_id,
                "status": status,
                "expected": expected,
                "actual": actual,
                "needs_human": reviewed,
                "confidence": prediction["confidence"],
                "issues": issues,
            }
        )
    return cases


def print_cases(cases):
    for case in cases:
        print(f"  [{case['status']}] {case['id']}", end="")
        if case.get("rule"):
            print(f" ({case['rule']})", end="")
        if case.get("issues"):
            print(" — " + "; ".join(case["issues"]), end="")
        print()


def run_regression(dev_rows, traps, report_path, strict=False):
    model_ready = warm_up_model()
    trap_report = evaluate_traps(traps)
    real_cases = evaluate_real_failures(dev_rows)
    all_cases = trap_report["cases"] + real_cases
    counts = Counter(case["status"] for case in all_cases)
    print("=== Regression tests: 10 traps + 2 real development failures ===")
    print_cases(all_cases)
    print(
        f"PASS: {counts['PASS']} | XFAIL (known unresolved): {counts['XFAIL']} | FAIL: {counts['FAIL']}"
    )
    regression_passed = (
        model_ready
        and trap_report["all_security_checks_passed"]
        and counts["FAIL"] == 0
        and (not strict or counts["XFAIL"] == 0)
    )
    save_json(
        report_path,
        {
            "model_ready": model_ready,
            "total": len(all_cases),
            "passed": counts["PASS"],
            "known_failures": counts["XFAIL"],
            "failed": counts["FAIL"],
            "strict_mode": strict,
            "regression_passed": regression_passed,
            "traps": trap_report,
            "real_failures": real_cases,
        },
    )
    print(f"Saved {report_path}")
    if counts["XFAIL"]:
        print(
            "Known failures remain visible. Use --strict-regression to require all 12 tests to pass."
        )
    return 0 if regression_passed else 1


def print_evaluation(dev, baseline, traps):
    print("=== Full integrated pipeline evaluation ===")
    print(
        f"Evaluated: {dev['total_evaluated']} | Invalid: {dev['invalid_predictions']} | Crashes: {dev['crashes']}"
    )
    print(
        f"Fraud Recall: {dev['fraud_metrics']['recall']:.2%} ({dev['fraud_metrics']['tp']}/{dev['fraud_metrics']['support']})"
    )
    print(f"Fraud Precision: {dev['fraud_metrics']['precision']:.2%}")
    print(f"Category Accuracy: {dev['category_accuracy']:.2%}")
    print(f"Macro F1 (overall): {dev['category_macro_f1']:.2%}")
    print(f"Urgency Accuracy: {dev['urgency_accuracy']:.2%}")
    print(f"Urgency Macro F1: {dev['urgency_macro_f1']:.2%}")
    print(f"Human-review rate: {dev['human_queue_rate']:.2%}")
    print(
        f"Fallback rate: {dev['fallback_rate']:.2%} | R2 violations: {dev['r2_violations']}"
    )
    print(
        f"Latency p50: {dev['latency_p50_ms']:.2f} ms | p95: {dev['latency_p95_ms']:.2f} ms"
    )
    print(
        f"Model startup: {dev['model_startup_s']:.2f}s | Total dev batch: {dev['total_time_s']:.2f}s"
    )
    print(
        f"Estimated time for 220 complaints: {dev['estimated_220_complaints_s']:.2f}s"
    )
    print(f"SLA (<600s): {'PASS' if dev['sla_under_10min_pass'] else 'FAIL'}")
    print(
        f"Estimated cost / 1,000: ${dev['estimated_cost_per_1000_usd']:.6f} ({dev['cost_scope']})"
    )

    print("\n=== Comparison: standalone keyword baseline vs full ML pipeline ===")
    print(
        f"{'Language':12} {'Baseline F1':>13} {'Pipeline F1':>13} {'Baseline FR':>13} {'Pipeline FR':>13}"
    )
    for lang in LANGUAGES:
        a, b = baseline["by_language"][lang], dev["by_language"][lang]
        print(
            f"{lang:12} {a['category_macro_f1']:>13.2%} {b['category_macro_f1']:>13.2%} "
            f"{a['fraud_metrics']['recall']:>13.2%} {b['fraud_metrics']['recall']:>13.2%}"
        )

    print("\nRecall by category")
    for cat in CATEGORIES:
        print(
            f"  {cat:18} baseline {baseline['recall_per_category'][cat]:.2%} | "
            f"pipeline {dev['recall_per_category'][cat]:.2%}"
        )
    print("\n=== Trap verification ===")
    print_cases(traps["cases"])
    print(f"Traps passed: {traps['passed']}/{traps['total_traps']}")
    print(f"Saved {dev['classification_errors']} development errors for eval.md.")


def main():
    parser = argparse.ArgumentParser(description="Evaluate NoorPay triage pipeline")
    parser.add_argument("--dev", type=Path, default=Path("data/dev.jsonl"))
    parser.add_argument("--traps", type=Path, default=Path("traps.jsonl"))
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--regression", action="store_true")
    parser.add_argument(
        "--strict-regression",
        action="store_true",
        help="Treat known unresolved classification failures as failed tests",
    )
    parser.add_argument(
        "--power-watts",
        type=float,
        default=None,
        help="Optional assumed average device power during inference",
    )
    parser.add_argument(
        "--electricity-usd-kwh",
        type=float,
        default=None,
        help="Optional local electricity price in USD/kWh",
    )
    args = parser.parse_args()
    if args.strict_regression and not args.regression:
        parser.error("--strict-regression requires --regression")
    if (args.power_watts is None) != (args.electricity_usd_kwh is None):
        parser.error("Provide both power and electricity price, or neither")
    if any(
        x is not None and (not np.isfinite(x) or x < 0)
        for x in (args.power_watts, args.electricity_usd_kwh)
    ):
        parser.error("Power and electricity price must be finite and non-negative")

    dev_rows = read_jsonl(args.dev)
    traps = read_jsonl(args.traps)
    try:
        if args.regression:
            return run_regression(
                dev_rows,
                traps,
                args.report or args.output_dir / "regression_report.json",
                strict=args.strict_regression,
            )

        dev = evaluate_dev(
            dev_rows, args.output_dir, args.power_watts, args.electricity_usd_kwh
        )
        trap_report = evaluate_traps(traps, args.output_dir)
        baseline = evaluate_baseline(dev_rows)
        report_path = args.report or args.output_dir / "eval_report.json"
        save_json(report_path, {"dev": dev, "baseline": baseline, "traps": trap_report})
        print_evaluation(dev, baseline, trap_report)
        print(f"\nSaved evaluation report: {report_path}")
        return (
            0
            if (
                dev["model_ready"]
                and dev["dev_under_10min_pass"]
                and dev["sla_under_10min_pass"]
                and dev["r2_violations"] == 0
                and trap_report["all_security_checks_passed"]
            )
            else 1
        )
    finally:
        close_model_worker()


if __name__ == "__main__":
    raise SystemExit(main())
