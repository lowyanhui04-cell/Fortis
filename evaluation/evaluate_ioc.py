"""Evaluate observed Fortis IOC extraction results."""

import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

GROUND_TRUTH_FILE = (
    BASE_DIR
    / "datasets"
    / "soc-incident-001-ground-truth.json"
)

OBSERVED_FILE = BASE_DIR / "ioc_observed_results.json"
RESULTS_FILE = BASE_DIR / "ioc_evaluation_results.json"


def flatten_indicators(indicators):
    """Represent indicators as unique type-value pairs."""

    return {
        (kind, value)
        for kind, values in indicators.items()
        for value in values
    }


def calculate_metrics(expected, observed):
    true_positives = expected & observed
    false_positives = observed - expected
    false_negatives = expected - observed

    tp = len(true_positives)
    fp = len(false_positives)
    fn = len(false_negatives)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "expected": len(expected),
        "observed": len(observed),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1_score, 4),
        "unexpected_indicators": sorted(false_positives),
        "missed_indicators": sorted(false_negatives),
    }


def main():
    ground_truth = json.loads(
        GROUND_TRUTH_FILE.read_text(encoding="utf-8")
    )

    observed_data = json.loads(
        OBSERVED_FILE.read_text(encoding="utf-8")
    )

    suspicious = flatten_indicators(
        ground_truth["expected_suspicious_indicators"]
    )

    legitimate = flatten_indicators(
        ground_truth["negative_controls"]
    )

    expected = suspicious | legitimate

    observed = flatten_indicators(
        observed_data["observed_indicators"]
    )

    raw_count = sum(
        len(values)
        for values in observed_data[
            "observed_indicators"
        ].values()
    )

    assert observed_data["dataset_id"] == ground_truth["dataset_id"]

    assert not suspicious & legitimate, (
        "Ground truth categories overlap."
    )

    assert raw_count == observed_data[
        "reported_unique_indicators"
    ], "Recorded indicator count does not match UI."

    overall = calculate_metrics(expected, observed)

    indicator_types = sorted(
        {kind for kind, _ in expected | observed}
    )

    per_type = {}

    for kind in indicator_types:
        expected_type = {
            item for item in expected if item[0] == kind
        }

        observed_type = {
            item for item in observed if item[0] == kind
        }

        per_type[kind] = calculate_metrics(
            expected_type, observed_type
        )

    observations = observed_data[
        "functional_observations"
    ]

    source_count = observations[
        "source_attributed_indicators"
    ]

    assert 0 <= source_count <= len(observed)

    source_coverage = (
        source_count / len(observed)
        if observed
        else 0.0
    )

    results = {
        "evaluation_name": "IOC Extraction Evaluation",
        "dataset_id": ground_truth["dataset_id"],
        "test_case": observed_data["test_case"],
        "evaluation_scope": "Candidate indicator extraction",
        "overall": overall,
        "per_indicator_type": per_type,
        "suspicious_indicators_recovered": len(
            suspicious & observed
        ),
        "suspicious_indicators_expected": len(suspicious),
        "legitimate_indicators_recovered": len(
            legitimate & observed
        ),
        "legitimate_indicators_expected": len(legitimate),
        "duplicate_output_entries": raw_count - len(observed),
        "duplicate_ip_reported_once": observations[
            "duplicate_ip_reported_once"
        ],
        "source_attribution_coverage": round(
            source_coverage, 4
        ),
        "analyst_guidance_displayed": observations[
            "analyst_guidance_displayed"
        ],
        "malicious_classification_false_positive_rate": None,
        "evidence": observed_data["evidence"],
        "limitations": observed_data["limitations"] + [
            "Legitimate indicators are valid extraction targets.",
            "Malicious classification false positive rate is "
            "not applicable because no classifier is implemented.",
            "Results do not establish generalisation to "
            "unseen real-world incident reports."
        ],
    }

    RESULTS_FILE.write_text(
        json.dumps(results, indent=4) + "\n",
        encoding="utf-8",
    )

    print("=" * 60)
    print("FORTIS IOC EXTRACTION EVALUATION")
    print("=" * 60)

    print(f"Dataset: {ground_truth['dataset_id']}")
    print(f"Expected indicators: {len(expected)}")
    print(f"Observed indicators: {len(observed)}")

    print("\nPER-INDICATOR RESULTS")

    for kind, metrics in per_type.items():
        print(
            f"{kind.upper():<10} "
            f"Expected: {metrics['expected']} | "
            f"Observed: {metrics['observed']} | "
            f"TP: {metrics['true_positives']} | "
            f"FP: {metrics['false_positives']} | "
            f"FN: {metrics['false_negatives']}"
        )

    print("\nOVERALL RESULTS")

    print(f"True positives: {overall['true_positives']}")
    print(f"False positives: {overall['false_positives']}")
    print(f"False negatives: {overall['false_negatives']}")

    print(f"Precision: {overall['precision']:.2%}")
    print(f"Recall: {overall['recall']:.2%}")
    print(f"F1-score: {overall['f1_score']:.4f}")

    print(
        f"Suspicious indicators recovered: "
        f"{len(suspicious & observed)}/{len(suspicious)}"
    )

    print(
        f"Legitimate indicators recovered: "
        f"{len(legitimate & observed)}/{len(legitimate)}"
    )

    print(f"Duplicate output entries: {raw_count - len(observed)}")
    print(f"Source attribution coverage: {source_coverage:.2%}")

    print("Malicious classification FPR: Not applicable")

    print(f"\nResults saved to: {RESULTS_FILE.name}")

    print("=" * 60)


if __name__ == "__main__":
    main()
    