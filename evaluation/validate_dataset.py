"""Validate the Fortis security evaluation dataset against source documents."""

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT_DIR / "evaluation" / "security_dataset.json"


def validate_dataset():
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8-sig"))

    passed = 0
    failed = 0
    finding_ids = set()

    print(f"Dataset: {dataset['dataset_name']}")
    print(f"Version: {dataset['version']}")
    print(f"Test cases: {len(dataset['cases'])}")
    print("-" * 60)

    for case in dataset["cases"]:
        source_path = ROOT_DIR / case["source_file"]
        print(f"\n{case['id']} - {case['category']}")

        if not source_path.is_file():
            print(f"FAIL: Source file not found: {source_path}")
            failed += len(case["expected_findings"])
            continue

        source = source_path.read_text(encoding="utf-8-sig")

        for finding in case["expected_findings"]:
            finding_id = finding["id"]
            evidence = finding["evidence"]

            if finding_id in finding_ids:
                print(f"{finding_id}: FAIL - Duplicate finding ID")
                failed += 1
                continue

            finding_ids.add(finding_id)

            if isinstance(evidence, list):
                valid = bool(evidence) and all(
                    item in source for item in evidence
                )

            elif isinstance(evidence, dict):
                statements = json.loads(source)["Statement"]

                statement = next(
                    (
                        s for s in statements
                        if s.get("Sid") == finding["section"]
                    ),
                    None,
                )

                valid = (
                    statement is not None
                    and bool(evidence)
                    and all(
                        statement.get(k) == v
                        for k, v in evidence.items()
                    )
                )

            else:
                valid = False

            if valid:
                passed += 1
                print(f"{finding_id}: PASS")
            else:
                failed += 1
                print(f"{finding_id}: FAIL - Evidence mismatch")

    total = passed + failed
    pass_rate = (passed / total * 100) if total else 0

    print("\n" + "-" * 60)
    print("DATASET VALIDATION SUMMARY")
    print(f"Total findings: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Pass rate: {pass_rate:.2f}%")

    if failed == 0 and total > 0:
        print("Overall result: PASSED")
        return 0

    print("Overall result: FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(validate_dataset())
