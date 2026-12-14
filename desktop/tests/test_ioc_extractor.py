import json
from pathlib import Path

from core.ioc_extractor import extract_indicators


ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "evaluation" / "datasets"


def test_soc_dataset_matches_ground_truth():
    truth = json.loads(
        (DATASET / "soc-incident-001-ground-truth.json")
        .read_text(encoding="utf-8")
    )

    text = (DATASET / truth["source_file"]).read_text(
        encoding="utf-8"
    )

    results = extract_indicators(text)

    expected = {
        (kind, value)
        for group in (
            truth["expected_suspicious_indicators"],
            truth["negative_controls"],
        )
        for kind, values in group.items()
        for value in values
    }

    actual = {
        (kind, value)
        for kind, values in results.items()
        for value in values
    }

    assert actual == expected
    assert sum(len(v) for v in results.values()) == 16


def test_duplicate_indicators():
    results = extract_indicators(
        "203.0.113.45 203.0.113.45 203.0.113.45"
    )

    assert results["ipv4"] == ["203.0.113.45"]


def test_invalid_ipv4_addresses():
    results = extract_indicators(
        "999.999.999.999 256.1.1.1 192.168.1.1"
    )

    assert results["ipv4"] == ["192.168.1.1"]


def test_domain_normalisation():
    results = extract_indicators(
        "UPDATE-SERVICE.EXAMPLE update-service.example"
    )

    assert results["domain"] == ["update-service.example"]


def test_email_and_url_extraction():
    results = extract_indicators(
        "Contact support@example.com or visit "
        "https://example.com/login."
    )

    assert results["email"] == ["support@example.com"]
    assert results["url"] == ["https://example.com/login"]
    assert results["domain"] == ["example.com"]


def test_file_names_are_not_domains():
    results = extract_indicators(
        "invoice.exe updater.dll report.pdf config.json"
    )

    assert results["domain"] == []


def test_empty_input():
    results = extract_indicators("")

    assert all(not values for values in results.values())


def test_normal_text():
    results = extract_indicators(
        "The security team completed the investigation."
    )

    assert all(not values for values in results.values())
