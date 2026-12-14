"""IOC extraction workflow for engagement documents."""

import re

from . import vectorstore
from .ioc_extractor import extract_indicators


INDICATOR_LABELS = {
    "ipv4": "IPv4 Addresses",
    "domain": "Domains",
    "url": "URLs",
    "email": "Email Addresses",
    "sha256": "SHA-256 Hashes",
    "md5": "MD5 Hashes",
}


def is_ioc_request(message: str) -> bool:
    """Identify explicit requests for candidate IOC extraction."""

    text = " ".join(message.lower().split())
    text = text.rstrip(".!?")

    if text == "/ioc":
        return True

    pattern = (
        r"(?:please )?"
        r"(?:extract|list|identify|find|show) "
        r"(?:all )?"
        r"(?:iocs?|indicators? of compromise|"
        r"security indicators?|candidate indicators?)"
        r"(?: (?:from|in) "
        r"(?:the )?(?:uploaded )?"
        r"(?:incident reports?|security documents?|"
        r"documents?|files?|engagement))?"
    )

    return re.fullmatch(pattern, text) is not None


def collect_engagement_indicators(
    engagement_id: str,
) -> dict:
    """Extract unique indicators with document provenance."""

    results = {
        kind: {} for kind in INDICATOR_LABELS
    }

    filenames = vectorstore.list_engagement_files(
        engagement_id
    )

    for filename in filenames:
        chunks = vectorstore.get_document_chunks(
            engagement_id, filename
        )

        for chunk in chunks:
            extracted = extract_indicators(chunk)

            for kind, values in extracted.items():
                for value in values:
                    results[kind].setdefault(
                        value, set()
                    ).add(filename)

    return {
        "files": filenames,
        "indicators": {
            kind: {
                value: sorted(sources)
                for value, sources in sorted(values.items())
            }
            for kind, values in results.items()
        },
    }


def _safe_inline(value: str) -> str:
    """Display extracted values without active Markdown links."""

    value = value.replace("`", "'")
    value = value.replace("\n", " ").replace("\r", " ")

    return f"`{value}`"


def build_ioc_reply(engagement_id: str) -> str:
    """Build a deterministic, source-attributed IOC response."""

    result = collect_engagement_indicators(
        engagement_id
    )

    if not result["files"]:
        return (
            "No uploaded documents were found in this "
            "engagement. Please upload an incident report "
            "or security document before extracting IOCs."
        )

    indicators = result["indicators"]

    total = sum(
        len(values) for values in indicators.values()
    )

    lines = [
        "## IOC Extraction Results",
        "",
        f"**Documents analysed:** {len(result['files'])}",
        f"**Unique candidate indicators:** {total}",
        "",
        "### Extraction Summary",
        "",
        "| Indicator Type | Count |",
        "|---|---:|",
    ]

    for kind, label in INDICATOR_LABELS.items():
        lines.append(
            f"| {label} | {len(indicators[kind])} |"
        )

    if total == 0:
        lines.extend([
            "",
            "No supported indicators were identified.",
        ])

    for kind, label in INDICATOR_LABELS.items():
        values = indicators[kind]

        if not values:
            continue

        lines.extend(["", f"### {label}", ""])

        for value, sources in values.items():
            source_text = ", ".join(
                _safe_inline(source)
                for source in sources
            )

            lines.append(
                f"- {_safe_inline(value)} "
                f"- Source: {source_text}"
            )

    lines.extend([
        "",
        "### Analyst Guidance",
        "",
        "These are candidate indicators extracted from "
        "uploaded documents, not confirmed malicious IOCs.",
        "",
        "Legitimate infrastructure may also appear in "
        "the results. Validate each indicator against "
        "incident context and trusted threat intelligence "
        "before taking action.",
        "",
        "Extraction is performed locally without live "
        "network scanning or external lookups.",
    ])

    return "\n".join(lines)
