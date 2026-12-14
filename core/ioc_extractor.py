"""Extract unique security indicators from text."""

import ipaddress
import re
from urllib.parse import urlsplit


def extract_indicators(text: str) -> dict[str, list[str]]:
    """Extract candidate indicators without assigning malicious status."""

    indicators = {
        "ipv4": set(),
        "domain": set(),
        "url": set(),
        "email": set(),
        "sha256": set(),
        "md5": set(),
    }

    # IPv4 addresses
    for value in re.findall(
        r"\b(?:\d{1,3}\.){3}\d{1,3}\b", text
    ):
        try:
            address = ipaddress.ip_address(value)
            if address.version == 4:
                indicators["ipv4"].add(str(address))
        except ValueError:
            continue

    # URLs
    for value in re.findall(
        r"https?://[^\s<>\"']+", text, re.IGNORECASE
    ):
        url = value.rstrip(".,;:!?)]}")
        try:
            host = urlsplit(url).hostname
        except ValueError:
            continue

        if host:
            indicators["url"].add(url)

    # Email addresses
    for value in re.findall(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,63}\b",
        text,
    ):
        indicators["email"].add(value.lower())

    # Domains
    for value in re.findall(
        r"\b(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}"
        r"[A-Za-z0-9])?\.)+[A-Za-z]{2,63}\b",
        text,
    ):
        domain = value.lower()

        # Exclude common file extensions.
        if domain.rsplit(".", 1)[-1] in {
            "exe", "dll", "txt", "json", "pdf",
            "docx", "py", "zip", "csv"
        }:
            continue

        indicators["domain"].add(domain)

    # SHA-256 hashes
    for value in re.findall(
        r"\b[a-fA-F0-9]{64}\b", text
    ):
        indicators["sha256"].add(value.lower())

    # MD5 hashes
    for value in re.findall(
        r"\b[a-fA-F0-9]{32}\b", text
    ):
        indicators["md5"].add(value.lower())

    return {
        kind: sorted(values)
        for kind, values in indicators.items()
    }
