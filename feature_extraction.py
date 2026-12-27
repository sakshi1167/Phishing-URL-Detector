"""URL-only feature extraction shared by model training and prediction."""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlsplit


FEATURE_COLUMNS = (
    "url_length",
    "dot_count",
    "hyphen_count",
    "special_char_count",
    "has_ip_address",
    "suspicious_word_count",
    "subdomain_count",
    "uses_https",
    "is_shortened_url",
    "has_at_symbol",
    "digit_count",
    "query_parameter_count",
    "path_length",
    "hostname_length",
    "has_port",
    "has_fragment",
    "percent_encoded_count",
)

SUSPICIOUS_WORDS = (
    "account",
    "bank",
    "bonus",
    "confirm",
    "credential",
    "free",
    "login",
    "password",
    "secure",
    "signin",
    "update",
    "verify",
    "webscr",
)

SHORTENING_SERVICES = {
    "bit.ly",
    "cutt.ly",
    "is.gd",
    "ow.ly",
    "rebrand.ly",
    "shorturl.at",
    "t.co",
    "tiny.cc",
    "tinyurl.com",
}


def normalize_url(url: str) -> str:
    """Validate a URL and add HTTPS when the user omitted a scheme."""
    if not isinstance(url, str):
        raise ValueError("Enter a URL as text.")

    value = url.strip()
    if not value:
        raise ValueError("Enter a URL to analyze.")
    if any(character.isspace() or ord(character) < 32 for character in value):
        raise ValueError("The URL cannot contain spaces or control characters.")
    if re.match(r"^(javascript|data|file|vbscript|mailto):", value, re.IGNORECASE):
        raise ValueError("Only HTTP and HTTPS URLs can be analyzed.")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", value):
        value = f"https://{value}"

    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        parsed.port  # Accessing the port validates its format and range.
    except ValueError as error:
        raise ValueError(f"Invalid URL: {error}") from error

    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError("Only HTTP and HTTPS URLs can be analyzed.")
    if not hostname or "." not in hostname and hostname.lower() != "localhost":
        raise ValueError("Enter a URL with a valid hostname, such as example.com.")
    if hostname.startswith(".") or hostname.endswith("."):
        raise ValueError("The URL hostname is invalid.")

    return value


def extract_features(url: str) -> dict[str, int]:
    """Return the ordered numeric feature set used by the trained model."""
    normalized_url = normalize_url(url)
    parsed = urlsplit(normalized_url)
    hostname = (parsed.hostname or "").lower()
    labels = [label for label in hostname.split(".") if label]
    try:
        ipaddress.ip_address(hostname)
        has_ip_address = 1
    except ValueError:
        has_ip_address = 0

    lowered_url = normalized_url.lower()
    suspicious_word_count = sum(
        len(re.findall(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", lowered_url))
        for word in SUSPICIOUS_WORDS
    )

    try:
        has_port = int(parsed.port is not None)
    except ValueError as error:
        raise ValueError(f"Invalid URL port: {error}") from error

    return {
        "url_length": len(normalized_url),
        "dot_count": normalized_url.count("."),
        "hyphen_count": normalized_url.count("-"),
        "special_char_count": sum(not character.isalnum() for character in normalized_url),
        "has_ip_address": has_ip_address,
        "suspicious_word_count": suspicious_word_count,
        "subdomain_count": max(len(labels) - 2, 0),
        "uses_https": int(parsed.scheme.lower() == "https"),
        "is_shortened_url": int(hostname in SHORTENING_SERVICES),
        "has_at_symbol": int("@" in normalized_url),
        "digit_count": sum(character.isdigit() for character in normalized_url),
        "query_parameter_count": parsed.query.count("&") + int(bool(parsed.query)),
        "path_length": len(parsed.path),
        "hostname_length": len(hostname),
        "has_port": has_port,
        "has_fragment": int(bool(parsed.fragment)),
        "percent_encoded_count": len(re.findall(r"%[0-9a-fA-F]{2}", normalized_url)),
    }
