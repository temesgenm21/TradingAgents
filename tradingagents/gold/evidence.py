"""Archived evidence, explicit availability and deliberately narrow gold filters."""

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

KINDS = {"price", "macro", "flows", "news", "social"}
GOLD_TERMS = re.compile(
    r"\b(gold|xau(?:usd)?|bullion|comex|real yields?|federal reserve|fed|cpi|nfp)\b", re.I
)


def aware_time(value: str) -> datetime:
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Evidence timestamps require explicit timezones")
    return stamp.astimezone(UTC)


def evidence_item(
    source: str,
    kind: str,
    text: str,
    url: str,
    published_at: str,
    available_at: str,
    author: str | None = None,
) -> dict:
    if kind not in KINDS:
        raise ValueError(f"Unknown evidence kind: {kind}")
    if aware_time(available_at) < aware_time(published_at):
        raise ValueError("Evidence cannot be available before publication")
    digest = hashlib.sha256(f"{source}|{url}|{published_at}|{text}".encode()).hexdigest()[:20]
    return {
        "id": digest,
        "source": source,
        "kind": kind,
        "text": text,
        "url": url,
        "published_at": published_at,
        "available_at": available_at,
        "author": author,
    }


def select_evidence(records: list[dict], cutoff: str, max_age_days: int = 30) -> list[dict]:
    """Apply cutoff to both publication and access, deduplicate before agent fan-out.

    Scores/likes observed today do not describe a historical decision. Only the
    small allowlisted schema below reaches the model, never engagement fields.
    """
    stamp = aware_time(cutoff)
    selected, fingerprints, identifiers = [], set(), set()
    for item in records:
        clean = evidence_item(
            **{
                key: item[key]
                for key in ("source", "kind", "text", "url", "published_at", "available_at")
            },
            author=item.get("author"),
        )
        if "publication_time_basis" in item:
            clean["publication_time_basis"] = str(item["publication_time_basis"])
        age = (stamp - aware_time(clean["published_at"])).total_seconds() / 86400
        if not 0 <= age <= max_age_days or aware_time(clean["available_at"]) > stamp:
            continue
        if clean["kind"] in {"news", "social"} and not GOLD_TERMS.search(clean["text"]):
            continue
        fingerprint = re.sub(r"\W+", "", clean["text"].lower())
        if fingerprint in fingerprints or clean["id"] in identifiers:
            continue
        fingerprints.add(fingerprint)
        identifiers.add(clean["id"])
        selected.append(clean)
    return sorted(selected, key=lambda x: (x["published_at"], x["id"]))


def load_records(path: str | Path | None) -> list[dict]:
    if path is None:
        return []
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def save_new_json(path: str | Path, value: dict):
    """Refuse overwrites of forecast runs; preserve the original prospective record."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
