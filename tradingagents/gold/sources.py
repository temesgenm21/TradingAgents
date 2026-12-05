"""Opt-in collectors. Replay never calls this module or the internet."""

import os
import re
import urllib.request
import xml.etree.ElementTree as ET
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime

import requests

from .evidence import evidence_item


def get_response(url: str, *, params=None, headers=None):
    try:
        response = requests.get(
            url,
            params=params,
            headers=headers,
            timeout=(15, 60),
            proxies=urllib.request.getproxies(),
        )
    except requests.RequestException:
        # API keys may be query parameters; never include the request URL in an error.
        raise RuntimeError("Data request failed; check network and provider access") from None
    if response.status_code != 200:
        raise RuntimeError(f"Data provider returned HTTP {response.status_code}")
    return response


def required_token(name: str) -> str:
    token = os.environ.get(name)
    if not token:
        raise ValueError(f"Set {name} for this optional collector")
    return token


def collect_rss(url: str, source: str, kind: str = "news") -> list[dict]:
    if not url.startswith("https://"):
        raise ValueError("Use an explicit HTTPS RSS URL from a permitted publisher")
    response = get_response(url)
    collected = datetime.now(UTC).isoformat()
    root = ET.fromstring(response.content)
    records = []
    for item in root.findall(".//item"):
        published = item.findtext("pubDate")
        if not published:
            continue
        stamp = parsedate_to_datetime(published)
        if stamp.tzinfo is None:
            continue
        text = (item.findtext("title") or "") + "\n" + (item.findtext("description") or "")
        records.append(
            evidence_item(
                source,
                kind,
                text.strip(),
                item.findtext("link") or url,
                stamp.isoformat(),
                collected,
            )
        )
    return records


def collect_gdelt(query: str = "(gold OR bullion OR XAUUSD) sourcelang:english") -> list[dict]:
    response = get_response(
        "https://api.gdeltproject.org/api/v2/doc/doc",
        params={
            "query": query,
            "mode": "artlist",
            "format": "json",
            "maxrecords": 100,
            "timespan": "1d",
            "sort": "DateDesc",
        },
    )
    collected = datetime.now(UTC).isoformat()
    records = []
    for article in response.json().get("articles", []):
        # seendate is GDELT's discovery time, not a verified publisher timestamp.
        seen = datetime.strptime(article["seendate"], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
        record = evidence_item(
            "gdelt:" + article.get("domain", "unknown"),
            "news",
            article["title"],
            article["url"],
            seen.isoformat(),
            collected,
        )
        record["publication_time_basis"] = "GDELT discovery time; original publication unverified"
        records.append(record)
    return records


def collect_x(query: str = '(XAUUSD OR bullion OR "gold price") -is:retweet lang:en') -> list[dict]:
    response = get_response(
        "https://api.x.com/2/tweets/search/recent",
        params={"query": query, "max_results": 100, "tweet.fields": "created_at,author_id"},
        headers={"Authorization": "Bearer " + required_token("X_BEARER_TOKEN")},
    )
    collected = datetime.now(UTC).isoformat()
    return [
        evidence_item(
            "x",
            "social",
            post["text"],
            f"https://x.com/i/web/status/{post['id']}",
            post["created_at"],
            collected,
            post.get("author_id"),
        )
        for post in response.json().get("data", [])
    ]


def collect_reddit(subreddit: str = "Gold") -> list[dict]:
    if not re.fullmatch(r"[A-Za-z0-9_]{2,30}", subreddit):
        raise ValueError("Invalid subreddit name")
    response = get_response(
        f"https://oauth.reddit.com/r/{subreddit}/new",
        params={"limit": 100, "raw_json": 1},
        headers={
            "Authorization": "Bearer " + required_token("REDDIT_ACCESS_TOKEN"),
            "User-Agent": required_token("REDDIT_USER_AGENT"),
        },
    )
    collected = datetime.now(UTC).isoformat()
    records = []
    for child in response.json().get("data", {}).get("children", []):
        post = child["data"]
        stamp = datetime.fromtimestamp(post["created_utc"], UTC).isoformat()
        text = post.get("title", "") + "\n" + post.get("selftext", "")
        records.append(
            evidence_item(
                "reddit:" + subreddit,
                "social",
                text.strip(),
                "https://www.reddit.com" + post["permalink"],
                stamp,
                collected,
                post.get("author"),
            )
        )
    return records


def collect_fred(series: str, vintage: str, observation_start: str = "2000-01-01") -> list[dict]:
    """One explicitly chosen ALFRED vintage, not today's revised history.

    FRED supplies vintage dates, not exact release times. Conservatively make
    this entire vintage available at 00:00 UTC two days later; a historical
    release-time archive can supply a less conservative timestamp separately.
    Repeating this for many vintage dates builds a point-in-time feature store.
    """
    vintage_day = datetime.strptime(vintage, "%Y-%m-%d").replace(tzinfo=UTC)
    if vintage_day.date() > datetime.now(UTC).date():
        raise ValueError("Cannot request a future vintage")
    records, offset = [], 0
    while True:
        response = get_response(
            "https://api.stlouisfed.org/fred/series/observations",
            params={
                "series_id": series,
                "api_key": required_token("FRED_API_KEY"),
                "file_type": "json",
                "realtime_start": vintage,
                "realtime_end": vintage,
                "observation_start": observation_start,
                "observation_end": vintage,
                "limit": 100000,
                "offset": offset,
            },
        )
        body = response.json()
        for row in body.get("observations", []):
            if row["value"] == ".":
                continue
            records.append(
                {
                    "name": "macro_" + series.lower(),
                    "value": float(row["value"]),
                    "observation_date": row["date"],
                    "available_at": (vintage_day + timedelta(days=2)).isoformat(),
                    "vintage": vintage,
                    "source": "ALFRED",
                    "availability_basis": "conservative vintage + 2 calendar days",
                }
            )
        offset += len(body.get("observations", []))
        if offset >= int(body.get("count", offset)):
            break
        if not body.get("observations"):
            raise RuntimeError("FRED pagination ended before the advertised count")
    return records
