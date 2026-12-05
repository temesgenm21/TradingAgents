import json
import urllib.error
from types import SimpleNamespace

import pytest

from tradingagents.gold.llm import CODEX_ENDPOINT, GoldLLM, consume_codex_response, read_events
from tradingagents.gold.sources import collect_fred, collect_reddit, collect_rss, collect_x


def test_sse_multiline_and_final_unclosed_frame():
    lines = [b": keepalive", b'data: {"type":', b'data: "example"}', b"", b'data: {"type":"last"}']
    assert list(read_events(lines)) == [{"type": "example"}, {"type": "last"}]


def test_codex_heartbeat_stream_has_a_deadline(monkeypatch):
    monkeypatch.setattr("tradingagents.gold.llm.time.monotonic", lambda: 11)
    with pytest.raises(RuntimeError, match="time budget"):
        list(read_events([b": heartbeat"], deadline=10))


def test_codex_completed_text_and_usage():
    events = [
        b'data: {"type":"response.output_text.delta","delta":"hello"}',
        b"",
        b'data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":3}}}',
    ]
    result = consume_codex_response(events)
    assert result == {"text": "hello", "usage": {"input_tokens": 3}}


@pytest.mark.parametrize(
    "events", [[], [b'data: {"type":"response.incomplete"}'], [b'data: {"type":"error"}']]
)
def test_codex_truncated_or_failed_stream_rejected(events):
    with pytest.raises(RuntimeError):
        consume_codex_response(events)


def test_codex_matches_demo_payload_and_auth_without_persisting(tmp_path, monkeypatch):
    auth = tmp_path / "auth.json"
    auth.write_text(
        json.dumps({"tokens": {"access_token": "test-secret", "account_id": "test-account"}})
    )
    requests_seen = []

    class Response:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def __iter__(self):
            return iter(
                [
                    b'data: {"type":"response.completed","response":{"status":"completed","output":[{"content":[{"type":"output_text","text":"ok"}]}]}}',
                    b"",
                ]
            )

    def open_request(request, **kwargs):
        requests_seen.append(request)
        return Response()

    monkeypatch.setattr("tradingagents.gold.llm.urllib.request.urlopen", open_request)
    client = GoldLLM("codex", "account-visible-model", str(auth))
    assert client.invoke("instructions", "prompt")["text"] == "ok"
    request = requests_seen[0]
    assert request.full_url == CODEX_ENDPOINT
    headers = {key.lower(): value for key, value in request.header_items()}
    assert headers["authorization"] == "Bearer test-secret"
    assert headers["chatgpt-account-id"] == "test-account"
    assert json.loads(request.data) == {
        "model": "account-visible-model",
        "instructions": "instructions",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "prompt"}]}],
        "tools": [],
        "store": False,
        "stream": True,
    }
    assert [path.name for path in tmp_path.iterdir()] == ["auth.json"]


def test_openrouter_uses_tauric_provider(monkeypatch):
    seen = {}

    def factory(provider, model, **kwargs):
        seen.update(provider=provider, model=model, **kwargs)
        return SimpleNamespace(
            get_llm=lambda: SimpleNamespace(
                invoke=lambda messages: SimpleNamespace(
                    content="report", usage_metadata={"input_tokens": 3}
                )
            )
        )

    monkeypatch.setattr("tradingagents.llm_clients.create_llm_client", factory)
    result = GoldLLM("openrouter", "provider/model").invoke("instructions", "prompt")
    assert seen["provider"] == "openrouter"
    assert seen["model"] == "provider/model"
    assert result["text"] == "report"


def test_codex_error_does_not_echo_response_secrets(tmp_path, monkeypatch):
    auth = tmp_path / "auth.json"
    auth.write_text('{"tokens":{"access_token":"secret","account_id":"account"}}')

    def denied(*args, **kwargs):
        raise urllib.error.HTTPError(CODEX_ENDPOINT, 401, "secret account", {}, None)

    monkeypatch.setattr("tradingagents.gold.llm.urllib.request.urlopen", denied)
    with pytest.raises(RuntimeError) as failure:
        GoldLLM("codex", "model", str(auth)).invoke("x", "y")
    assert "secret" not in str(failure.value)
    assert "401" in str(failure.value)


def test_fred_vintage_lag_and_revision_request(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", "fake")
    captured = {}

    def get(url, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            json=lambda: {"count": 1, "observations": [{"date": "2020-01-01", "value": "1.5"}]}
        )

    monkeypatch.setattr("tradingagents.gold.sources.get_response", get)
    records = collect_fred("DFII10", "2020-01-03")
    assert captured["params"]["realtime_start"] == "2020-01-03"
    assert captured["params"]["realtime_end"] == "2020-01-03"
    assert records[0]["available_at"] == "2020-01-05T00:00:00+00:00"
    assert "fake" not in json.dumps(records)


def test_x_records_use_capture_availability_and_no_likes(monkeypatch):
    monkeypatch.setenv("X_BEARER_TOKEN", "fake")
    body = {
        "data": [
            {
                "id": "1",
                "text": "Gold bullish",
                "created_at": "2020-01-02T10:00:00Z",
                "author_id": "a",
                "public_metrics": {"like_count": 1000},
            }
        ]
    }
    monkeypatch.setattr(
        "tradingagents.gold.sources.get_response",
        lambda *args, **kwargs: SimpleNamespace(json=lambda: body),
    )
    record = collect_x()[0]
    assert record["available_at"] > record["published_at"]
    assert "like_count" not in json.dumps(record)


def test_reddit_and_rss_normalization(monkeypatch):
    monkeypatch.setenv("REDDIT_ACCESS_TOKEN", "fake")
    monkeypatch.setenv("REDDIT_USER_AGENT", "test app")
    body = {
        "data": {
            "children": [
                {
                    "data": {
                        "created_utc": 1577959200,
                        "title": "Gold",
                        "selftext": "Bullish",
                        "permalink": "/r/Gold/comments/1",
                        "author": "a",
                    }
                }
            ]
        }
    }
    monkeypatch.setattr(
        "tradingagents.gold.sources.get_response",
        lambda *args, **kwargs: SimpleNamespace(json=lambda: body),
    )
    assert collect_reddit()[0]["source"] == "reddit:Gold"
    content = b"<rss><channel><item><title>Fed statement</title><link>https://example.org</link><pubDate>Thu, 02 Jan 2020 10:00:00 GMT</pubDate></item></channel></rss>"
    monkeypatch.setattr(
        "tradingagents.gold.sources.get_response",
        lambda *args, **kwargs: SimpleNamespace(content=content),
    )
    assert collect_rss("https://example.org/rss", "Fed", "macro")[0]["kind"] == "macro"
