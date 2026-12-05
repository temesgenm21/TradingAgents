"""OpenRouter and the direct Codex subscription flow used by codex-direct/demo.py."""

import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import httpx

CODEX_ENDPOINT = "https://chatgpt.com/backend-api/codex/responses"


def read_events(lines, deadline: float | None = None):
    """Read SSE frames, including multiline data and an unterminated final frame."""
    data = []
    for line in lines:
        if deadline is not None and time.monotonic() > deadline:
            raise RuntimeError("Codex response exceeded the configured time budget")
        line = line.decode("utf-8") if isinstance(line, bytes) else line
        line = line.rstrip("\r\n")
        if line == "":
            if data:
                payload = "\n".join(data)
                if payload == "[DONE]":
                    return
                yield json.loads(payload)
                data = []
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
    if data and "\n".join(data) != "[DONE]":
        yield json.loads("\n".join(data))


def consume_codex_response(lines, deadline: float | None = None) -> dict:
    deltas = []
    for event in read_events(lines, deadline):
        kind = event.get("type")
        if kind == "response.output_text.delta":
            deltas.append(event.get("delta", ""))
        elif kind in {"response.failed", "response.incomplete", "error", "response.refusal.delta"}:
            raise RuntimeError(f"Codex returned {kind}; no successful report was recorded")
        elif kind == "response.completed":
            response = event["response"]
            if response.get("status") != "completed":
                raise RuntimeError("Codex completion has an unsuccessful status")
            text = "".join(
                block.get("text", "")
                for item in response.get("output", [])
                for block in item.get("content", [])
                if block.get("type") == "output_text"
            )
            return {"text": text or "".join(deltas), "usage": response.get("usage", {})}
    raise RuntimeError("Codex stream ended before response.completed")


@dataclass
class GoldLLM:
    provider: str
    model: str
    codex_auth_file: str | None = None
    timeout: int = 120

    def __post_init__(self):
        if self.provider not in {"openrouter", "codex"}:
            raise ValueError("Gold LLM provider must be openrouter or codex")
        if not self.model:
            raise ValueError("Choose an explicit model ID from the provider's live catalog")

    def codex_headers(self):
        filename = self.codex_auth_file or os.environ.get(
            "GOLD_CODEX_AUTH_FILE", "~/.codex/auth.json"
        )
        path = Path(filename).expanduser()
        if not path.is_file():
            raise RuntimeError(
                "Codex auth file missing. Sign in with the official Codex CLI or your demo.py login, then set GOLD_CODEX_AUTH_FILE."
            )
        tokens = json.loads(path.read_text()).get("tokens") or {}
        if not tokens.get("access_token") or not tokens.get("account_id"):
            raise RuntimeError(
                "Expected ChatGPT OAuth credentials, not an API key. Use your demo.py login and select its .auth/auth.json."
            )
        return {
            "Authorization": "Bearer " + tokens["access_token"],
            "ChatGPT-Account-Id": tokens["account_id"],
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "User-Agent": "goldagents/0.1",
        }

    def invoke(self, instructions: str, prompt: str) -> dict:
        if self.provider == "openrouter":
            # Reuse Tauric's provider routing, including OPENROUTER_API_KEY.
            from tradingagents.llm_clients import create_llm_client

            proxies = urllib.request.getproxies()
            proxy = (
                None
                if urllib.request.proxy_bypass("openrouter.ai")
                else proxies.get("https", proxies.get("all"))
            )
            with httpx.Client(proxy=proxy, timeout=self.timeout) as transport:
                client = create_llm_client(
                    "openrouter",
                    self.model,
                    max_retries=2,
                    timeout=self.timeout,
                    http_client=transport,
                ).get_llm()
                message = client.invoke([("system", instructions), ("human", prompt)])
            text = message.content
            if isinstance(text, list):
                text = "".join(item.get("text", "") for item in text if isinstance(item, dict))
            return {"text": text, "usage": message.usage_metadata or {}}
        payload = {
            "model": self.model,
            "instructions": instructions,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
            "tools": [],
            "store": False,
            "stream": True,
        }
        request = urllib.request.Request(
            CODEX_ENDPOINT, data=json.dumps(payload).encode(), headers=self.codex_headers()
        )
        deadline = time.monotonic() + self.timeout
        try:
            # Match the supplied sample, including native OS proxy discovery.
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return consume_codex_response(response, deadline)
        except urllib.error.HTTPError as error:
            hint = (
                " Sign in again if the OAuth token has expired."
                if error.code == 401
                else " Check account access and the live model catalog."
            )
            # Do not log a server body, credentials, account ID, or request headers.
            raise RuntimeError(f"Codex HTTP {error.code}.{hint}") from None
        except (urllib.error.URLError, OSError):
            raise RuntimeError(
                "Codex connection failed; check network/proxy configuration"
            ) from None

    def models(self) -> list[str]:
        if self.provider == "openrouter":
            with urllib.request.urlopen(
                "https://openrouter.ai/api/v1/models", timeout=self.timeout
            ) as response:
                return sorted(row["id"] for row in json.load(response)["data"])
        version = subprocess.run(["codex", "--version"], check=True, capture_output=True, text=True)
        match = re.search(r"\b\d+\.\d+\.\d+\b", version.stdout)
        if not match:
            raise RuntimeError("Cannot determine installed Codex CLI version")
        headers = self.codex_headers()
        headers["Accept"] = "application/json"
        url = (
            CODEX_ENDPOINT.rsplit("/", 1)[0]
            + "/models?"
            + urllib.parse.urlencode({"client_version": match.group()})
        )
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                models = json.load(response).get("models", [])
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"Codex catalog HTTP {error.code}; check login") from None
        return [
            row["slug"]
            for row in sorted(models, key=lambda x: x.get("priority", 999))
            if row.get("slug") and row.get("visibility", "list") == "list"
        ]
