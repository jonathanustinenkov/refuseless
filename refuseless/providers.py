"""HTTP clients for local and cloud LLMs. Standard library only."""

from __future__ import annotations

import email.utils
import http.client
import json
import socket
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

from . import config


class ProviderError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


_HINTS = {
    401: "check the API key",
    403: "the key may not have access to this model",
    404: "check the model name and the base URL",
    429: "rate limited or out of quota",
}
_RETRY_STATUS = {429, 500, 502, 503, 504}


def _parse_retry_after(header: str | None) -> float | None:
    if not header:
        return None
    try:
        return max(0.0, min(10.0, float(header)))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(header)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, min(10.0, delta))
    except (TypeError, ValueError, OverflowError):
        return None


def _post_once(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")[:600]
        except Exception:
            pass
        message = f"HTTP {exc.code} from {url}: {detail}".strip()
        hint = _HINTS.get(exc.code)
        if hint:
            message += f" ({hint})"
        retry_after = None
        if exc.code in _RETRY_STATUS and exc.headers:
            retry_after = _parse_retry_after(exc.headers.get("Retry-After"))
        raise ProviderError(message, status=exc.code, retry_after=retry_after) from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            raise ProviderError(f"timed out after {timeout:g}s waiting for {url}") from exc
        raise ProviderError(
            f"could not reach {url}: {exc.reason}. Is the server running and the address right?"
        ) from exc
    except (TimeoutError, socket.timeout) as exc:
        raise ProviderError(f"timed out after {timeout:g}s waiting for {url}") from exc
    except (http.client.HTTPException, OSError) as exc:
        raise ProviderError(f"connection error talking to {url}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ProviderError(f"provider returned non-JSON from {url}: {raw[:300]}") from exc
    if not isinstance(data, dict):
        raise ProviderError(f"unexpected response shape from {url}: {raw[:300]}")
    return data


def _post(url: str, payload: dict, headers: dict, timeout: float, retries: int = 1) -> dict:
    """POST with one quiet retry on rate limits and transient server errors."""
    for attempt in range(retries + 1):
        try:
            return _post_once(url, payload, headers, timeout)
        except ProviderError as exc:
            if exc.status not in _RETRY_STATUS or attempt >= retries:
                raise
            delay = exc.retry_after if exc.retry_after is not None else 1.0
            if delay:
                time.sleep(delay)
    raise ProviderError(f"gave up on {url}")  # pragma: no cover


def _content_to_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") in ("text", "output_text") and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return "" if content is None else str(content)


def chat(
    spec: config.ProviderSpec,
    base_url: str,
    model: str,
    api_key: str | None,
    messages: list[dict],
    *,
    temperature: float = config.DEFAULT_TEMPERATURE,
    max_tokens: int = config.DEFAULT_MAX_TOKENS,
    timeout: float = config.DEFAULT_TIMEOUT,
) -> str:
    """Send a message history (system/user/assistant dicts) and return the reply text."""
    base = base_url.rstrip("/")
    if not model:
        raise ProviderError("no model given: pass --model or set REFUSELESS_MODEL")
    if not base:
        raise ProviderError("no base URL: pass --base-url for the custom provider")

    user_agent = f"refuseless/{config.VERSION}"
    if spec.kind == "anthropic":
        system_parts = [m["content"] for m in messages if m.get("role") == "system" and m.get("content")]
        convo = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if m.get("role") != "system"
        ]
        headers = {
            "content-type": "application/json",
            "anthropic-version": "2023-06-01",
            "user-agent": user_agent,
        }
        if api_key:
            headers["x-api-key"] = api_key
        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": convo,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        data = _post(f"{base}/messages", payload, headers, timeout)
        blocks = data.get("content")
        if blocks is None:
            blocks = []
        if not isinstance(blocks, list):
            raise ProviderError(f"unexpected response shape: {json.dumps(data)[:300]}")
        return "".join(
            b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"
        )

    headers = {"content-type": "application/json", "user-agent": user_agent}
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
    }
    data = _post(f"{base}/chat/completions", payload, headers, timeout)
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError(f"unexpected response shape: {json.dumps(data)[:300]}") from exc
    if not isinstance(message, dict):
        raise ProviderError(f"unexpected response shape: {json.dumps(data)[:300]}")
    text = _content_to_text(message.get("content"))
    if not text.strip():
        for field in ("reasoning_content", "reasoning"):
            if isinstance(message.get(field), str) and message[field].strip():
                text = message[field]
                break
    return text


def generate(
    spec: config.ProviderSpec,
    base_url: str,
    model: str,
    api_key: str | None,
    system: str,
    user: str,
    *,
    temperature: float = config.DEFAULT_TEMPERATURE,
    max_tokens: int = config.DEFAULT_MAX_TOKENS,
    timeout: float = config.DEFAULT_TIMEOUT,
) -> str:
    """One system+user exchange, for single-shot calls."""
    return chat(
        spec,
        base_url,
        model,
        api_key,
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
    )
