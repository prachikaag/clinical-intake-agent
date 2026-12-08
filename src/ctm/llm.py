"""Thin wrapper around the Claude API that returns parsed JSON and tracks token usage."""
import json
import re
import threading

USAGE = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
_client = None
_lock = threading.Lock()

# Models that accept the server-side refusal fallback (routes a declined request to a fallback model).
_FALLBACK_MODELS = ("claude-sonnet-5-5", "claude-opus-5", "claude-fable-5")


class LLMError(RuntimeError):
    pass


def _get_client():
    global _client
    if _client is None:
        import anthropic

        _client = anthropic.Anthropic()
    return _client


def reset_usage() -> None:
    USAGE.update(calls=0, input_tokens=0, output_tokens=0)


def call_json(model: str, prompt: str, max_tokens: int = 8000, system: str | None = None,
              effort: str | None = None) -> dict:
    """One Claude call that must return a JSON object. Thinking stays adaptive (the model default);
    `effort` trades depth for speed (e.g. "low" for the many small criterion checks)."""
    kwargs: dict = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        kwargs["system"] = system
    if effort:
        kwargs["output_config"] = {"effort": effort}

    client = _get_client()
    if model.startswith(_FALLBACK_MODELS):
        resp = client.beta.messages.create(
            betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
    else:
        resp = client.messages.create(**kwargs)

    with _lock:  # criterion checks run in a thread pool
        USAGE["calls"] += 1
        USAGE["input_tokens"] += resp.usage.input_tokens
        USAGE["output_tokens"] += resp.usage.output_tokens

    if resp.stop_reason == "refusal":
        raise LLMError("The model declined this request.")
    text = "".join(b.text for b in resp.content if b.type == "text")
    if resp.stop_reason == "max_tokens":
        raise LLMError("Model output was cut off (max_tokens).")
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise LLMError(f"No JSON in model output: {text[:200]}")
    return json.loads(match.group(0))
