from __future__ import annotations

"""Schema-constrained JSON generation for the local llama.cpp models.

``response_format`` with a JSON schema makes llama.cpp compile the schema into a
GBNF grammar, so the model can only emit a document that validates: no prose,
no reasoning blocks, no truncated arrays, and ids restricted to the values we
enumerate.  Call sites describe the shape they need and receive parsed JSON.
"""

import json
import time
from typing import Any

# Totals per purpose, for the performance log.
REQUESTS: dict[str, dict[str, float]] = {}


# One line of dialogue. A model writing Chinese sometimes ends the string with a curly quote
# instead of the JSON one, so the string never closes and its notes, braces and emoji become
# part of the "translation". Without those characters the plain quote is the only way to end.
DIALOGUE = {"type": "string", "pattern": '^[^"\\\\“”{}\\x01-\\x1F]+$'}


class StructuredOutputError(RuntimeError):
    pass


def ask_json(llm, prompt: str, schema: dict, *, max_tokens: int = 900, temperature: float = 0.0,
             top_p: float = 0.9, retries: int = 1, purpose: str = "other") -> Any:
    """Return the parsed JSON object the model produced under ``schema``.

    Grammar guarantees syntactic validity; the only failure mode left is hitting
    ``max_tokens`` mid-document, which is retried once with a larger budget.
    """
    budget = max_tokens
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        began = time.perf_counter()
        response = llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object", "schema": schema},
            temperature=temperature, top_p=top_p, max_tokens=budget,
        )
        count_request(purpose, response, time.perf_counter() - began, attempt)
        choice = response["choices"][0]
        content = str(choice["message"]["content"] or "")
        try:
            return json.loads(content)
        except json.JSONDecodeError as exc:
            last_error = exc
            if choice.get("finish_reason") != "length":
                break
            budget *= 2
    raise StructuredOutputError(f"model output did not complete under the schema: {last_error}")


def count_request(purpose: str, response: dict, seconds: float, attempt: int = 0) -> None:
    usage = response.get("usage") or {}
    row = REQUESTS.setdefault(purpose, {"calls": 0, "retries": 0, "seconds": 0.0, "tokens_in": 0, "tokens_out": 0})
    row["calls"] += 1; row["retries"] += attempt > 0; row["seconds"] = round(row["seconds"] + seconds, 3)
    row["tokens_in"] += usage.get("prompt_tokens") or 0; row["tokens_out"] += usage.get("completion_tokens") or 0


def number(value: Any, default: float = 0.0, low: float = 0.0, high: float = 1.0) -> float:
    try:
        return max(low, min(high, float(value)))
    except (TypeError, ValueError):
        return default


def array_of(item_schema: dict, key: str, *, min_items: int | None = None, max_items: int | None = None) -> dict:
    items: dict = {"type": "array", "items": item_schema}
    if min_items is not None:
        items["minItems"] = min_items
    if max_items is not None:
        items["maxItems"] = max_items
    return {"type": "object", "properties": {key: items}, "required": [key]}
