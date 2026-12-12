"""Reliable structured output.

LLMs sometimes ignore the requested format (e.g. Groq's gpt-oss replying in prose
instead of calling the tool: "Tool choice is required, but model did not call a tool").
This helper tries several methods and retries before giving up:

  1. json_schema       (provider-enforced JSON; best on Groq gpt-oss, OpenAI, Gemini)
  2. function_calling  (tool call)
  3. json_mode         (plain JSON, validated by Pydantic)
"""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage

log = logging.getLogger(__name__)

METHODS = ("json_schema", "function_calling", "json_mode")
REMINDER = ("Respond ONLY with a JSON object that matches the required schema. "
            "No prose, no Markdown, no tables.")


class StructuredOutputError(RuntimeError):
    pass


def _runners(llm, schema):
    runners = []
    for method in METHODS:
        try:
            runners.append((method, llm.with_structured_output(schema, method=method)))
        except (TypeError, ValueError, NotImplementedError):
            continue  # this model/client doesn't support the method
    if not runners:  # clients without a `method` argument (e.g. test fakes)
        runners.append(("default", llm.with_structured_output(schema)))
    return runners


class Structured:
    def __init__(self, llm, schema, attempts_per_method: int = 2):
        self.schema = schema
        self.runners = _runners(llm, schema)
        self.attempts = attempts_per_method

    def invoke(self, messages):
        errors = []
        for method, runner in self.runners:
            msgs = list(messages)
            for attempt in range(self.attempts):
                try:
                    result = runner.invoke(msgs)
                    if result is None:
                        raise ValueError("model returned no structured output")
                    if isinstance(result, dict):
                        result = self.schema.model_validate(result)
                    return result
                except Exception as exc:  # provider 400s, validation errors, parse errors
                    errors.append(f"{method} #{attempt + 1}: {str(exc)[:200]}")
                    log.warning("Structured output failed (%s, attempt %d): %s", method, attempt + 1, exc)
                    if attempt == 0:
                        msgs = msgs + [HumanMessage(REMINDER)]
        raise StructuredOutputError(f"{self.schema.__name__}: all methods failed: " + " | ".join(errors))


def structured(llm, schema, attempts_per_method: int = 2) -> Structured:
    return Structured(llm, schema, attempts_per_method)
