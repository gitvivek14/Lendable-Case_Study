from __future__ import annotations

import json
import os
import time
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from .gemini import GeminiPlanner

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - surfaced through available/status_label
    OpenAI = None


TModel = TypeVar("TModel", bound=BaseModel)


class OpenAIPlanner(GeminiPlanner):
    """OpenAI Responses API adapter for the existing typed planner stages."""

    provider_name = "OpenAI"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
    ):
        self.api_key = (
            api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        ).strip()
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-5.4-mini")
        self.reasoning_effort = reasoning_effort or os.getenv(
            "OPENAI_REASONING_EFFORT", "low"
        )
        self._client: Any | None = None

    @property
    def available(self) -> bool:
        return bool(self.api_key and OpenAI is not None)

    @property
    def status_label(self) -> str:
        if self.available:
            return f"OpenAI agent connected · {self.model}"
        if self.api_key and OpenAI is None:
            return "OpenAI key found · SDK unavailable"
        return "OpenAI not configured"

    def _get_client(self):
        if not self.available:
            raise RuntimeError("OpenAI is not configured. Set OPENAI_API_KEY.")
        if self._client is None:
            self._client = OpenAI(api_key=self.api_key)
        return self._client

    def _structured(self, prompt: str, schema: type[TModel]) -> TModel:
        """Use Responses API structured parsing with the same bounded retries."""

        current_prompt = prompt
        for schema_attempt in range(2):
            response = None
            for api_attempt in range(2):
                try:
                    response = self._get_client().responses.parse(
                        model=self.model,
                        input=[{"role": "developer", "content": current_prompt}],
                        text_format=schema,
                        reasoning={"effort": self.reasoning_effort},
                        max_output_tokens=8_192,
                    )
                    break
                except Exception as exc:
                    status = getattr(exc, "status_code", None)
                    transient = isinstance(status, int) and (
                        status == 429 or status >= 500
                    )
                    if api_attempt == 1 or not transient:
                        raise
                    time.sleep(1.5)

            if response is None:  # pragma: no cover - defensive guard
                raise RuntimeError("OpenAI returned no response.")
            parsed = getattr(response, "output_parsed", None)
            raw_text = str(getattr(response, "output_text", "") or "")
            try:
                if parsed is not None:
                    return schema.model_validate(parsed)
                if not raw_text:
                    raise ValueError(
                        "OpenAI returned neither parsed structured output nor output text."
                    )
                return schema.model_validate_json(raw_text)
            except (ValidationError, ValueError) as exc:
                if schema_attempt == 1:
                    raise
                previous = raw_text or json.dumps(parsed, default=str)
                current_prompt = f"""
Your previous response failed the required structured-output contract.
Correct only the schema/field errors and return the complete corrected object.
Do not omit SQL or analysis content that was valid.

Validation errors:
{exc}

Original task:
{prompt}

Previous response:
{previous}
"""
        raise RuntimeError("Structured-output validation exhausted unexpectedly.")
