from __future__ import annotations

import os
from typing import Any

from .gemini import GeminiPlanner
from .openai_planner import OpenAIPlanner


SUPPORTED_PROVIDERS = ("gemini", "openai")


def create_planner(provider: str | None = None) -> Any:
    selected = (provider or os.getenv("LLM_PROVIDER", "gemini")).strip().lower()
    if selected == "gemini":
        return GeminiPlanner()
    if selected == "openai":
        return OpenAIPlanner()
    raise ValueError(
        f"Unsupported LLM_PROVIDER '{selected}'. Choose one of: {', '.join(SUPPORTED_PROVIDERS)}."
    )
