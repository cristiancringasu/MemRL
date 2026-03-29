"""
LLM interface and deterministic mock implementation.

The MockLLM answers exam questions by parsing retrieved memory entries.
It succeeds only when the necessary facts are present—making memory
policy the bottleneck, which is exactly what we want for RL training.
"""

from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from typing import Optional

from memory_agent.memory import MemoryEntry


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class BaseLLM(ABC):
    """Pluggable LLM interface."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Return an answer string given a prompt."""
        ...


# ---------------------------------------------------------------------------
# Mock LLM (deterministic, memory-dependent)
# ---------------------------------------------------------------------------

_MEANS_RE = re.compile(r"(\w+)\s+means\s+(\d+)")
_BASE_RE = re.compile(r"(\w+)\s+has base value\s+(\d+).*means\s+(\d+)")
_RULE_RE = re.compile(r"tokens ending in\s+'(\w+)'.*?([+-]?\d+)")

# Question patterns
_RECALL_RE = re.compile(r"what does (\w+) mean", re.I)
_ADD_RE = re.compile(r"what is (\w+)\s*\+\s*(\w+)", re.I)
_CMP_RE = re.compile(r"is (\w+) greater than (\w+)", re.I)
_RULE_APP_RE = re.compile(r"(\w+) has base value (\d+).*ends in '(\w+)'.*what does (\w+) mean", re.I)


def _extract_mappings(memories: list[MemoryEntry]) -> dict[str, int]:
    """Extract symbol → value mappings from memory texts."""
    mapping: dict[str, int] = {}
    for m in memories:
        # "zup means 17"
        for match in _MEANS_RE.finditer(m.text):
            mapping[match.group(1)] = int(match.group(2))
        # "tokak has base value 10, ends in 'ak', so tokak means 13"
        for match in _BASE_RE.finditer(m.text):
            mapping[match.group(1)] = int(match.group(3))
    return mapping


def _extract_rules(memories: list[MemoryEntry]) -> dict[str, int]:
    """Extract suffix → delta rules from memory texts."""
    rules: dict[str, int] = {}
    for m in memories:
        for match in _RULE_RE.finditer(m.text):
            rules[match.group(1)] = int(match.group(2))
    return rules


class MockLLM(BaseLLM):
    """
    Deterministic LLM that answers using only retrieved memory entries.

    - Parses symbol-value pairs from memory texts.
    - Answers recall, addition, comparison, and rule-application questions.
    - Returns ``"UNKNOWN"`` when needed info is missing.
    """

    def generate(self, prompt: str) -> str:  # noqa: D401
        """Parse the prompt (which embeds retrieved memories) and answer."""
        # The prompt format is defined in agent.py; we parse it here.
        # Expected: context lines (memories) then a question line.

        lines = prompt.strip().split("\n")
        question_line = ""
        memory_texts: list[str] = []
        reading_mem = False
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("Memory:"):
                reading_mem = True
                continue
            if stripped.startswith("Question:"):
                question_line = stripped[len("Question:"):].strip()
                reading_mem = False
                continue
            if reading_mem and stripped.startswith("- "):
                memory_texts.append(stripped[2:])

        # Build pseudo MemoryEntry objects for extraction
        pseudo = [MemoryEntry(text=t) for t in memory_texts]
        mapping = _extract_mappings(pseudo)
        rules = _extract_rules(pseudo)

        # --- Try to answer ---

        # Rule application: "tokak has base value 10 and ends in 'ak'. What does tokak mean?"
        m = _RULE_APP_RE.search(question_line)
        if m:
            base_val = int(m.group(2))
            suffix = m.group(3)
            if suffix in rules:
                return str(base_val + rules[suffix])
            return "UNKNOWN"

        # Recall
        m = _RECALL_RE.search(question_line)
        if m:
            sym = m.group(1)
            if sym in mapping:
                return str(mapping[sym])
            return "UNKNOWN"

        # Addition
        m = _ADD_RE.search(question_line)
        if m:
            a, b = m.group(1), m.group(2)
            if a in mapping and b in mapping:
                return str(mapping[a] + mapping[b])
            return "UNKNOWN"

        # Comparison
        m = _CMP_RE.search(question_line)
        if m:
            a, b = m.group(1), m.group(2)
            if a in mapping and b in mapping:
                return "yes" if mapping[a] > mapping[b] else "no"
            return "UNKNOWN"

        return "UNKNOWN"


# ---------------------------------------------------------------------------
# Optional real LLM (OpenAI-compatible) — not required
# ---------------------------------------------------------------------------

class OpenAILLM(BaseLLM):
    """Thin wrapper around OpenAI ChatCompletion. Requires OPENAI_API_KEY."""

    def __init__(self, model: str = "gpt-3.5-turbo"):
        self.model = model
        try:
            import openai  # noqa: F401
        except ImportError:
            raise ImportError("pip install openai  to use OpenAILLM")

    def generate(self, prompt: str) -> str:
        import openai
        client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=64,
        )
        return resp.choices[0].message.content.strip()


def get_llm(name: str = "mock") -> BaseLLM:
    """Factory: return an LLM backend by name."""
    if name == "mock":
        return MockLLM()
    if name.startswith("openai"):
        model = name.split(":", 1)[1] if ":" in name else "gpt-3.5-turbo"
        return OpenAILLM(model)
    raise ValueError(f"Unknown LLM backend: {name}")
