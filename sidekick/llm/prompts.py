"""Versioned prompts in YAML. Every eval run records the prompt hash next to the model name."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from string import Template

import yaml


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    system: str

    @property
    def sha(self) -> str:
        return hashlib.sha256(self.system.encode("utf-8")).hexdigest()[:10]

    def render(self, **values: str) -> str:
        """$placeholders (string.Template), so JSON braces in prompts need no escaping."""
        return Template(self.system).substitute(**values)


class PromptRegistry:
    def __init__(self, prompts_dir: str | Path) -> None:
        self._prompts: dict[str, Prompt] = {}
        for path in sorted(Path(prompts_dir).glob("*.yaml")):
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            self._prompts[data["name"]] = Prompt(data["name"], str(data["version"]), data["system"])

    def get(self, name: str) -> Prompt:
        return self._prompts[name]

    def versions(self) -> dict[str, str]:
        return {name: f"{p.version}@{p.sha}" for name, p in self._prompts.items()}


@lru_cache
def get_registry(prompts_dir: str = "prompts") -> PromptRegistry:
    return PromptRegistry(prompts_dir)
