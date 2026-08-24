"""Loads versioned, locked prompt templates from config/prompts/{version}.yaml.

Prompt files are immutable once referenced by a run (see v1.yaml header) — this
module only reads them, it never writes or mutates prompt content.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class PromptTemplate:
    version: str
    system_prompt: str
    user_prompt_template: str
    retry_instruction: str


def load_prompt_version(version: str, prompts_dir: Path = Path("config/prompts")) -> PromptTemplate:
    """Load and parse the prompt template for `version` from prompts_dir.

    Raises FileNotFoundError if {prompts_dir}/{version}.yaml does not exist.
    """
    prompt_path = Path(prompts_dir) / f"{version}.yaml"
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
    raw = yaml.safe_load(prompt_path.read_text(encoding="utf-8"))
    return PromptTemplate(
        version=raw["version"],
        system_prompt=raw["system_prompt"],
        user_prompt_template=raw["user_prompt_template"],
        retry_instruction=raw["retry_instruction"],
    )
