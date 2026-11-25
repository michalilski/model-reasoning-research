"""Experiment configuration loaded from YAML."""

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

EXPERIMENT_DIR = Path(__file__).resolve().parent
FORMATS = ("full_grid", "diff", "objects", "image", "agent_encoded")


class LLMSettings(BaseModel):
    backend: Literal["openai", "random"] = "openai"
    base_url: str = "http://localhost:8000/v1"
    model: str = ""
    api_key_env: str = "LLM_API_KEY"
    temperature: float = 0.7
    max_tokens: int = 1024
    extra_body: dict[str, Any] = Field(default_factory=dict)


class TokenizerSettings(BaseModel):
    name: str | None = "Qwen/Qwen3-8B"
    image_tokens: int = 256


class ExperimentSettings(BaseModel):
    name: str
    output_dir: Path = Path("results")
    arcade_mode: Literal["normal", "offline"] = "normal"
    environments_dir: Path = Path("environment_files")
    games: list[str] = Field(default_factory=lambda: ["all"])
    formats: list[Literal[FORMATS]] = Field(default_factory=lambda: list(FORMATS))
    baseline_format: str = "full_grid"
    seeds: list[int] = Field(default_factory=lambda: [0])
    max_actions: int = 300
    context_budget_tokens: int = 32768
    memory_refill_fraction: float = 0.6
    workers: int = 1
    format_options: dict[str, dict[str, Any]] = Field(default_factory=dict)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    tokenizer: TokenizerSettings = Field(default_factory=TokenizerSettings)

    @property
    def run_dir(self) -> Path:
        return EXPERIMENT_DIR / self.output_dir / self.name

    @classmethod
    def load(cls, path: Path) -> "ExperimentSettings":
        return cls.model_validate(yaml.safe_load(path.read_text()))
