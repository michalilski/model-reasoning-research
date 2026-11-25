"""Builds core components for one experimental condition."""

from arc_agi_memory_research.agent import MemoryAgent
from arc_agi_memory_research.formats import (
    AgentEncodedFormat,
    BoardFormat,
    DiffFormat,
    EncoderSandbox,
    FullGridFormat,
    ImageFormat,
    ObjectListFormat,
)
from arc_agi_memory_research.llm import LLMClient, OpenAICompatibleClient, RandomPolicyClient
from arc_agi_memory_research.memory import SlidingWindowMemory
from arc_agi_memory_research.tokens import ApproxTokenCounter, HFTokenCounter, TokenCounter
from settings import ExperimentSettings, LLMSettings, TokenizerSettings


def build_counter(settings: TokenizerSettings) -> TokenCounter:
    if settings.name is None:
        return ApproxTokenCounter(settings.image_tokens)
    return HFTokenCounter(settings.name, settings.image_tokens)


def build_llm(settings: LLMSettings, seed: int) -> LLMClient:
    if settings.backend == "random":
        return RandomPolicyClient(seed)
    return OpenAICompatibleClient(
        base_url=settings.base_url,
        model=settings.model,
        api_key_env=settings.api_key_env,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens,
        seed=seed,
        extra_body=settings.extra_body,
    )


def build_format(
    name: str, settings: ExperimentSettings, llm: LLMClient, counter: TokenCounter
) -> BoardFormat:
    options = settings.format_options.get(name, {})
    if name == "full_grid":
        return FullGridFormat()
    if name == "diff":
        return DiffFormat(**options)
    if name == "objects":
        return ObjectListFormat(**options)
    if name == "image":
        return ImageFormat(**options)
    if name == "agent_encoded":
        return AgentEncodedFormat(llm, counter, EncoderSandbox(**options))
    raise ValueError(f"Unknown format '{name}'")


def build_agent(
    format_name: str, seed: int, settings: ExperimentSettings, counter: TokenCounter
) -> MemoryAgent:
    llm = build_llm(settings.llm, seed)
    return MemoryAgent(
        llm=llm,
        board_format=build_format(format_name, settings, llm, counter),
        memory=SlidingWindowMemory(
            counter, settings.context_budget_tokens, settings.memory_refill_fraction
        ),
        counter=counter,
        seed=seed,
    )
