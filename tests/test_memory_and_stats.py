import pytest
from arc_agi_memory_research.formats import EncoderError, EncoderSandbox
from arc_agi_memory_research.memory import SlidingWindowMemory
from arc_agi_memory_research.stats import bootstrap_mean, paired_difference


def message(role: str, size: int) -> dict:
    return {"role": role, "content": "x" * size}


def test_sliding_window_drops_oldest(counter) -> None:
    memory = SlidingWindowMemory(counter, budget_tokens=100)
    for _ in range(5):
        memory.record(message("user", 80), message("assistant", 4))
    window = memory.build(message("system", 40), message("user", 40))
    assert window.past_turns == 2
    assert window.prompt_tokens <= 100
    assert window.messages[0]["role"] == "system"


def test_refill_fraction_keeps_prefix_stable(counter) -> None:
    memory = SlidingWindowMemory(counter, budget_tokens=200, refill_fraction=0.5)
    sizes = []
    for _ in range(12):
        memory.record(message("user", 80), message("assistant", 4))
        sizes.append(memory.build(message("system", 40), message("user", 40)).past_turns)
    assert sizes == [1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4]


def test_sandbox_reports_failures() -> None:
    with pytest.raises(EncoderError):
        EncoderSandbox(timeout_s=2).run("def encode(grid):\n    raise ValueError('bad')", [[0]])


def test_bootstrap_and_paired_difference() -> None:
    estimate = bootstrap_mean([1.0, 2.0, 3.0])
    assert estimate.low <= estimate.mean == 2.0 <= estimate.high
    assert paired_difference([2.0, 3.0], [1.0, 1.0]).mean == 1.5
