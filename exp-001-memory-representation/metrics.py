"""Metrics for RQ1: score, token cost, and score per token for each board format."""

from collections import defaultdict
from dataclasses import dataclass

from arc_agi_memory_research.runner import EpisodeResult
from arc_agi_memory_research.stats import Estimate, bootstrap_mean, paired_difference

TOKENS_PER_UNIT = 1_000_000


@dataclass(frozen=True)
class FormatSummary:
    """Aggregate metrics of one board format over all its episodes."""

    condition: str
    episodes: int
    score: Estimate
    levels_completed: Estimate
    actions: Estimate
    board_tokens: Estimate
    prompt_tokens_per_action: Estimate
    total_tokens: Estimate
    past_turns: Estimate
    score_per_mtok: float
    unparsed_rate: float
    seconds_per_action: float
    overhead_share: float


@dataclass(frozen=True)
class PairedComparison:
    """Per-(game, seed) score difference of a format against the baseline format."""

    condition: str
    baseline: str
    score_delta: Estimate
    total_tokens_ratio: float


def group_by_condition(results: list[EpisodeResult]) -> dict[str, list[EpisodeResult]]:
    groups: dict[str, list[EpisodeResult]] = defaultdict(list)
    for result in results:
        groups[result.condition].append(result)
    return dict(groups)


def summarize_format(condition: str, results: list[EpisodeResult]) -> FormatSummary:
    actions = sum(r.actions for r in results) or 1
    total_tokens = sum(r.total_tokens for r in results)
    mean_score = sum(r.score for r in results) / len(results)
    return FormatSummary(
        condition=condition,
        episodes=len(results),
        score=bootstrap_mean([r.score for r in results]),
        levels_completed=bootstrap_mean([r.levels_completed for r in results]),
        actions=bootstrap_mean([r.actions for r in results]),
        board_tokens=bootstrap_mean([r.board_tokens_mean for r in results]),
        prompt_tokens_per_action=bootstrap_mean(
            [r.prompt_tokens / max(r.actions, 1) for r in results]
        ),
        total_tokens=bootstrap_mean([r.total_tokens for r in results]),
        past_turns=bootstrap_mean([r.past_turns_mean for r in results]),
        score_per_mtok=mean_score / (total_tokens / len(results)) * TOKENS_PER_UNIT
        if total_tokens
        else 0.0,
        unparsed_rate=sum(r.unparsed_actions for r in results) / actions,
        seconds_per_action=sum(r.llm_seconds for r in results) / actions,
        overhead_share=sum(r.overhead_tokens for r in results) / max(total_tokens, 1),
    )


def compare_to_baseline(
    condition: str,
    results: list[EpisodeResult],
    baseline: str,
    baseline_results: list[EpisodeResult],
) -> PairedComparison | None:
    control = {(r.game_id, r.seed): r for r in baseline_results}
    pairs = [(r, control[(r.game_id, r.seed)]) for r in results if (r.game_id, r.seed) in control]
    if not pairs:
        return None
    control_tokens = sum(c.total_tokens for _, c in pairs)
    return PairedComparison(
        condition=condition,
        baseline=baseline,
        score_delta=paired_difference([t.score for t, _ in pairs], [c.score for _, c in pairs]),
        total_tokens_ratio=sum(t.total_tokens for t, _ in pairs) / control_tokens
        if control_tokens
        else float("nan"),
    )


def per_game_scores(results: list[EpisodeResult]) -> dict[str, dict[str, float]]:
    """Mean score per game (rows) and format (columns)."""
    buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for result in results:
        buckets[result.game_id][result.condition].append(result.score)
    return {
        game: {cond: sum(v) / len(v) for cond, v in conds.items()}
        for game, conds in sorted(buckets.items())
    }
