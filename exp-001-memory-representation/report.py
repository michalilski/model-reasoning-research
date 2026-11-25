"""Markdown report with tables and figures for RQ1."""

import base64
import html
import re
from datetime import UTC, datetime
from pathlib import Path
from string import Template

import markdown
import matplotlib
import matplotlib.pyplot as plt
from arc_agi_memory_research.runner import EpisodeResult
from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter
from metrics import (
    FormatSummary,
    PairedComparison,
    compare_to_baseline,
    group_by_condition,
    per_game_scores,
    summarize_format,
)
from settings import FORMATS, ExperimentSettings

matplotlib.use("Agg")

SERIES_COLORS = dict(zip(FORMATS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))
TEXT_COLOR = "#3d3d3a"
GRID_COLOR = "#e5e4df"
HTML_TEMPLATE = Template((Path(__file__).parent / "report_template.html").read_text())


class FigureWriter:
    """Static PNG figures: cost-vs-score scatter and paired score deltas."""

    def __init__(self, figures_dir: Path) -> None:
        self._dir = figures_dir
        self._dir.mkdir(parents=True, exist_ok=True)

    def score_vs_tokens(self, summaries: list[FormatSummary]) -> Path:
        fig, ax = self._axes("Score vs. board tokens per frame")
        for s in summaries:
            color = SERIES_COLORS.get(s.condition, TEXT_COLOR)
            ax.errorbar(
                s.board_tokens.mean,
                s.score.mean,
                yerr=[[s.score.mean - s.score.low], [s.score.high - s.score.mean]],
                fmt="o",
                markersize=8,
                color=color,
                ecolor=color,
                elinewidth=2,
                capsize=0,
                markeredgecolor="white",
                markeredgewidth=2,
                label=s.condition,
            )
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Tokens per board (mean, log scale)")
        ax.set_ylabel("Score (mean, 95% CI)")
        ax.legend(frameon=False, fontsize=9)
        return self._save(fig, "score_vs_board_tokens.png")

    def paired_deltas(self, comparisons: list[PairedComparison]) -> Path:
        fig, ax = self._axes(f"Score change vs. {comparisons[0].baseline} (paired, 95% CI)")
        names = [c.condition for c in comparisons]
        deltas = [c.score_delta.mean for c in comparisons]
        errors = [
            [c.score_delta.mean - c.score_delta.low for c in comparisons],
            [c.score_delta.high - c.score_delta.mean for c in comparisons],
        ]
        ax.bar(
            names,
            deltas,
            width=0.5,
            color=SERIES_COLORS[FORMATS[0]],
            yerr=errors,
            error_kw={"ecolor": TEXT_COLOR, "elinewidth": 2},
        )
        ax.axhline(0, color=TEXT_COLOR, linewidth=1)
        ax.set_ylabel("Score difference")
        return self._save(fig, "paired_score_delta.png")

    @staticmethod
    def _axes(title: str) -> tuple[plt.Figure, plt.Axes]:
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
        ax.set_title(title, loc="left", color=TEXT_COLOR, fontsize=11)
        ax.grid(color=GRID_COLOR, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=TEXT_COLOR, labelsize=9)
        return fig, ax

    def _save(self, fig: plt.Figure, name: str) -> Path:
        path = self._dir / name
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return path


class HtmlReport:
    """Self-contained HTML version of the Markdown report with figures inlined."""

    IMAGE_SRC = re.compile(r'src="(figures/[^"]+\.png)"')

    def __init__(self, run_dir: Path) -> None:
        self._run_dir = run_dir

    def write(self, title: str, markdown_text: str) -> Path:
        body = markdown.markdown(markdown_text, extensions=["tables"])
        body = self.IMAGE_SRC.sub(self._inline_image, body)
        path = self._run_dir / "report.html"
        path.write_text(HTML_TEMPLATE.substitute(title=html.escape(title), body=body))
        return path

    def _inline_image(self, match: re.Match[str]) -> str:
        data = base64.b64encode((self._run_dir / match.group(1)).read_bytes()).decode()
        return f'src="data:image/png;base64,{data}"'


def summary_table(summaries: list[FormatSummary]) -> str:
    rows = [
        "| Format | Episodes | Score | Levels | Actions | Board tok/frame | Prompt tok/action "
        "| Past boards in context | Score per 1M tok | Unparsed | Encoder overhead "
        "| Model s/action |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        rows.append(
            f"| {s.condition} | {s.episodes} | {s.score} | {s.levels_completed.mean:.2f} "
            f"| {s.actions.mean:.0f} | {s.board_tokens.mean:.0f} "
            f"| {s.prompt_tokens_per_action.mean:.0f} | {s.past_turns.mean:.1f} "
            f"| {s.score_per_mtok:.2f} | {s.unparsed_rate:.1%} | {s.overhead_share:.1%} "
            f"| {s.seconds_per_action:.1f} |"
        )
    return "\n".join(rows)


def comparison_table(comparisons: list[PairedComparison]) -> str:
    rows = ["| Format | Pairs | Δ score [95% CI] | Token ratio |", "|---|---|---|---|"]
    rows += [
        f"| {c.condition} | {c.score_delta.n} | {c.score_delta} | {c.total_tokens_ratio:.2f} |"
        for c in comparisons
    ]
    return "\n".join(rows)


def game_table(scores: dict[str, dict[str, float]], formats: list[str]) -> str:
    rows = ["| Game | " + " | ".join(formats) + " |", "|---" * (len(formats) + 1) + "|"]
    for game, by_format in scores.items():
        cells = [f"{by_format[f]:.2f}" if f in by_format else "–" for f in formats]
        rows.append(f"| {game} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def write_report(results: list[EpisodeResult], settings: ExperimentSettings) -> Path:
    groups = group_by_condition(results)
    formats = [f for f in settings.formats if f in groups]
    summaries = [summarize_format(f, groups[f]) for f in formats]
    baseline = groups.get(settings.baseline_format, [])
    comparisons = [
        c
        for f in formats
        if f != settings.baseline_format
        if (c := compare_to_baseline(f, groups[f], settings.baseline_format, baseline))
    ]
    figures = FigureWriter(settings.run_dir / "figures")
    model = settings.llm.model or settings.llm.backend
    lines = [
        f"# {settings.name}: board formats at equal context budget",
        "",
        f"Generated {datetime.now(UTC):%Y-%m-%d %H:%M} UTC · model `{model}` "
        f"· budget {settings.context_budget_tokens} tokens · max {settings.max_actions} actions "
        f"· seeds {settings.seeds} · {len(results)} episodes",
        "",
        "## Formats",
        "",
        summary_table(summaries) if summaries else "No episodes finished.",
        "",
        "Score is the official ARC-AGI-3 score (per-level `(human actions / agent actions)^2`, "
        "level-weighted, 0-100). CI are 95% bootstrap intervals over episodes. Tokens are counted "
        f"with `{settings.tokenizer.name or 'char/4 approximation'}`.",
    ]
    if summaries:
        scatter = figures.score_vs_tokens(summaries).relative_to(settings.run_dir)
        lines += ["", f"![score vs tokens]({scatter})"]
    if comparisons:
        lines += [
            "",
            f"## Paired comparison against `{settings.baseline_format}`",
            "",
            comparison_table(comparisons),
            "",
            "Δ score is the mean per-(game, seed) difference; token ratio is total tokens "
            "relative to the baseline on the same pairs.",
            "",
            f"![paired deltas]({figures.paired_deltas(comparisons).relative_to(settings.run_dir)})",
        ]
    lines += ["", "## Score per game", "", game_table(per_game_scores(results), formats), ""]
    markdown_text = "\n".join(lines)
    (settings.run_dir / "report.md").write_text(markdown_text)
    return HtmlReport(settings.run_dir).write(settings.name, markdown_text)
