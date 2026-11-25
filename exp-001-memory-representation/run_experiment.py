"""RQ1: compare board formats for one small model at an equal context budget."""

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from arc_agi import Arcade
from arc_agi_memory_research.environment import create_arcade
from arc_agi_memory_research.runner import EpisodeResult, EpisodeRunner, EpisodeSpec
from arc_agi_memory_research.tokens import TokenCounter
from factory import build_agent, build_counter
from report import write_report
from settings import ExperimentSettings

logger = logging.getLogger("exp-001")


class Experiment:
    """Runs every (format, game, seed) episode, skipping ones already on disk."""

    def __init__(self, settings: ExperimentSettings) -> None:
        self._settings = settings
        self._episodes_dir = settings.run_dir / "episodes"
        self._arcade: Arcade = create_arcade(settings.arcade_mode, str(settings.environments_dir))
        self._counter: TokenCounter = build_counter(settings.tokenizer)
        self._runner = EpisodeRunner(self._arcade, settings.run_dir / "logs")

    def specs(self) -> list[EpisodeSpec]:
        return [
            EpisodeSpec(fmt, game, seed, self._settings.max_actions)
            for game in self._games()
            for seed in self._settings.seeds
            for fmt in self._settings.formats
        ]

    def run(self) -> None:
        self._episodes_dir.mkdir(parents=True, exist_ok=True)
        settings_path = self._settings.run_dir / "settings.json"
        settings_path.write_text(self._settings.model_dump_json(indent=2))
        pending = [s for s in self.specs() if not self._result_path(s).exists()]
        logger.info("%d episodes pending", len(pending))
        with ThreadPoolExecutor(max_workers=self._settings.workers) as pool:
            futures = {pool.submit(self._run_one, spec): spec for spec in pending}
            for future in as_completed(futures):
                self._report_progress(futures[future], future.exception())

    def _run_one(self, spec: EpisodeSpec) -> None:
        agent = build_agent(spec.condition, spec.seed, self._settings, self._counter)
        result = self._runner.run(spec, agent)
        result.save(self._result_path(spec))
        logger.info(
            "%s: score %.2f, levels %d/%d, actions %d, tokens %d",
            spec.key,
            result.score,
            result.levels_completed,
            result.win_levels,
            result.actions,
            result.total_tokens,
        )

    def _report_progress(self, spec: EpisodeSpec, error: BaseException | None) -> None:
        if error is not None:
            logger.error("%s failed: %r", spec.key, error)
            failures = self._settings.run_dir / "failures.jsonl"
            with failures.open("a") as file:
                file.write(json.dumps({"episode": spec.key, "error": repr(error)}) + "\n")

    def _games(self) -> list[str]:
        if self._settings.games != ["all"]:
            return self._settings.games
        return sorted({env.game_id.split("-")[0] for env in self._arcade.get_environments()})

    def _result_path(self, spec: EpisodeSpec) -> Path:
        return self._episodes_dir / f"{spec.key}.json"


def load_results(run_dir: Path) -> list[EpisodeResult]:
    return [EpisodeResult.load(p) for p in sorted((run_dir / "episodes").glob("*.json"))]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--report-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    settings = ExperimentSettings.load(args.config)
    if not args.report_only:
        Experiment(settings).run()
    report_path = write_report(load_results(settings.run_dir), settings)
    logger.info("Report written to %s", report_path)


if __name__ == "__main__":
    main()
