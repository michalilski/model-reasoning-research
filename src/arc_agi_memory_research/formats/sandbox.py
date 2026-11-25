"""Runs model-written encoder code in a separate, time-limited Python process."""

import json
import re
import subprocess
import sys

CODE_BLOCK = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)

RUNNER = """
import json, sys
payload = json.load(sys.stdin)
namespace = {}
exec(payload["code"], namespace)
sys.stdout.write(str(namespace["encode"](payload["grid"])))
"""


class EncoderError(RuntimeError):
    """The encoder code failed, timed out, or produced no output."""


def extract_code(text: str) -> str | None:
    blocks = CODE_BLOCK.findall(text)
    return blocks[-1] if blocks else None


class EncoderSandbox:
    """Executes `encode(grid)` from untrusted code in an isolated interpreter."""

    def __init__(self, timeout_s: float = 5.0, max_chars: int = 2000) -> None:
        self._timeout_s = timeout_s
        self._max_chars = max_chars

    def run(self, code: str, grid: list[list[int]]) -> str:
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-c", RUNNER],
                input=json.dumps({"code": code, "grid": grid}),
                capture_output=True,
                text=True,
                timeout=self._timeout_s,
            )
        except subprocess.TimeoutExpired as error:
            raise EncoderError("encoder timed out") from error
        if result.returncode != 0:
            raise EncoderError(result.stderr.strip().splitlines()[-1] if result.stderr else "")
        if not result.stdout.strip():
            raise EncoderError("encoder returned an empty string")
        return result.stdout[: self._max_chars]
