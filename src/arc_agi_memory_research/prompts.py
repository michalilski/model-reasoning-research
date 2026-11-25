"""Prompt texts and message builders."""

from typing import Any

from arcengine import GameAction

from arc_agi_memory_research.actions import AgentAction
from arc_agi_memory_research.observation import Observation
from arc_agi_memory_research.tokens import Message

AVAILABLE_ACTIONS_PREFIX = "Available actions:"
ENCODER_MARKER = "Write a Python function `encode(grid)`"

SYSTEM_PROMPT = """You are playing an unknown turn-based game on a 64x64 grid.
Each cell holds a color 0-15. No rules or goal are given: discover them by experimenting.
You win a level by reaching its goal; the score rewards using as few actions as possible.

Actions:
- ACTION1..ACTION5, ACTION7 are simple inputs. By convention ACTION1=up, ACTION2=down,
  ACTION3=left, ACTION4=right, ACTION5=interact, ACTION7=undo, but verify this per game.
- ACTION6 x y clicks the cell at column x, row y (both 0-63, row 0 at the top).
- RESET restarts the current level.
Only the actions listed as available in each step can be played.

The board format is: {format_description}

Reply with exactly two lines:
THOUGHT: <one or two sentences on what you learned and what you try next>
ACTION: <action, e.g. ACTION3 or ACTION6 12 40>"""

ENCODER_PROMPT = (
    ENCODER_MARKER
    + """ for an unknown 64x64 grid game.
`grid` is a list of 64 rows, each a list of 64 ints (colors 0-15); row 0 is the top.
Return a short string that captures the game state compactly: the important objects,
their colors, positions (x=column, y=row) and anything that seems to matter.
The string will replace the raw board in your memory, so keep it under 1500 characters.
Use only the Python standard library. Answer with a single ```python code block.

Current board (one hex digit per cell):
{board}"""
)


def system_message(format_description: str) -> Message:
    content = SYSTEM_PROMPT.format(format_description=format_description)
    return {"role": "system", "content": content}


def describe_action(action: AgentAction, parsed: bool) -> str:
    if parsed:
        return str(action)
    return f"{action} (played at random: your reply had no valid action from the available list)"


def action_names(actions: tuple[GameAction, ...]) -> str:
    return " ".join(a.name for a in actions) + " RESET"


def observation_message(
    step: int, obs: Observation, board_parts: list[dict[str, Any]], last_action: str | None
) -> Message:
    header = (
        f"Step {step}. Last action: {last_action or 'none'}. State: {obs.state.value}. "
        f"Levels completed: {obs.levels_completed}/{obs.win_levels}.\n"
        f"{AVAILABLE_ACTIONS_PREFIX} {action_names(obs.available_actions)}\n"
    )
    return {"role": "user", "content": [{"type": "text", "text": header}, *board_parts]}


def assistant_message(text: str) -> Message:
    return {"role": "assistant", "content": text}


def encoder_messages(board_hex: str) -> list[Message]:
    return [{"role": "user", "content": ENCODER_PROMPT.format(board=board_hex)}]
