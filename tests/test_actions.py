from arc_agi_memory_research.actions import ActionParser, AgentAction
from arc_agi_memory_research.prompts import describe_action
from arcengine import GameAction

AVAILABLE = (GameAction.ACTION1, GameAction.ACTION6)


def test_parses_simple_action() -> None:
    assert ActionParser().parse("THOUGHT: x\nACTION: action1", AVAILABLE) == AgentAction(
        GameAction.ACTION1
    )


def test_parses_click_and_ignores_think_block() -> None:
    text = "<think>ACTION: ACTION1</think>THOUGHT: click\nACTION: ACTION6 12 40"
    assert ActionParser().parse(text, AVAILABLE) == AgentAction(GameAction.ACTION6, 12, 40)


def test_rejects_unavailable_and_out_of_range() -> None:
    parser = ActionParser()
    assert parser.parse("ACTION: ACTION2", AVAILABLE) is None
    assert parser.parse("ACTION: ACTION6 64 1", AVAILABLE) is None
    assert parser.parse("no action here", AVAILABLE) is None


def test_reset_is_always_allowed() -> None:
    assert ActionParser().parse("ACTION: RESET", AVAILABLE) == AgentAction(GameAction.RESET)


def test_describe_action_flags_random_fallback() -> None:
    action = AgentAction(GameAction.ACTION6, 1, 2)
    assert describe_action(action, parsed=True) == "ACTION6 1 2"
    assert "played at random" in describe_action(action, parsed=False)
