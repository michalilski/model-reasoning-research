from arc_agi_memory_research.formats import (
    AgentEncodedFormat,
    DiffFormat,
    EncoderSandbox,
    FullGridFormat,
    ImageFormat,
    ObjectListFormat,
)
from arc_agi_memory_research.llm import RandomPolicyClient

from tests.conftest import make_observation


def test_full_grid_has_64_rows(blank_grid) -> None:
    text = FullGridFormat().render(make_observation(blank_grid), None)[0]["text"]
    assert len(text.splitlines()) == 65


def test_diff_lists_changed_cells(blank_grid) -> None:
    changed = blank_grid.copy()
    changed[3, 5] = 9
    text = DiffFormat().render(make_observation(changed), make_observation(blank_grid))[0]["text"]
    assert "0->9: (5,3)" in text


def test_objects_finds_component(blank_grid) -> None:
    blank_grid[10:12, 20:23] = 4
    text = ObjectListFormat().render(make_observation(blank_grid), None)[0]["text"]
    assert "color 4: x 20-22 y 10-11, 6 cells" in text


def test_image_is_data_url(blank_grid) -> None:
    parts = ImageFormat(scale=2).render(make_observation(blank_grid), None)
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_agent_encoded_runs_written_encoder(blank_grid, counter) -> None:
    blank_grid[0, 0] = 7
    board_format = AgentEncodedFormat(RandomPolicyClient(0), counter, EncoderSandbox())
    text = board_format.render(make_observation(blank_grid), None)[0]["text"]
    assert "color 7: x 0-0, y 0-0" in text
    assert board_format.drain_overhead().total > 0
    assert board_format.drain_overhead().total == 0
