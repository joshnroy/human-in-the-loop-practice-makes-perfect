import pytest

from analysis.render_kitchen_physics_log import PhysicsLogVideo


@pytest.mark.parametrize(
    ("start", "stop", "last", "expected"),
    [
        (None, None, None, (0, 100)),
        (10, 20, None, (10, 20)),
        (None, None, 30, (70, 100)),
        (None, 50, 30, (20, 50)),
        (None, None, 500, (0, 100)),
        (-5, None, None, (95, 100)),
    ],
)
def test_window_counts_rows_from_the_end_of_the_log(*, start, stop, last, expected) -> None:
    assert PhysicsLogVideo.window(rows=100, start=start, stop=stop, last=last) == expected


def test_last_and_start_together_are_refused() -> None:
    with pytest.raises(ValueError, match="exclusive"):
        PhysicsLogVideo.window(rows=100, start=1, stop=None, last=5)
