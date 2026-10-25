"""GatherSweep's gather stroke geometry: [lane, angle] -> an on-shelf head-centre line
that auto-stops at the shelf's centre line or 3 cm behind the front edge."""

import numpy as np
import pytest

from hitl_pmp.environments.sweepoffshelf3d.scripted_skills import (
    GATHER_BAND_X,
    GATHER_STOP_BEHIND,
    HEAD_HALF,
    AngledLane,
    GatherSweepParams,
    SkillFailed,
)

FRONT_X = 1.373


def test_line_crosses_the_band_middle_at_the_lane() -> None:
    lane = AngledLane.gather(lane=0.12, angle=-30.0, front_x=FRONT_X)
    assert lane is not None
    d, n = lane.direction, lane.normal
    band = np.array([GATHER_BAND_X, 0.12])
    assert lane.turn is not None
    for p in (lane.start, lane.end, lane.turn):
        assert np.isclose((p - band) @ n, 0.0)
    assert lane.shift == 0.0
    assert (lane.end - lane.start) @ d > 0.0


def test_stops_at_the_centre_line_when_it_comes_first() -> None:
    # From the +y side, pulling toward -y at a steep-ish angle: y = 0 comes first.
    lane = AngledLane.gather(lane=0.05, angle=-45.0, front_x=FRONT_X, stop="centre")
    assert lane is not None
    assert np.isclose(lane.end[1], 0.0, atol=1e-9)
    assert lane.end[0] > FRONT_X + GATHER_STOP_BEHIND


def test_stops_behind_the_front_edge_when_that_comes_first() -> None:
    lane = AngledLane.gather(lane=0.15, angle=-10.0, front_x=FRONT_X, stop="centre")
    assert lane is not None
    assert np.isclose(lane.end[0], FRONT_X + GATHER_STOP_BEHIND)
    assert lane.end[1] > 0.0


def test_moving_away_from_the_centre_line_stops_at_the_front_edge() -> None:
    lane = AngledLane.gather(lane=0.05, angle=20.0, front_x=FRONT_X, stop="centre")
    assert lane is not None
    assert np.isclose(lane.end[0], FRONT_X + GATHER_STOP_BEHIND)


def test_head_is_perpendicular_and_inside_at_start() -> None:
    lane = AngledLane.gather(lane=-0.1, angle=40.0, front_x=FRONT_X)
    assert lane is not None
    assert abs(lane.direction @ lane.normal) < 1e-12
    assert np.isclose(np.rad2deg(np.arctan2(lane.direction[1], -lane.direction[0])), 40.0)
    assert AngledLane.footprint_ok(head=lane.start, angle=40.0, front_x=FRONT_X)


def test_steep_angle_lane_sets_depth_through_the_centre_line() -> None:
    shallow = AngledLane.gather(lane=-0.2, angle=75.0, front_x=FRONT_X, check_reach=False)
    deep = AngledLane.gather(lane=0.0, angle=75.0, front_x=FRONT_X, check_reach=False)
    assert shallow is not None and deep is not None
    # Both lines pass y = 0; the lane moves that crossing in x.
    for lane in (shallow, deep):
        t = -lane.start[1] / lane.direction[1]
        crossing = lane.start + t * lane.direction
        assert np.isclose(crossing[1], 0.0)
    xs = [
        (lane.start - lane.start[1] / lane.direction[1] * lane.direction)[0]
        for lane in (shallow, deep)
    ]
    assert xs[1] > xs[0]


def test_sideways_gather_has_no_line_reach_in_inside_the_cupboard() -> None:
    with pytest.raises(SkillFailed):
        AngledLane.gather(lane=0.0, angle=90.0, front_x=FRONT_X, reach="line")


@pytest.mark.parametrize(("angle", "lane"), [(45.0, -0.15), (60.0, -0.2), (75.0, 0.0), (90.0, 0.0)])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_turn_reach_enters_straight_then_turns_inside(
    *, angle: float, lane: float, sign: float
) -> None:
    a = sign * angle
    plan = AngledLane.gather(lane=sign * lane if abs(a) <= 60 else lane, angle=a, front_x=FRONT_X)
    assert plan is not None and plan.turn is not None
    turn = plan.turn
    # Straight in at the straight stroke's angle, from the mouth to the turn point.
    np.testing.assert_allclose(plan.mouth, [FRONT_X - 0.12, turn[1]])
    for x in np.arange(plan.mouth[0], turn[0] + 1e-9, 0.01):
        assert AngledLane.footprint_ok(head=np.array([x, turn[1]]), angle=0.0, front_x=FRONT_X)
    # The turn at hover keeps the wiper inside at every intermediate angle.
    for t in np.linspace(0.0, a, 19):
        assert AngledLane.footprint_ok(head=turn, angle=t, front_x=FRONT_X)
    # The turn point is on the gather line between start and end.
    d = plan.direction
    assert -1e-9 <= (turn - plan.start) @ d <= (plan.end - plan.start) @ d + 1e-9
    assert (plan.end - plan.start) @ d > 0.0


def test_default_stop_is_the_front_corner() -> None:
    front = AngledLane.gather(lane=0.15, angle=-20.0, front_x=FRONT_X)
    centre = AngledLane.gather(lane=0.15, angle=-20.0, front_x=FRONT_X, stop="centre")
    assert front is not None and centre is not None
    assert front.end[0] > centre.end[0]


def test_params_bound_lanes_and_angles() -> None:
    GatherSweepParams(gathers=[(0.2, -60.0)], sweep_lane=-0.2, sweep_angle=45.0)
    with pytest.raises(ValueError):
        GatherSweepParams(gathers=[(0.21, 0.0)], sweep_lane=0.0, sweep_angle=0.0)
    with pytest.raises(ValueError):
        GatherSweepParams(gathers=[(0.0, 0.0)], sweep_lane=0.0, sweep_angle=46.0)


@pytest.mark.parametrize("angle", [-45.0, -20.0, 20.0, 45.0])
def test_front_point_stop_keeps_the_whole_head_behind_the_edge_margin(*, angle: float) -> None:
    lane = AngledLane.gather(
        lane=-np.sign(angle) * 0.15, angle=angle, front_x=FRONT_X, stop="front"
    )
    assert lane is not None
    d, n = lane.direction, lane.normal
    corners = [
        lane.end + u * HEAD_HALF[0] * d + v * HEAD_HALF[1] * n for u in (-1, 1) for v in (-1, 1)
    ]
    if np.isclose(min(c[0] for c in corners), FRONT_X + GATHER_STOP_BEHIND):
        return
    # Otherwise it stopped at the centre line first, with the head still behind the margin.
    assert np.isclose(lane.end[1], 0.0, atol=1e-9)
    assert min(c[0] for c in corners) > FRONT_X + GATHER_STOP_BEHIND


def test_centre_stop_lets_an_angled_head_hang_past_the_margin() -> None:
    lane = AngledLane.gather(lane=0.15, angle=-20.0, front_x=FRONT_X, stop="centre")
    assert lane is not None
    tip = lane.end[0] - HEAD_HALF[1] * abs(lane.normal[0]) - HEAD_HALF[0] * abs(lane.direction[0])
    assert tip < FRONT_X + GATHER_STOP_BEHIND


@pytest.mark.parametrize(
    ("angle", "lane"), [(-17.0, -0.02), (30.0, -0.1), (60.0, -0.2), (90.0, 0.0)]
)
def test_turn_reach_exits_by_turning_back_nearest_the_end(*, angle: float, lane: float) -> None:
    plan = AngledLane.gather(lane=lane, angle=angle, front_x=FRONT_X)
    assert plan is not None and plan.exit is not None
    d = plan.direction
    # On the line, between start and end, as near the end as the turn back allows.
    assert -1e-9 <= (plan.exit - plan.start) @ d <= (plan.end - plan.start) @ d + 1e-9
    for t in np.linspace(0.0, angle, 19):
        assert AngledLane.footprint_ok(head=plan.exit, angle=t, front_x=FRONT_X)
    for x in np.arange(FRONT_X - 0.12, plan.exit[0] + 1e-9, 0.01):
        assert AngledLane.footprint_ok(head=np.array([x, plan.exit[1]]), angle=0.0, front_x=FRONT_X)


def test_exit_is_the_end_when_the_turn_back_fits_there() -> None:
    plan = AngledLane.gather(lane=-0.02, angle=-17.0, front_x=FRONT_X)
    assert plan is not None and plan.exit is not None
    np.testing.assert_allclose(plan.exit, plan.end)
