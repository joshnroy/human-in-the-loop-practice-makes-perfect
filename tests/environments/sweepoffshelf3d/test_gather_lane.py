"""GatherSweep's gather stroke geometry: [lane, angle] -> an on-shelf head-centre line
that auto-stops at the shelf's centre line or 3 cm behind the front edge."""

import numpy as np
import pytest

from hitl_pmp.environments.sweepoffshelf3d.scripted_skills import (
    GATHER_BAND_X,
    GATHER_STOP_BEHIND,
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
    for p in (lane.start, lane.end, lane.mouth):
        assert np.isclose((p - band) @ n, 0.0)
    assert lane.shift == 0.0
    assert (lane.end - lane.start) @ d > 0.0


def test_stops_at_the_centre_line_when_it_comes_first() -> None:
    # From the +y side, pulling toward -y at a steep-ish angle: y = 0 comes first.
    lane = AngledLane.gather(lane=0.05, angle=-45.0, front_x=FRONT_X)
    assert lane is not None
    assert np.isclose(lane.end[1], 0.0, atol=1e-9)
    assert lane.end[0] > FRONT_X + GATHER_STOP_BEHIND


def test_stops_behind_the_front_edge_when_that_comes_first() -> None:
    lane = AngledLane.gather(lane=0.15, angle=-10.0, front_x=FRONT_X)
    assert lane is not None
    assert np.isclose(lane.end[0], FRONT_X + GATHER_STOP_BEHIND)
    assert lane.end[1] > 0.0


def test_moving_away_from_the_centre_line_stops_at_the_front_edge() -> None:
    lane = AngledLane.gather(lane=0.05, angle=20.0, front_x=FRONT_X)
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


def test_sideways_gather_has_no_reach_in_inside_the_cupboard() -> None:
    with pytest.raises(SkillFailed):
        AngledLane.gather(lane=0.0, angle=90.0, front_x=FRONT_X)


def test_params_bound_lanes_and_angles() -> None:
    GatherSweepParams(gathers=[(0.2, -60.0)], sweep_lane=-0.2, sweep_angle=45.0)
    with pytest.raises(ValueError):
        GatherSweepParams(gathers=[(0.21, 0.0)], sweep_lane=0.0, sweep_angle=0.0)
    with pytest.raises(ValueError):
        GatherSweepParams(gathers=[(0.0, 0.0)], sweep_lane=0.0, sweep_angle=46.0)
