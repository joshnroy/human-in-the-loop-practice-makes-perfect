"""The food grasp's closing direction measured from the dumpling's current pose.

Face-0 grasps flatten the body's short axis onto the horizontal plane. For a dumpling
tipped on its side that axis is mostly vertical, and its flattened remainder no longer
spans the dumpling's narrow width. The pose-aware closing direction is instead the
horizontal direction across which the dumpling, as it lies now, is narrowest.
"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from hitl_pmp.environments.racktoserving3d.food import FOOD_GRASP_MAX_WIDTH_M, FoodClosing
from hitl_pmp.environments.racktoserving3d.potsticker import RackPotsticker


def yaw(*, degrees: float) -> np.ndarray:
    return Rotation.from_euler("z", degrees, degrees=True).as_matrix()


def parallel(*, a: np.ndarray, b: np.ndarray) -> float:
    """Angle, in degrees, between the lines along `a` and `b`."""
    cosine = abs(float(a @ b)) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


@pytest.mark.parametrize("degrees", [0.0, 17.0, 90.0, 133.0, -61.0])
def test_upright_the_closing_direction_is_the_short_axis(*, degrees):
    rotation = yaw(degrees=degrees)
    closing, width = FoodClosing.narrowest(rotation=rotation)
    assert closing[2] == 0.0
    assert np.isclose(np.linalg.norm(closing), 1.0)
    assert parallel(a=closing, b=rotation[:, 0]) < 0.5
    assert width == pytest.approx(RackPotsticker.extents()[0], abs=1e-6)


TIPPED = [
    Rotation.from_euler("x", 90, degrees=True).as_matrix(),
    Rotation.from_euler("y", 90, degrees=True).as_matrix(),
    Rotation.from_euler("y", 118, degrees=True).as_matrix(),
    Rotation.from_euler("xyz", [35.0, -50.0, 20.0], degrees=True).as_matrix(),
]


@pytest.mark.parametrize("tipped", TIPPED, ids=["roll90", "pitch90", "pitch118", "oblique"])
@pytest.mark.parametrize("degrees", [0.0, 23.0, 90.0, -140.0])
def test_the_closing_direction_turns_with_the_dumpling_and_its_width_does_not_change(
    *, tipped, degrees
):
    closing, width = FoodClosing.narrowest(rotation=tipped)
    turned_closing, turned_width = FoodClosing.narrowest(rotation=yaw(degrees=degrees) @ tipped)
    assert turned_width == pytest.approx(width, abs=1e-6)
    assert parallel(a=turned_closing, b=yaw(degrees=degrees) @ closing) < 0.5


@pytest.mark.parametrize("tipped", TIPPED, ids=["roll90", "pitch90", "pitch118", "oblique"])
def test_no_horizontal_direction_is_narrower(*, tipped):
    closing, width = FoodClosing.narrowest(rotation=tipped)
    points = RackPotsticker.support_vertices() @ tipped.T
    for degrees in np.arange(0.0, 180.0, 0.25):
        direction = np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees)), 0.0])
        assert np.ptp(points @ direction) >= width - 1e-9
    assert np.ptp(points @ closing) == pytest.approx(width, abs=1e-9)


def test_every_resting_pose_fits_the_open_gripper():
    for rotation in Rotation.random(200, random_state=0).as_matrix():
        _, width = FoodClosing.narrowest(rotation=rotation)
        assert width <= FOOD_GRASP_MAX_WIDTH_M
