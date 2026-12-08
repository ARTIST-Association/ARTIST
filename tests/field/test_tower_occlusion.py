from unittest import mock

import torch

from artist.field import (
    TowerOcclusion,
    TowerTargetAreasCylindrical,
    TowerTargetAreasPlanar,
)


def test_from_rectangle(device: torch.device) -> None:
    """
    Test the creation of a rectangular tower occlusion primitive.

    Parameters
    ----------
    device : torch.device
        The device on which to initialize tensors.

    Raises
    ------
    AssertionError
        If test does not complete as expected.
    """
    tower_occlusion = TowerOcclusion.from_rectangle(
        centers=torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device),
        widths=torch.tensor([8.0], device=device),
        bottoms=torch.tensor([-5.0], device=device),
        tops=torch.tensor([60.0], device=device),
        normals=torch.tensor([[0.0, 1.0, 0.0, 0.0]], device=device),
    )

    expected_corners = torch.tensor(
        [
            [
                [-4.0, 0.0, -5.0, 1.0],
                [4.0, 0.0, -5.0, 1.0],
                [4.0, 0.0, 60.0, 1.0],
                [-4.0, 0.0, 60.0, 1.0],
            ]
        ],
        device=device,
    )
    expected_spans = torch.tensor(
        [[[8.0, 0.0, 0.0, 0.0], [0.0, 0.0, 65.0, 0.0]]], device=device
    )
    expected_normals = torch.tensor([[0.0, 1.0, 0.0, 0.0]], device=device)

    torch.testing.assert_close(tower_occlusion.corners, expected_corners)
    torch.testing.assert_close(tower_occlusion.spans, expected_spans)
    torch.testing.assert_close(tower_occlusion.normals, expected_normals)


def test_from_target_areas(device: torch.device) -> None:
    """
    Test the creation of box-shaped towers from planar target areas.

    Parameters
    ----------
    device : torch.device
        The device on which to initialize tensors.

    Raises
    ------
    AssertionError
        If test does not complete as expected.
    """
    # Two target areas on the first tower, one target area on a second tower.
    target_areas = mock.MagicMock(spec=TowerTargetAreasPlanar)
    target_areas.number_of_target_areas = 3
    target_areas.centers = torch.tensor(
        [[0.0, 2.0, 50.0, 1.0], [0.0, 2.0, 60.0, 1.0], [30.0, 0.0, 20.0, 1.0]],
        device=device,
    )
    target_areas.normals = torch.tensor(
        [[0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        device=device,
    )
    target_areas.dimensions = torch.tensor(
        [[6.0, 4.0], [6.0, 4.0], [2.0, 2.0]], device=device
    )

    tower_occlusion = TowerOcclusion.from_target_areas(target_areas=[target_areas])

    # Front face of the first tower in the target area plane, up to the top of the upper target area.
    expected_front_face = torch.tensor(
        [
            [-3.0, 2.0, 0.0, 1.0],
            [3.0, 2.0, 0.0, 1.0],
            [3.0, 2.0, 62.0, 1.0],
            [-3.0, 2.0, 62.0, 1.0],
        ],
        device=device,
    )
    # The box extends behind the target area, i.e., to the south.
    expected_back_face_north = torch.tensor(-4.0, device=device)

    assert tower_occlusion.corners.shape == (8, 4, 4)
    torch.testing.assert_close(tower_occlusion.corners[0], expected_front_face)
    torch.testing.assert_close(
        tower_occlusion.corners[1, :, 1], expected_back_face_north.expand(4)
    )
    torch.testing.assert_close(
        tower_occlusion.corners[4:, :, 2].amax(), torch.tensor(21.0, device=device)
    )


def test_from_target_areas_cylinder(device: torch.device) -> None:
    """
    Test the creation of a box-shaped tower inside a cylindrical target area, skipping empty target area groups.

    Parameters
    ----------
    device : torch.device
        The device on which to initialize tensors.

    Raises
    ------
    AssertionError
        If test does not complete as expected.
    """
    empty_planar_target_areas = mock.MagicMock(spec=TowerTargetAreasPlanar)
    empty_planar_target_areas.number_of_target_areas = 0

    cylindrical_target_areas = mock.MagicMock(spec=TowerTargetAreasCylindrical)
    cylindrical_target_areas.number_of_target_areas = 1
    cylindrical_target_areas.centers = torch.tensor(
        [[10.0, 0.0, 40.0, 1.0]], device=device
    )
    cylindrical_target_areas.normals = torch.tensor(
        [[0.0, 1.0, 0.0, 0.0]], device=device
    )
    cylindrical_target_areas.radii = torch.tensor([2.0], device=device)
    cylindrical_target_areas.heights = torch.tensor([4.0], device=device)

    tower_occlusion = TowerOcclusion.from_target_areas(
        target_areas=[empty_planar_target_areas, cylindrical_target_areas]
    )

    half_side = 2.0 / 2**0.5
    expected_front_face = torch.tensor(
        [
            [10.0 - half_side, half_side, 0.0, 1.0],
            [10.0 + half_side, half_side, 0.0, 1.0],
            [10.0 + half_side, half_side, 42.0, 1.0],
            [10.0 - half_side, half_side, 42.0, 1.0],
        ],
        device=device,
    )

    assert tower_occlusion.corners.shape == (4, 4, 4)
    torch.testing.assert_close(tower_occlusion.corners[0], expected_front_face)
    torch.testing.assert_close(
        tower_occlusion.corners[1, :, 1], torch.full((4,), -half_side, device=device)
    )
