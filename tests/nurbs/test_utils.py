import pytest
import torch

from artist.nurbs.surfaces import NURBSSurfaces
from artist.nurbs.utils import (
    create_nurbs_evaluation_grid,
    create_planar_nurbs_control_points,
    greville_abscissae,
)


@pytest.mark.parametrize(
    "number_of_control_points, degree, expected",
    [
        (4, 3, torch.tensor([0.0, 1 / 3, 2 / 3, 1.0])),
        (5, 3, torch.tensor([0.0, 1 / 6, 0.5, 5 / 6, 1.0])),
        (5, 1, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])),
        (3, 0, torch.tensor([0.0, 0.5, 1.0])),
    ],
)
def test_greville_abscissae(
    number_of_control_points: int,
    degree: int,
    expected: torch.Tensor,
    device: torch.device,
) -> None:
    """
    Test the Greville abscissae of the clamped uniform knot vector.

    Parameters
    ----------
    number_of_control_points : int
        The number of control points.
    degree : int
        The spline degree.
    expected : torch.Tensor
        The expected abscissae.
    device : torch.device
        The device on which to initialize tensors.

    Raises
    ------
    AssertionError
        If test does not complete as expected.
    """
    abscissae = greville_abscissae(
        number_of_control_points=number_of_control_points,
        degree=degree,
        device=device,
    )
    torch.testing.assert_close(abscissae, expected.to(device))


def test_greville_abscissae_too_few_control_points() -> None:
    """
    Test that fewer than degree + 1 control points are rejected.

    Raises
    ------
    AssertionError
        If test does not complete as expected.
    """
    with pytest.raises(ValueError) as exc_info:
        greville_abscissae(number_of_control_points=3, degree=3)
    assert "At least degree + 1 = 4 control points are required, got 3." in str(
        exc_info.value
    )


def test_planar_control_points_give_equidistant_surface_points(
    device: torch.device,
) -> None:
    """
    Test that the planar control points make the surface linearly parametrized.

    With control points at the Greville abscissae, surface points evaluated on a uniform grid must be
    equidistant, also with more control points than ``degree + 1``.

    Parameters
    ----------
    device : torch.device
        The device on which to initialize tensors.

    Raises
    ------
    AssertionError
        If test does not complete as expected.
    """
    canting = torch.tensor(
        [[[1.0, 0.0, 0.0, 0.0], [0.0, 0.5, 0.0, 0.0]]], device=device
    )
    degrees = torch.tensor([3, 3], device=device)
    control_points = create_planar_nurbs_control_points(
        number_of_control_points=torch.tensor([8, 8], device=device),
        canting=canting,
        degrees=degrees,
        device=device,
    )
    surfaces = NURBSSurfaces(
        degrees=degrees,
        control_points=control_points[None],
        device=device,
    )
    evaluation_points = create_nurbs_evaluation_grid(
        number_of_evaluation_points=torch.tensor([11, 11], device=device),
        device=device,
    )
    surface_points, _ = surfaces.calculate_surface_points_and_normals(
        evaluation_points=evaluation_points[None, None].expand(1, 1, -1, -1),
        canting=canting[None],
        facet_translations=torch.zeros((1, 1, 4), device=device),
        device=device,
    )
    points = surface_points.reshape(11, 11, 4)
    spacing_e = points[1:, :, 0] - points[:-1, :, 0]
    spacing_n = points[:, 1:, 1] - points[:, :-1, 1]

    torch.testing.assert_close(
        spacing_e, torch.full_like(spacing_e, 0.2), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        spacing_n, torch.full_like(spacing_n, 0.1), atol=1e-5, rtol=1e-5
    )
