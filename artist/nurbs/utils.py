import torch

from artist.util import indices
from artist.util.env import get_device


def create_nurbs_evaluation_grid(
    number_of_evaluation_points: torch.Tensor,
    epsilon: float = 1e-7,
    device: torch.device | None = None,
) -> torch.Tensor:
    """
    Create a grid of evaluation points for a NURBS surface.

    Parameters
    ----------
    number_of_evaluation_points : torch.Tensor
        The number of nurbs evaluation points in east and north direction.
        Shape is ``[2]``.
    epsilon : float
        Offset for the NURBS evaluation points (default is 1e-7).
        NURBS are defined in the interval of [0, 1] but have numerical instabilities at their endpoints.
        Therefore, the evaluation points need a small offset from the endpoints.
    device : torch.device | None
        The device on which to perform computations or load tensors and models (default is None).
        If None, ``ARTIST`` will automatically select the most appropriate
        device (CUDA or CPU) based on availability and OS.

    Returns
    -------
    torch.Tensor
        The evaluation points.
        Shape is ``[number_of_evaluation_points_e * number_of_evaluation_points_n, 2]``.
    """
    device = get_device(device=device)

    evaluation_points_e = torch.linspace(
        epsilon,
        1 - epsilon,
        int(number_of_evaluation_points[indices.evaluation_points_e].item()),
        device=device,
    )
    evaluation_points_n = torch.linspace(
        epsilon,
        1 - epsilon,
        int(number_of_evaluation_points[indices.evaluation_points_n].item()),
        device=device,
    )
    return torch.cartesian_prod(evaluation_points_e, evaluation_points_n)


def greville_abscissae(
    number_of_control_points: int,
    degree: int = 3,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """
    Compute the Greville abscissae of the clamped uniform knot vector used in ``ARTIST``.

    Placing control points at the Greville abscissae makes a B-spline linearly parametrized
    (linear precision), i.e., uniformly spaced evaluation parameters result in equidistant surface points.
    For ``number_of_control_points == degree + 1`` (Bezier case) they coincide with an equidistant grid.

    Parameters
    ----------
    number_of_control_points : int
        The number of control points in one direction.
    degree : int
        The spline degree in this direction (default is 3).
    device : torch.device | None
        The device on which to create the tensor (default is None).
    dtype : torch.dtype | None
        The data type of the tensor (default is None).

    Raises
    ------
    ValueError
        If there are fewer control points than ``degree + 1``.

    Returns
    -------
    torch.Tensor
        The Greville abscissae in [0, 1].
        Shape is ``[number_of_control_points]``.
    """
    if number_of_control_points < degree + 1:
        raise ValueError(
            f"At least degree + 1 = {degree + 1} control points are required, got {number_of_control_points}."
        )
    if degree == 0:
        return torch.linspace(
            0, 1, number_of_control_points, device=device, dtype=dtype
        )

    # Same clamped uniform knot vector as in NURBSSurfaces.calculate_uniform_knot_vectors.
    knots = torch.cat(
        [
            torch.zeros(degree, device=device, dtype=dtype),
            torch.linspace(
                0, 1, number_of_control_points - degree + 1, device=device, dtype=dtype
            ),
            torch.ones(degree, device=device, dtype=dtype),
        ]
    )
    # xi_i = mean(t_{i+1}, ..., t_{i+degree}) for i = 0, ..., number_of_control_points - 1.
    return knots.unfold(0, degree, 1)[1 : number_of_control_points + 1].mean(dim=-1)


def create_planar_nurbs_control_points(
    number_of_control_points: torch.Tensor,
    canting: torch.Tensor,
    degrees: torch.Tensor = torch.tensor([3, 3]),
    device: torch.device | None = None,
) -> torch.Tensor:
    """
    Create planar NURBS control points for each facet.

    With the clamped uniform knot vector used in ``ARTIST``, an equidistant grid of control points only yields
    equidistant surface points if the number of control points equals ``degrees + 1``; with more control points,
    the surface points evaluated on a uniform (u, v) grid are denser towards the facet center and sparser near the
    edges, because each ray carries the same power, the facet center is then overweighted.
    Therefore, the generated control points form a flat grid located at the Greville abscissae of the
    clamped uniform knot vector. This makes the surface linearly parametrized, so surface points
    evaluated on a uniform (u, v) grid are equidistant, independent of the number of control points.
    For ``number_of_control_points == degrees + 1`` the Greville abscissae coincide with an equidistant grid.
    The grid extent is derived from the norm of the canting vectors, which encode the
    dimensions of the facets.

    Parameters
    ----------
    number_of_control_points : torch.Tensor
        The number of NURBS control points.
        Shape is ``[2]``.
    canting : torch.Tensor
        The canting vector for each facet.
        Shape is ``[number_of_facets, 2, 4]``.
    degrees : torch.Tensor
        The spline degrees in u and v direction (default is ``torch.tensor([3, 3])``).
        Must match the degrees used for evaluating the surface.
        Shape is ``[2]``.
    device : torch.device | None
        The device on which to perform computations or load tensors and models (default is None).
        If None, ``ARTIST`` will automatically select the most appropriate
        device (CUDA or CPU) based on availability and OS.

    Returns
    -------
    torch.Tensor
        Planar control point grids for each facet.
        Shape is ``[number_of_facets, number_of_control_points_u_direction, number_of_control_points_v_direction, 3]``.
    """
    device = get_device(device=device)

    number_of_control_points = number_of_control_points.to(device)
    canting = canting.to(device)

    n_u = int(number_of_control_points[indices.nurbs_u].item())
    n_v = int(number_of_control_points[indices.nurbs_v].item())
    degree_u = int(degrees[indices.nurbs_u].item())
    degree_v = int(degrees[indices.nurbs_v].item())

    number_of_facets = canting.shape[indices.facet_index_unbatched]

    control_points = torch.zeros(
        (
            number_of_facets,
            n_u,
            n_v,
            3,
        ),
        device=device,
        dtype=canting.dtype,
    )

    # Greville abscissae instead of an equidistant grid, so that the surface is linearly parametrized.
    u_lin = greville_abscissae(n_u, degree=degree_u, device=device, dtype=canting.dtype)
    v_lin = greville_abscissae(n_v, degree=degree_v, device=device, dtype=canting.dtype)

    # Per-facet extents in local in-plane directions.
    facet_dimensions = torch.norm(canting, dim=indices.canting)
    u_coordinates = (
        -facet_dimensions[:, indices.e, None]
        + 2 * facet_dimensions[:, indices.e, None] * u_lin
    )
    v_coordinates = (
        -facet_dimensions[:, indices.n, None]
        + 2 * facet_dimensions[:, indices.n, None] * v_lin
    )

    control_points[..., indices.nurbs_u] = u_coordinates[:, :, None]
    control_points[..., indices.nurbs_v] = v_coordinates[:, None, :]

    return control_points
