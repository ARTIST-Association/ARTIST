from unittest.mock import MagicMock, patch

import pytest
import torch

from artist.field import HeliostatField, HeliostatGroupRigidBody
from artist.raytracing import HeliostatRayTracer
from artist.scenario import Scenario
from artist.scene.sun import Sun


@pytest.fixture()
def mock_scenario() -> Scenario:
    """
    Define a mock scenario used in tests.

    Returns
    -------
    Scenario
        The mocked scenario.
    """
    mock_scenario = MagicMock(spec=Scenario)
    mock_heliostat_field = MagicMock(spec=HeliostatField)
    mock_heliostat_group = MagicMock(spec=HeliostatGroupRigidBody)
    mock_scenario.heliostat_field = mock_heliostat_field
    mock_scenario.heliostat_field.heliostat_groups = [mock_heliostat_group]
    return mock_scenario


@pytest.mark.parametrize(
    "active_heliostats_mask_scenario, active_heliostats_mask, expected",
    [
        (
            torch.tensor([0, 0, 1, 0], dtype=torch.int32),
            torch.tensor([0, 1, 1, 0], dtype=torch.int32),
            "Some heliostats were not aligned and cannot be raytraced.",
        ),
        (
            torch.tensor([0, 5, 1, 0], dtype=torch.int32),
            torch.tensor([1, 1, 0, 1], dtype=torch.int32),
            "Some heliostats were not aligned and cannot be raytraced.",
        ),
    ],
)
def test_trace_rays_unaligned_heliostats_error(
    mock_scenario: Scenario,
    active_heliostats_mask_scenario: torch.Tensor,
    active_heliostats_mask: torch.Tensor,
    expected: str,
    device: torch.device,
) -> None:
    """
    Test that unaligned heliostats raise ValueError while raytracing.

    Parameters
    ----------
    mock_scenario : Scenario
        A mocked scenario.
    active_heliostats_mask_scenario : torch.Tensor
        The active heliostats mask defined in the scenario.
    active_heliostats_mask : torch.Tensor
        The active heliostats mask given to the trace rays method.
    expected : str
        The expected error message.
    device : torch.device
        The device on which to initialize tensors.

    Raises
    ------
    AssertionError
        If test does not complete as expected.
    """
    mock_scenario.heliostat_field.heliostat_groups[
        0
    ].active_heliostats_mask = active_heliostats_mask_scenario
    mock_ray_tracer = MagicMock(spec=HeliostatRayTracer)
    mock_ray_tracer.scenario = mock_scenario
    mock_ray_tracer.heliostat_group = mock_scenario.heliostat_field.heliostat_groups[0]
    mock_ray_tracer.bitmap_resolution_e = 50
    mock_ray_tracer.bitmap_resolution_u = 50
    mock_ray_tracer._blocking_index_cache = {}

    with patch(
        "artist.raytracing.heliostat_ray_tracer.HeliostatRayTracer.trace_rays",
        wraps=HeliostatRayTracer.trace_rays,
    ) as mock_method:
        with pytest.raises(AssertionError) as exc_info:
            mock_ray_tracer.trace_rays = MagicMock(wraps=HeliostatRayTracer.trace_rays)
            mock_ray_tracer.trace_rays(
                self=mock_ray_tracer,
                incident_ray_directions=torch.tensor(
                    [
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                    ],
                    device=device,
                ),
                active_heliostats_mask=active_heliostats_mask,
                target_area_indices=torch.tensor([0]),
                device=device,
            )
            mock_method.assert_called_once()

        assert expected in str(exc_info.value)


def _trace_single_heliostat(
    mirror_roughness: float,
    mirror_reflectivity: float,
    device: torch.device,
    sun_covariance: float | None = None,
) -> torch.Tensor:
    """
    Trace the single heliostat of the STRAL test scenario onto the receiver with the given mirror properties.

    Parameters
    ----------
    mirror_roughness : float
        The mirror roughness in mrad.
    mirror_reflectivity : float
        The mirror reflectivity.
    device : torch.device
        The device on which to initialize tensors.
    sun_covariance : float | None
        Overrides the covariance of the sun distribution if given (default is None).

    Returns
    -------
    torch.Tensor
        The bitmap of the heliostat.
        Shape is ``[1, bitmap_resolution_u, bitmap_resolution_e]``.
    """
    import pathlib

    import h5py

    from artist import ARTIST_ROOT
    from artist.util import constants

    torch.manual_seed(7)
    with h5py.File(
        pathlib.Path(ARTIST_ROOT)
        / "tests/data/scenarios/test_scenario_stral_single_heliostat.h5",
        "r",
    ) as scenario_file:
        scenario = Scenario.load_scenario_from_hdf5(
            scenario_file=scenario_file,
            number_of_surface_points_per_facet=torch.tensor([20, 20], device=device),
            device=device,
        )
    if sun_covariance is not None:
        light_source = scenario.light_sources.light_source_list[0]
        if isinstance(light_source, Sun):
            light_source.distribution_parameters[constants.light_source_covariance] = (
                sun_covariance
            )

    heliostat_group = scenario.heliostat_field.heliostat_groups[0]
    heliostat_group.mirror_roughness = mirror_roughness
    heliostat_group.mirror_reflectivity = mirror_reflectivity

    active_heliostats_mask = torch.ones(1, dtype=torch.int32, device=device)
    target_area_indices = torch.tensor([0], device=device)
    incident_ray_directions = torch.tensor([[0.0, 1.0, 0.0, 0.0]], device=device)
    heliostat_group.activate_heliostats(
        active_heliostats_mask=active_heliostats_mask, device=device
    )
    heliostat_group.align_surfaces_with_incident_ray_directions(
        aim_points=scenario.solar_tower.get_centers_of_target_areas(
            target_area_indices=target_area_indices, device=device
        ),
        incident_ray_directions=incident_ray_directions,
        active_heliostats_mask=active_heliostats_mask,
        device=device,
    )
    ray_tracer = HeliostatRayTracer(
        scenario=scenario,
        heliostat_group=heliostat_group,
        occlusion_active=False,
        bitmap_resolution=torch.tensor([128, 128], device=device),
        device=device,
    )
    bitmaps, _ = ray_tracer.trace_rays(
        incident_ray_directions=incident_ray_directions,
        active_heliostats_mask=active_heliostats_mask,
        target_area_indices=target_area_indices,
        device=device,
    )
    return bitmaps


def test_mirror_reflectivity_scales_flux(device: torch.device) -> None:
    """
    Test that the flux scales linearly with the mirror reflectivity.

    Parameters
    ----------
    device : torch.device
        The device on which to initialize tensors.

    Raises
    ------
    AssertionError
        If test does not complete as expected.
    """
    full = _trace_single_heliostat(
        mirror_roughness=0.0, mirror_reflectivity=1.0, device=device
    )
    half = _trace_single_heliostat(
        mirror_roughness=0.0, mirror_reflectivity=0.5, device=device
    )

    assert full.sum() > 0
    torch.testing.assert_close(half, 0.5 * full)


def test_mirror_roughness_widens_flux(device: torch.device) -> None:
    """
    Test that the mirror roughness spreads the flux without changing the intercepted power much.

    Parameters
    ----------
    device : torch.device
        The device on which to initialize tensors.

    Raises
    ------
    AssertionError
        If test does not complete as expected.
    """

    def spread(bitmap: torch.Tensor) -> torch.Tensor:
        weights = bitmap[0] / bitmap[0].sum()
        u, e = torch.meshgrid(
            torch.arange(bitmap.shape[1], device=device, dtype=torch.float),
            torch.arange(bitmap.shape[2], device=device, dtype=torch.float),
            indexing="ij",
        )
        mean_u, mean_e = (weights * u).sum(), (weights * e).sum()
        return (weights * ((u - mean_u) ** 2 + (e - mean_e) ** 2)).sum()

    smooth = _trace_single_heliostat(
        mirror_roughness=0.0, mirror_reflectivity=1.0, device=device
    )
    rough = _trace_single_heliostat(
        mirror_roughness=5.0, mirror_reflectivity=1.0, device=device
    )

    assert spread(rough) > spread(smooth)
    assert rough.amax() < smooth.amax()


def test_mirror_roughness_requires_sun_covariance(device: torch.device) -> None:
    """
    Test that a mirror roughness cannot be combined with a sun distribution without spread.

    Parameters
    ----------
    device : torch.device
        The device on which to initialize tensors.

    Raises
    ------
    AssertionError
        If test does not complete as expected.
    """
    with pytest.raises(ValueError) as exc_info:
        _trace_single_heliostat(
            mirror_roughness=1.0,
            mirror_reflectivity=1.0,
            device=device,
            sun_covariance=0.0,
        )
    assert (
        "A mirror roughness requires a sun distribution with a positive covariance."
        in str(exc_info.value)
    )
