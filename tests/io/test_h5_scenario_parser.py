import logging
from unittest import mock

import h5py
import pytest
import torch

from artist.io import h5_scenario_parser
from artist.util import constants


@pytest.mark.parametrize(
    "kinematics_type",
    ["invalid_kinematics_type"],
)
def test_load_kinematics_deviations(kinematics_type: str, device: torch.device) -> None:
    """
    Test that unsupported kinematics types raise a ValueError when loading kinematics deviations from an HDF5 file.

    Parameters
    ----------
    kinematics_type : str
        The kinematics type to be tested.
    device : torch.device
        The device on which to initialize tensors.

    Raises
    ------
    AssertionError
        If test does not complete as expected.
    """
    scenario_file = mock.MagicMock(spec=h5py.File)

    mock_level_1 = mock.MagicMock()

    scenario_file.__getitem__.side_effect = lambda key: {
        constants.heliostat_kinematics_key: mock_level_1
    }[key]

    log = mock.MagicMock(spec=logging.Logger)

    with pytest.raises(ValueError) as exc_info:
        h5_scenario_parser.kinematics_deviations(
            prototype=False,
            kinematics_type=kinematics_type,
            scenario_file=scenario_file,
            log=log,
            device=device,
        )

    assert "is not yet implemented" in str(exc_info.value)
    assert kinematics_type in str(exc_info.value)


@pytest.mark.parametrize(
    "actuator_type, expected_error_message_fragment",
    [
        (
            "invalid_actuator_type",
            "is not yet implemented",
        ),
        (
            "linear",
            "Expected 2 actuators, found 0 actuator(s).",
        ),
        (
            "ideal",
            "Expected 2 actuators, found 0 actuator(s).",
        ),
    ],
)
def test_load_actuator_parameters(
    actuator_type: str, expected_error_message_fragment: str, device: torch.device
) -> None:
    """
    Test that invalid actuator setup/type raises a ValueError when loading actuator parameters from an HDF5 file.

    Parameters
    ----------
    actuator_type : str
        The actuator type to be tested.
    expected_error_message_fragment : str
        The expected error message fragment.
    device : torch.device
        The device on which to initialize tensors.

    Raises
    ------
    AssertionError
        If test does not complete as expected.
    """
    scenario_file = mock.MagicMock(spec=h5py.File)

    mock_level_actuators = mock.MagicMock()

    # Return an empty/unspecified actuator group to trigger count/type validation paths.
    scenario_file.__getitem__.side_effect = lambda key: {
        constants.heliostat_actuator_key: mock_level_actuators
    }[key]

    log = mock.MagicMock(spec=logging.Logger)

    with pytest.raises(ValueError) as exc_info:
        h5_scenario_parser.actuator_parameters(
            prototype=False,
            actuator_type=actuator_type,
            scenario_file=scenario_file,
            number_of_actuators=2,
            log=log,
            device=device,
        )
    assert expected_error_message_fragment in str(exc_info.value)


@pytest.mark.parametrize(
    "stored_properties, expected, expected_warnings",
    [
        ({"mirror_roughness": 0.25, "mirror_reflectivity": 0.8}, (0.25, 0.8), []),
        ({"mirror_roughness": 0.25}, (0.25, 0.935), ["mirror_reflectivity"]),
        ({}, (1.0, 0.935), ["mirror_roughness", "mirror_reflectivity"]),
    ],
)
def test_mirror_config(
    stored_properties: dict[str, float],
    expected: tuple[float, float],
    expected_warnings: list[str],
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    Test loading the optical mirror properties with and without stored values.

    Parameters
    ----------
    stored_properties : dict[str, float]
        The properties stored as attributes of the heliostats in the scenario.
    expected : tuple[float, float]
        The expected mirror roughness and reflectivity.
    expected_warnings : list[str]
        The properties for which a fallback warning is expected.
    tmp_path : pathlib.Path
        A temporary directory.
    caplog : pytest.LogCaptureFixture
        The fixture to capture logs.

    Raises
    ------
    AssertionError
        If test does not complete as expected.
    """
    with h5py.File(tmp_path / "scenario.h5", "w") as scenario_file:
        heliostats_config = scenario_file.create_group(constants.heliostat_key)
        for key, value in (stored_properties or {}).items():
            heliostats_config.attrs[key] = value

    with h5py.File(tmp_path / "scenario.h5", "r") as scenario_file:
        with caplog.at_level(logging.WARNING):
            mirror_config = h5_scenario_parser.mirror_config(
                scenario_file=scenario_file
            )

    assert mirror_config.mirror_roughness == pytest.approx(expected[0])
    assert mirror_config.mirror_reflectivity == pytest.approx(expected[1])
    for key in (constants.mirror_roughness, constants.mirror_reflectivity):
        assert (f"No {key} defined" in caplog.text) == (key in expected_warnings)
