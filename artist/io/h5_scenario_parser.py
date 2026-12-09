import logging

import h5py
import torch

from artist.geometry import rotations
from artist.util import constants, indices
from artist.util.config import FacetConfig, MirrorConfig, SurfaceConfig
from artist.util.env import get_device

log = logging.getLogger(__name__)
"""A logger for the HDF5 scenario parser."""


def surface_config(
    prototype: bool,
    scenario_file: h5py.File,
    device: torch.device | None = None,
) -> SurfaceConfig:
    """
    Load a surface configuration from an HDF5 scenario file.

    Parameters
    ----------
    prototype : bool
        Whether a prototype or an individual surface configuration should be loaded.
    scenario_file : h5py.File
        The opened scenario HDF5 file containing the information.
    device : torch.device | None
        The device on which to perform computations or load tensors and models (default is None).
        If None, ``ARTIST`` will automatically select the most appropriate
        device (CUDA or CPU) based on availability and OS.

    Returns
    -------
    SurfaceConfig
        The surface configuration.
    """
    device = get_device(device=device)

    if prototype:
        facet_config = scenario_file[constants.prototype_key][
            constants.surface_prototype_key
        ][constants.facets_key]
    else:
        facet_config = scenario_file[constants.heliostat_surface_key][
            constants.facets_key
        ]

    facet_list = [
        FacetConfig(
            facet_key="",
            control_points=torch.tensor(
                facet_config[facet][constants.facet_control_points][()],
                dtype=torch.float,
                device=device,
            ),
            degrees=torch.tensor(
                [
                    facet_config[facet][constants.facet_degrees][()][indices.nurbs_u],
                    facet_config[facet][constants.facet_degrees][()][indices.nurbs_v],
                ],
                dtype=torch.int32,
                device=device,
            ),
            facet_translations=torch.tensor(
                facet_config[facet][constants.facets_translation_vector][()],
                dtype=torch.float,
                device=device,
            ),
            canting=torch.tensor(
                facet_config[facet][constants.facets_canting][()],
                dtype=torch.float,
                device=device,
            ),
        )
        for facet in facet_config.keys()
    ]
    return SurfaceConfig(facet_list=facet_list)


def mirror_config(scenario_file: h5py.File) -> MirrorConfig:
    """
    Load the optical mirror properties of the heliostats from an HDF5 scenario file.

    The properties are stored as attributes of the heliostat group. Properties that are not defined in the
    scenario, e.g., in scenarios generated with older versions of ``ARTIST``, fall back to their defaults.

    Parameters
    ----------
    scenario_file : h5py.File
        The opened scenario HDF5 file containing the information.

    Returns
    -------
    MirrorConfig
        The optical mirror properties.
    """
    heliostat_attributes = scenario_file[constants.heliostat_key].attrs
    properties = {}
    for key, default in (
        (constants.mirror_roughness, constants.default_mirror_roughness),
        (constants.mirror_reflectivity, constants.default_mirror_reflectivity),
    ):
        if key in heliostat_attributes:
            properties[key] = float(heliostat_attributes[key])
        else:
            log.warning(
                f"No {key} defined for the heliostats in this scenario, using the default value {default}. "
            )
            properties[key] = default
    return MirrorConfig(**properties)


def kinematics_deviations(
    prototype: bool,
    kinematics_type: str,
    scenario_file: h5py.File,
    log: logging.Logger,
    heliostat_name: str | None = None,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """
    Load kinematics deviations from an HDF5 scenario file.

    Parameters
    ----------
    prototype : bool
        Whether a prototype or individual kinematics deviations should be loaded.
    kinematics_type : str
        The kinematics type.
    scenario_file : h5py.File
        The opened scenario HDF5 file containing the information.
    log : logging.Logger
        The logger for the scenario loader.
    heliostat_name : str | None
        The heliostat name, only needed for individual heliostats, not prototypes (default is None).
    device : torch.device | None
        The device on which to perform computations or load tensors and models (default is None).
        If None, ``ARTIST`` will automatically select the most appropriate
        device (CUDA or CPU) based on availability and OS.

    Raises
    ------
    ValueError
        If the kinematics type in the scenario file is unknown.

    Returns
    -------
    torch.Tensor
        Translation deviation parameters for the kinematics.
    torch.Tensor
        Rotation deviation parameters for the kinematics.
    int
        The number of actuators needed for this kinematics type.
    """
    device = get_device(device=device)

    if prototype:
        kinematics_config = scenario_file[constants.prototype_key][
            constants.kinematics_prototype_key
        ]
    else:
        kinematics_config = scenario_file[constants.heliostat_kinematics_key]

    if kinematics_type == constants.rigid_body_key:
        translation_deviations, rotation_deviations = rigid_body_deviations(
            kinematics_config=kinematics_config,
            log=log,
            heliostat_name=heliostat_name,
            device=device,
        )
        number_of_actuators = constants.rigid_body_number_of_actuators
    else:
        raise ValueError(
            f"The kinematics type: {kinematics_type} is not yet implemented!"
        )

    return translation_deviations, rotation_deviations, number_of_actuators


def rigid_body_deviations(
    kinematics_config: h5py.File,
    log: logging.Logger,
    heliostat_name: str | None = None,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Load kinematics deviations for a rigid body kinematics from an HDF5 scenario file.

    Parameters
    ----------
    kinematics_config : h5py.File
        The opened scenario HDF5 file containing the information.
    log : logging.Logger
        The logger for the scenario loader.
    heliostat_name : str | None
        The heliostat name, only needed for individual heliostats, not prototypes (default is None).
    device : torch.device | None
        The device on which to perform computations or load tensors and models (default is None).
        If None, ``ARTIST`` will automatically select the most appropriate
        device (CUDA or CPU) based on availability and OS.

    Returns
    -------
    torch.Tensor
        Translation deviation parameters for the kinematics.
        Shape is ``[9]``.
    torch.Tensor
        Rotation deviation parameters for the kinematics.
        Shape is ``[4]``.
    """
    device = get_device(device=device)

    translation_deviations = torch.zeros(
        constants.rigid_body_number_of_translation_deviation_parameters,
        dtype=torch.float,
        device=device,
    )

    rotation_deviations = torch.zeros(
        constants.rigid_body_number_of_rotation_deviation_parameters,
        dtype=torch.float,
        device=device,
    )

    first_joint_translation_e = kinematics_config.get(
        f"{constants.kinematics_deviations}/{constants.first_joint_translation_e}"
    )
    first_joint_translation_n = kinematics_config.get(
        f"{constants.kinematics_deviations}/{constants.first_joint_translation_n}"
    )
    first_joint_translation_u = kinematics_config.get(
        f"{constants.kinematics_deviations}/{constants.first_joint_translation_u}"
    )
    first_joint_tilt_n = kinematics_config.get(
        f"{constants.kinematics_deviations}/{constants.first_joint_tilt_n}"
    )
    first_joint_tilt_u = kinematics_config.get(
        f"{constants.kinematics_deviations}/{constants.first_joint_tilt_u}"
    )
    second_joint_translation_e = kinematics_config.get(
        f"{constants.kinematics_deviations}/{constants.second_joint_translation_e}"
    )
    second_joint_translation_n = kinematics_config.get(
        f"{constants.kinematics_deviations}/{constants.second_joint_translation_n}"
    )
    second_joint_translation_u = kinematics_config.get(
        f"{constants.kinematics_deviations}/{constants.second_joint_translation_u}"
    )
    second_joint_tilt_e = kinematics_config.get(
        f"{constants.kinematics_deviations}/{constants.second_joint_tilt_e}"
    )
    second_joint_tilt_n = kinematics_config.get(
        f"{constants.kinematics_deviations}/{constants.second_joint_tilt_n}"
    )
    concentrator_translation_e = kinematics_config.get(
        f"{constants.kinematics_deviations}/{constants.concentrator_translation_e}"
    )
    concentrator_translation_n = kinematics_config.get(
        f"{constants.kinematics_deviations}/{constants.concentrator_translation_n}"
    )
    concentrator_translation_u = kinematics_config.get(
        f"{constants.kinematics_deviations}/{constants.concentrator_translation_u}"
    )

    rank = (
        torch.distributed.get_rank()
        if torch.distributed.is_available() and torch.distributed.is_initialized()
        else 0
    )

    if first_joint_translation_e is None and rank == 0:
        log.warning(
            f"No individual kinematics {constants.first_joint_translation_e} for {heliostat_name} set. "
            f"Using default values!"
        )
    if first_joint_translation_n is None and rank == 0:
        log.warning(
            f"No individual kinematics {constants.first_joint_translation_n} for {heliostat_name} set. "
            f"Using default values!"
        )
    if first_joint_translation_u is None and rank == 0:
        log.warning(
            f"No individual kinematics {constants.first_joint_translation_u} for {heliostat_name} set. "
            f"Using default values!"
        )
    if first_joint_tilt_n is None and rank == 0:
        log.warning(
            f"No individual kinematics {constants.first_joint_tilt_n} for {heliostat_name} set. "
            f"Using default values!"
        )
    if first_joint_tilt_u is None and rank == 0:
        log.warning(
            f"No individual kinematics {constants.first_joint_tilt_u} for {heliostat_name} set. "
            f"Using default values!"
        )
    if second_joint_translation_e is None and rank == 0:
        log.warning(
            f"No individual kinematics {constants.second_joint_translation_e} for {heliostat_name} set. "
            f"Using default values!"
        )
    if second_joint_translation_n is None and rank == 0:
        log.warning(
            f"No individual kinematics {constants.second_joint_translation_n} for {heliostat_name} set. "
            f"Using default values!"
        )
    if second_joint_translation_u is None and rank == 0:
        log.warning(
            f"No individual kinematics {constants.second_joint_translation_u} for {heliostat_name} set. "
            f"Using default values!"
        )
    if second_joint_tilt_e is None and rank == 0:
        log.warning(
            f"No individual kinematics {constants.second_joint_tilt_e} for {heliostat_name} set. "
            f"Using default values!"
        )
    if second_joint_tilt_n is None and rank == 0:
        log.warning(
            f"No individual kinematics {constants.second_joint_tilt_n} for {heliostat_name} set. "
            f"Using default values!"
        )
    if concentrator_translation_e is None and rank == 0:
        log.warning(
            f"No individual kinematics {constants.concentrator_translation_e} for {heliostat_name} set. "
            f"Using default values!"
        )
    if concentrator_translation_n is None and rank == 0:
        log.warning(
            f"No individual kinematics {constants.concentrator_translation_n} for {heliostat_name} set. "
            f"Using default values!"
        )
    if concentrator_translation_u is None and rank == 0:
        log.warning(
            f"No individual kinematics {constants.concentrator_translation_u} for {heliostat_name} set. "
            f"Using default values!"
        )

    translation_deviations[indices.first_joint_translation_e] = (
        torch.tensor(first_joint_translation_e[()], dtype=torch.float, device=device)
        if first_joint_translation_e
        else torch.tensor(0.0, dtype=torch.float, device=device)
    )
    translation_deviations[indices.first_joint_translation_n] = (
        torch.tensor(first_joint_translation_n[()], dtype=torch.float, device=device)
        if first_joint_translation_n
        else torch.tensor(0.0, dtype=torch.float, device=device)
    )
    translation_deviations[indices.first_joint_translation_u] = (
        torch.tensor(first_joint_translation_u[()], dtype=torch.float, device=device)
        if first_joint_translation_u
        else torch.tensor(0.0, dtype=torch.float, device=device)
    )
    translation_deviations[indices.second_joint_translation_e] = (
        torch.tensor(second_joint_translation_e[()], dtype=torch.float, device=device)
        if second_joint_translation_e
        else torch.tensor(0.0, dtype=torch.float, device=device)
    )
    translation_deviations[indices.second_joint_translation_n] = (
        torch.tensor(second_joint_translation_n[()], dtype=torch.float, device=device)
        if second_joint_translation_n
        else torch.tensor(0.0, dtype=torch.float, device=device)
    )
    translation_deviations[indices.second_joint_translation_u] = (
        torch.tensor(second_joint_translation_u[()], dtype=torch.float, device=device)
        if second_joint_translation_u
        else torch.tensor(0.0, dtype=torch.float, device=device)
    )
    translation_deviations[indices.concentrator_translation_e] = (
        torch.tensor(concentrator_translation_e[()], dtype=torch.float, device=device)
        if concentrator_translation_e
        else torch.tensor(0.0, dtype=torch.float, device=device)
    )
    translation_deviations[indices.concentrator_translation_n] = (
        torch.tensor(concentrator_translation_n[()], dtype=torch.float, device=device)
        if concentrator_translation_n
        else torch.tensor(0.0, dtype=torch.float, device=device)
    )
    translation_deviations[indices.concentrator_translation_u] = (
        torch.tensor(concentrator_translation_u[()], dtype=torch.float, device=device)
        if concentrator_translation_u
        else torch.tensor(0.0, dtype=torch.float, device=device)
    )

    rotation_deviations[indices.first_joint_tilt_n] = (
        torch.tensor(first_joint_tilt_n[()], dtype=torch.float, device=device)
        if first_joint_tilt_n
        else torch.tensor(0.0, dtype=torch.float, device=device)
    )
    rotation_deviations[indices.first_joint_tilt_u] = (
        torch.tensor(first_joint_tilt_u[()], dtype=torch.float, device=device)
        if first_joint_tilt_u
        else torch.tensor(0.0, dtype=torch.float, device=device)
    )
    rotation_deviations[indices.second_joint_tilt_e] = (
        torch.tensor(second_joint_tilt_e[()], dtype=torch.float, device=device)
        if second_joint_tilt_e
        else torch.tensor(0.0, dtype=torch.float, device=device)
    )
    rotation_deviations[indices.second_joint_tilt_n] = (
        torch.tensor(second_joint_tilt_n[()], dtype=torch.float, device=device)
        if second_joint_tilt_n
        else torch.tensor(0.0, dtype=torch.float, device=device)
    )

    return translation_deviations, rotation_deviations


def actuator_parameters(
    prototype: bool,
    scenario_file: h5py.File,
    actuator_type: str,
    number_of_actuators: int,
    log: logging.Logger,
    heliostat_name: str | None = None,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Load actuator parameters from an HDF5 scenario file.

    Parameters
    ----------
    prototype : bool
        Whether prototype or individual actuator parameters should be loaded.
    scenario_file : h5py.File
        The opened scenario HDF5 file containing the information.
    actuator_type : str
        The actuator type.
    number_of_actuators : int
        The number of actuators.
    log : logging.Logger
        The logger for the scenario loader.
    heliostat_name : str | None
        The heliostat name, only needed for individual heliostats, not prototypes (default is None).
    device : torch.device | None
        The device on which to perform computations or load tensors and models (default is None).
        If None, ``ARTIST`` will automatically select the most appropriate
        device (CUDA or CPU) based on availability and OS.

    Raises
    ------
    ValueError
        If the actuator type in the scenario file is unknown.

    Returns
    -------
    torch.Tensor
        Non-optimizable actuator parameters for each actuator in the file.
    torch.Tensor
        Optimizable actuator parameters for each actuator in the file.
    """
    device = get_device(device=device)

    if prototype:
        actuator_config = scenario_file[constants.prototype_key][
            constants.actuators_prototype_key
        ]
    else:
        actuator_config = scenario_file[constants.heliostat_actuator_key]

    if actuator_type == constants.linear_actuator_key:
        actuator_parameters_non_optimizable, actuator_parameters_optimizable = (
            linear_actuators(
                actuator_config=actuator_config,
                number_of_actuators=number_of_actuators,
                log=log,
                heliostat_name=heliostat_name,
                device=device,
            )
        )
    elif actuator_type == constants.ideal_actuator_key:
        actuator_parameters_non_optimizable, actuator_parameters_optimizable = (
            ideal_actuators(
                actuator_config=actuator_config,
                number_of_actuators=number_of_actuators,
                device=device,
            )
        )
    else:
        raise ValueError(f"The actuator type: {actuator_type} is not yet implemented!")

    return actuator_parameters_non_optimizable, actuator_parameters_optimizable


def linear_actuators(
    actuator_config: h5py.File,
    number_of_actuators: int,
    log: logging.Logger,
    heliostat_name: str | None = None,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Load actuator parameters for linear actuators from an HDF5 scenario file.

    Parameters
    ----------
    actuator_config : h5py.File
        The opened scenario HDF5 file containing the information.
    number_of_actuators : int
        The number of actuators used for a specific kinematics.
    log : logging.Logger
        The logger for the scenario loader.
    heliostat_name : str | None
        The heliostat name, only needed for individual heliostats, not prototypes (default is None).
    device : torch.device | None
        The device on which to perform computations or load tensors and models (default is None).
        If None, ``ARTIST`` will automatically select the most appropriate
        device (CUDA or CPU) based on availability and OS.

    Raises
    ------
    ValueError
        If the file contains the wrong number of actuators for a heliostat with a specific kinematics type.

    Returns
    -------
    torch.Tensor
        Non-optimizable actuator parameters for each actuator in the file.
    torch.Tensor
        Optimizable actuator parameters for each actuator in the file.
    """
    device = get_device(device=device)

    if len(actuator_config.keys()) != number_of_actuators:
        raise ValueError(
            f"This scenario file contains the wrong amount of actuators for this heliostat and its kinematics type."
            f" Expected {number_of_actuators} actuators, found {len(actuator_config.keys())} actuator(s)."
        )

    actuator_parameters_non_optimizable = torch.zeros(
        (7, number_of_actuators),
        device=device,
    )
    actuator_parameters_optimizable = torch.zeros(
        (2, number_of_actuators),
        device=device,
    )

    for index, actuator in enumerate(actuator_config.keys()):
        clockwise_axis_movement = bool(
            actuator_config[actuator][constants.actuator_clockwise_axis_movement][()]
        )
        minimum_motor_position = float(
            actuator_config[actuator][constants.actuator_min_max_motor_positions][()][
                indices.data_actuator_min_motor_position
            ]
        )
        maximum_motor_position = float(
            actuator_config[actuator][constants.actuator_min_max_motor_positions][()][
                indices.data_actuator_max_motor_position
            ]
        )
        increment = actuator_config.get(
            f"{actuator}/"
            f"{constants.actuator_parameters_key}/"
            f"{constants.actuator_increment}"
        )
        initial_stroke_length = actuator_config.get(
            f"{actuator}/"
            f"{constants.actuator_parameters_key}/"
            f"{constants.actuator_initial_stroke_length}"
        )
        offset = actuator_config.get(
            f"{actuator}/"
            f"{constants.actuator_parameters_key}/"
            f"{constants.actuator_offset}"
        )
        pivot_radius = actuator_config.get(
            f"{actuator}/"
            f"{constants.actuator_parameters_key}/"
            f"{constants.actuator_pivot_radius}"
        )
        initial_angle = actuator_config.get(
            f"{actuator}/"
            f"{constants.actuator_parameters_key}/"
            f"{constants.actuator_initial_angle}"
        )

        rank = (
            torch.distributed.get_rank()
            if torch.distributed.is_available() and torch.distributed.is_initialized()
            else 0
        )

        if increment is None and rank == 0:
            log.warning(
                f"No individual {constants.actuator_increment} set for {actuator}. Using default values!"
            )
        if initial_stroke_length is None and rank == 0:
            log.warning(
                f"No individual {constants.actuator_initial_stroke_length} set for {actuator} on "
                f"{heliostat_name}. "
                f"Using default values!"
            )
        if offset is None and rank == 0:
            log.warning(
                f"No individual {constants.actuator_offset} set for {actuator} on "
                f"{heliostat_name}. Using default values!"
            )
        if pivot_radius is None and rank == 0:
            log.warning(
                f"No individual {constants.actuator_pivot_radius} set for {actuator} on "
                f"{heliostat_name}. Using default values!"
            )
        if initial_angle is None and rank == 0:
            log.warning(
                f"No individual {constants.actuator_initial_angle} set for {actuator} on "
                f"{heliostat_name}. Using default values!"
            )

        actuator_parameters_non_optimizable[indices.actuator_type, index] = (
            constants.linear_actuator_int
        )

        actuator_parameters_non_optimizable[
            indices.actuator_clockwise_movement, index
        ] = 0 if not clockwise_axis_movement else 1

        actuator_parameters_non_optimizable[
            indices.actuator_min_motor_position, index
        ] = minimum_motor_position
        actuator_parameters_non_optimizable[
            indices.actuator_max_motor_position, index
        ] = maximum_motor_position

        actuator_parameters_non_optimizable[indices.actuator_increment, index] = (
            torch.tensor(increment[()], dtype=torch.float, device=device)
            if increment
            else torch.tensor(0.0, dtype=torch.float, device=device)
        )
        actuator_parameters_non_optimizable[indices.actuator_offset, index] = (
            torch.tensor(offset[()], dtype=torch.float, device=device)
            if offset
            else torch.tensor(0.0, dtype=torch.float, device=device)
        )
        actuator_parameters_non_optimizable[indices.actuator_pivot_radius, index] = (
            torch.tensor(pivot_radius[()], dtype=torch.float, device=device)
            if pivot_radius
            else torch.tensor(0.0, dtype=torch.float, device=device)
        )
        actuator_parameters_optimizable[indices.actuator_initial_angle, index] = (
            torch.tensor(initial_angle[()], dtype=torch.float, device=device)
            if initial_angle
            else torch.tensor(0.0, dtype=torch.float, device=device)
        )
        actuator_parameters_optimizable[
            indices.actuator_initial_stroke_length, index
        ] = (
            torch.tensor(initial_stroke_length[()], dtype=torch.float, device=device)
            if initial_stroke_length
            else torch.tensor(0.0, dtype=torch.float, device=device)
        )

    # For all linear actuators in the rigid body kinematics:
    # Adapt the initial angle of actuator number one according to the initial surface orientation.
    # - ARTIST always expects heliostats to be initially oriented to the south -> artist_standard_orientation = [0.0, -1.0, 0.0] (in ENU).
    # - The first actuator rotates along the east-axis.
    # - The "initial angle" of the actuator is a relative angle: it defines the actuator's initial angle relative to the physical geometry of the surface.
    # - Surfaces in ARTIST are always provided oriented upwards ([0, 0, 1]), even if the initial orientation in a database deviates.
    #       -> The surface points and normals are always sampled from a model (converted NURBS from deflectometry or ideal NURBS) that lays
    #          flat on the ground, i.e., the surface normals are always pointing upwards [0.0, 0.0, 1.0].
    # - The final orientation needs to be computed correctly from the surface orientation and the relative actuator initial angle.
    # - To ensure final orientations remain consistent, first the rotation from the standard orientation (ARTIST: south) to the actual surface
    #   orientation is computed (rotation from south (ARTIST) to up (surfaces)). This rotation is projected along the
    #   rotation axis of the first actuator (east-axis) and added to the initial angle. This compensates for the different orientations of the sampled
    #   surfaces and the relative turning axis of the first actuator.
    surface_orientation = torch.tensor([0.0, 0.0, 1.0, 0.0], device=device)
    artist_standard_orientation = torch.tensor([0.0, -1.0, 0.0, 0.0], device=device)
    axis, angle = rotations.rotation_angle_and_axis(
        from_orientation=artist_standard_orientation,
        to_orientation=surface_orientation,
        device=device,
    )
    delta_angle = axis[indices.e] * angle

    actuator_parameters_optimizable[
        indices.actuator_initial_angle, indices.actuator_one_index
    ] += delta_angle

    return actuator_parameters_non_optimizable, actuator_parameters_optimizable


def ideal_actuators(
    actuator_config: h5py.File,
    number_of_actuators: int,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Load actuator parameters for ideal actuators from an HDF5 scenario file.

    Parameters
    ----------
    actuator_config : h5py.File
        The opened scenario HDF5 file containing the information.
    number_of_actuators : int
        The number of actuators used for a specific kinematics.
    device : torch.device | None
        The device on which to perform computations or load tensors and models (default is None).
        If None, ``ARTIST`` will automatically select the most appropriate
        device (CUDA or CPU) based on availability and OS.

    Raises
    ------
    ValueError
        If the file contains the wrong number of actuators for a heliostat with a specific kinematics type.

    Returns
    -------
    torch.Tensor
        Non-optimizable actuator parameters for each actuator in the file.
    torch.Tensor
        Optimizable actuator parameters for each actuator in the file.
    """
    device = get_device(device=device)

    if len(actuator_config.keys()) != number_of_actuators:
        raise ValueError(
            f"This scenario file contains the wrong amount of actuators for this heliostat and its kinematics type."
            f" Expected {number_of_actuators} actuators, found {len(actuator_config.keys())} actuator(s)."
        )

    actuator_parameters_non_optimizable = torch.zeros(
        (4, number_of_actuators),
        device=device,
    )
    actuator_parameters_optimizable = torch.tensor([], device=device)

    for index, actuator in enumerate(actuator_config.keys()):
        clockwise_axis_movement = bool(
            actuator_config[actuator][constants.actuator_clockwise_axis_movement][()]
        )

        minimum_motor_position = float(
            actuator_config[actuator][constants.actuator_min_max_motor_positions][()][
                indices.data_actuator_min_motor_position
            ]
        )
        maximum_motor_position = float(
            actuator_config[actuator][constants.actuator_min_max_motor_positions][()][
                indices.data_actuator_max_motor_position
            ]
        )

        actuator_parameters_non_optimizable[indices.actuator_type, index] = (
            constants.ideal_actuator_int
        )

        actuator_parameters_non_optimizable[
            indices.actuator_clockwise_movement, index
        ] = 0 if not clockwise_axis_movement else 1

        actuator_parameters_non_optimizable[
            indices.actuator_min_motor_position, index
        ] = minimum_motor_position
        actuator_parameters_non_optimizable[
            indices.actuator_max_motor_position, index
        ] = maximum_motor_position

    return actuator_parameters_non_optimizable, actuator_parameters_optimizable
