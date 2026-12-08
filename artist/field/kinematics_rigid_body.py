import logging

import torch

from artist.field.actuators import Actuators
from artist.field.kinematics import Kinematics
from artist.geometry import coordinates, rotations, transforms
from artist.util import constants, indices, type_registry
from artist.util.env import get_device

log = logging.getLogger(__name__)
"""A logger for the rigid body kinematics."""


class RigidBody(Kinematics):
    """
    Implement a rigid body kinematics model.

    Attributes
    ----------
    number_of_heliostats : int
        The number of total heliostats using this rigid body kinematics.
    heliostat_positions : torch.Tensor
        The positions of all heliostats.
        Shape is ``[number_of_heliostats, 4]``.
    initial_orientations : torch.Tensor
        The facing directions of the heliostat mounts in the world frame, i.e., the mirror normals in the reference
        pose (all joint angles zero). Only the horizontal part is used, it defines the mounting rotation.
        Shape is ``[number_of_heliostats, 4]``.
    translation_deviation_parameters : torch.Tensor
        Kinematics translation deviation parameters, given in the heliostat-local frame.
        Shape is ``[number_of_heliostats, 9]``.
    rotation_deviation_parameters : torch.Tensor
        Kinematics rotation deviation parameters, given in the heliostat-local frame.
        Shape is ``[number_of_heliostats, 4]``.
    number_of_active_heliostats : int
        The number of active heliostats.
    active_heliostat_positions : torch.Tensor
        The positions of all active heliostats.
        Shape is ``[number_of_active_heliostats, 4]``.
    active_initial_orientations : torch.Tensor
        The facing directions of the mounts of all active heliostats in the world frame.
        Shape is ``[number_of_active_heliostats, 4]``.
    active_translation_deviation_parameters : torch.Tensor
        Kinematics translation deviation parameters of all active heliostats.
        Shape is ``[number_of_active_heliostats, 9]``.
    active_rotation_deviation_parameters : torch.Tensor
        Kinematics rotation deviation parameters of all active heliostats.
        Shape is ``[number_of_active_heliostats, 4]``.
    active_motor_positions : torch.Tensor
        The motor positions of active heliostats.
        Shape is ``[number_of_active_heliostats, 2]``.
    actuators : Actuators
        The actuators used in the kinematics.
    reference_normal : torch.Tensor
        The mirror normal in the reference pose, given in the heliostat-local frame: south (0, -1, 0, 0)
        in homogeneous ENU.
        Shape is ``[4]``.
    surface_to_reference_rotation : torch.Tensor
        Constant rotation that turns the flat sampled surface (normals pointing up) into the reference pose of the
        kinematics (normals pointing along ``reference_normal``). Identical for all heliostats.
        Shape is ``[1, 4, 4]``.
    homogeneous_origin : torch.Tensor
        Origin point in 4x4 homogeneous transform matrices.
        Shape is ``[4]``.

    Methods
    -------
    incident_ray_directions_to_orientations()
        Compute orientation matrices given incident ray directions.
    motor_positions_to_orientations()
        Compute orientation matrices given the motor positions.

    See Also
    --------
    :class:`Kinematics` : Reference to the parent class.
    """

    def __init__(
        self,
        number_of_heliostats: int,
        heliostat_positions: torch.Tensor,
        initial_orientations: torch.Tensor,
        translation_deviation_parameters: torch.Tensor,
        rotation_deviation_parameters: torch.Tensor,
        actuator_parameters_non_optimizable: torch.Tensor,
        actuator_parameters_optimizable: torch.Tensor = torch.tensor([]),
        device: torch.device | None = None,
    ) -> None:
        """
        Initialize a rigid body kinematics.

        The rigid body kinematics determines transformation matrices that are applied to the heliostat surfaces in order to
        align them. The heliostats then reflect the incoming light according to the provided aim points. The rigid body
        kinematics works for heliostats equipped with two actuators that turn the heliostat surfaces.
        Furthermore, the initial orientations (mounting directions) and deviation parameters determine the specific
        behavior of the kinematics.

        Two coordinate frames are used, both in east-north-up (ENU) coordinates:

        - The world frame is the frame of the heliostat field (positions, aim points, incident ray directions).
        - The heliostat-local frame is attached to the mount of each heliostat. Its origin is the heliostat position,
          its up axis is the world up axis, and it is rotated about the up axis so that its south direction points
          along the horizontal part of the heliostat's initial orientation. The kinematics model (joint axes, reference
          normal, deviation parameters) is formulated in this frame. For a heliostat with initial orientation
          (0, -1, 0), the heliostat-local frame and the world frame only differ by the translation to the heliostat position.

        A surface point given on the flat sampled surface is transformed into the world frame by the chain

            M = T(position) @ R_mount @ J_1(θ1) @ J_2(θ2) @ T(concentrator) @ R_surface_to_reference

        where, read from right to left,

        - R_surface_to_reference (``surface_to_reference_rotation``) turns the flat surface (normals up) into the
          reference pose (normals along ``reference_normal``, i.e., south in the heliostat-local frame),
        - T(concentrator) is the concentrator translation deviation,
        - J_2(θ2) = R_e(τ2e) @ R_n(τ2n) @ T(second joint deviations) @ R_u(θ2) is the second joint,
        - J_1(θ1) = R_n(τ1n) @ R_u(τ1u) @ T(first joint deviations) @ R_e(θ1) is the first joint,
        - R_mount (``_mounting_rotations``) rotates the heliostat-local frame about the up axis into the world frame,
        - T(position) translates to the heliostat position in the world frame.

        The inverse kinematics first rotates the desired normal from the world frame into the heliostat-local frame
        with R_mount^T and then solves for θ1 and θ2 there.

        The kinematics deviations are split into translation and rotation parameters. There are three translation parameters
        for each joint and for the concentrator. One translation deviation in the east, north and up direction respectively.
        For joint one and two there are also rotation deviations. For joint one in the north and up direction and for joint
        two in the east and north direction. All deviations are given in the heliostat-local frame, so they rotate together
        with the mount.

        Parameters
        ----------
        number_of_heliostats : int
            The number of heliostats using this rigid body kinematics.
        heliostat_positions : torch.Tensor
            The positions of all heliostats in the world frame.
            Shape is ``[number_of_heliostats, 4]``.
        initial_orientations : torch.Tensor
            The facing directions of the heliostat mounts in the world frame, i.e., the mirror normals in the reference
            pose (all joint angles zero). Only the horizontal part is used; it must be non-zero.
            Shape is ``[number_of_heliostats, 4]``.
        translation_deviation_parameters : torch.Tensor
            Kinematics translation deviation parameters, given in the heliostat-local frame.
            Shape is ``[number_of_heliostats, 9]``.
        rotation_deviation_parameters : torch.Tensor
            Kinematics rotation deviation parameters, given in the heliostat-local frame.
            Shape is ``[number_of_heliostats, 4]``.
        actuator_parameters_non_optimizable : torch.Tensor
            The non-optimizable actuator parameters.
            Shape is ``[number_of_heliostats, 7, 2]`` for linear actuators
            or ``[number_of_heliostats, 4, 2]`` for ideal actuators.
        actuator_parameters_optimizable : torch.Tensor
            The optimizable actuator parameters.
            Shape is ``[number_of_heliostats, 2, 2]`` for linear actuators
            or ``[]`` for ideal actuators (default is ``torch.tensor([])``).
        device : torch.device | None
            The device on which to perform computations or load tensors and models (default is None).
            If None, ``ARTIST`` will automatically select the most appropriate
            device (CUDA or CPU) based on availability and OS.
        """
        super().__init__()

        device = get_device(device=device)

        self.number_of_heliostats = number_of_heliostats
        self.heliostat_positions = heliostat_positions
        self.initial_orientations = initial_orientations
        self.motor_positions = torch.zeros(
            (
                number_of_heliostats,
                indices.rigid_body_motor_position_dimension,
            ),
            device=device,
        )

        self.translation_deviation_parameters = translation_deviation_parameters
        self.rotation_deviation_parameters = rotation_deviation_parameters

        self.number_of_active_heliostats = 0
        self.active_heliostat_positions = torch.empty_like(
            heliostat_positions, device=device
        )
        self.active_initial_orientations = torch.empty_like(
            initial_orientations, device=device
        )
        self.active_translation_deviation_parameters = torch.empty_like(
            translation_deviation_parameters, device=device
        )
        self.active_rotation_deviation_parameters = torch.empty_like(
            rotation_deviation_parameters, device=device
        )
        self.active_motor_positions = torch.empty_like(
            self.motor_positions, device=device
        )

        self.actuators: Actuators = type_registry.actuator_type_mapping[
            actuator_parameters_non_optimizable[
                0, indices.actuator_type, indices.actuator_one_index
            ].item()
        ](
            non_optimizable_parameters=actuator_parameters_non_optimizable,
            optimizable_parameters=actuator_parameters_optimizable.to(device),
            device=device,
        )

        # The surface points and normals are always sampled from a model (converted NURBS from deflectometry or ideal NURBS) that lays
        # flat on the ground, i.e., the surface normals are pointing upwards [0.0, 0.0, 1.0]. The kinematics model below is formulated
        # in a heliostat-local frame in which the mirror normal in the reference pose points south (0, -1, 0). The flat surface is
        # therefore first rotated into this local reference pose. This offset is the same for every heliostat.
        self.reference_normal = torch.tensor([0.0, -1.0, 0.0, 0.0], device=device)
        sampled_surface_orientation = torch.tensor(
            [[0.0, 0.0, 1.0, 0.0]], device=device
        )
        east_angles, north_angles, up_angles = rotations.decompose_rotations(
            initial_vector=sampled_surface_orientation,
            target_vector=self.reference_normal[None],
        )
        self.surface_to_reference_rotation = (
            transforms.rotate_e(e=east_angles, device=device)
            @ transforms.rotate_n(n=north_angles, device=device)
            @ transforms.rotate_u(u=up_angles, device=device)
        )

        self.homogeneous_origin = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device)

        # Heliostats whose initial orientation is not south are modeled as heliostats whose whole mount (both joint axes,
        # the reference normal and the deviation parameters) is rotated about the up axis, so that the south direction of
        # the heliostat-local frame points along the horizontal part of the initial orientation. A heliostat with initial
        # orientation (0, -1, 0) gets the identity, i.e., the behavior for the existing north field is unchanged.
        horizontal_norm = torch.linalg.norm(
            initial_orientations[:, [indices.e, indices.n]], dim=-1
        )
        if torch.any(horizontal_norm < 1e-6):
            raise ValueError(
                "Initial orientations need a non-zero horizontal (east/north) component to define the mounting rotation."
            )

    @staticmethod
    def _mounting_rotations(
        initial_orientations: torch.Tensor, epsilon: float = 1e-8
    ) -> torch.Tensor:
        """
        Compute the mounting rotations from the heliostat-local frame into the world frame.

        The mounting rotation is a rotation about the up axis that maps the south direction of the heliostat-local
        frame onto the horizontal part of the initial orientation. Only the horizontal (east, north) part of the
        initial orientations is used.

        Parameters
        ----------
        initial_orientations : torch.Tensor
            The facing directions of the heliostat mounts in the world frame.
            Shape is ``[number_of_heliostats, 4]``.
        epsilon : float
            Small value to avoid divisions by zero (default is 1e-8).

        Returns
        -------
        torch.Tensor
            The mounting rotations as homogeneous matrices.
            Shape is ``[number_of_heliostats, 4, 4]``.
        """
        horizontal = torch.nn.functional.normalize(
            initial_orientations[:, [indices.e, indices.n]], p=2, dim=-1, eps=epsilon
        )
        d_e = horizontal[:, 0]
        d_n = horizontal[:, 1]
        zeros = torch.zeros_like(d_e)
        ones = torch.ones_like(d_e)
        return torch.stack(
            [
                torch.stack([-d_n, -d_e, zeros, zeros], dim=-1),
                torch.stack([d_e, -d_n, zeros, zeros], dim=-1),
                torch.stack([zeros, zeros, ones, zeros], dim=-1),
                torch.stack([zeros, zeros, zeros, ones], dim=-1),
            ],
            dim=-2,
        )

    def _compute_orientations_from_motor_positions(
        self,
        motor_positions: torch.Tensor,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """
        Compute orientation matrices from given motor positions without the surface-to-reference rotation.

        This is the forward kinematics. The returned matrices map from the reference pose in the heliostat-local
        frame into the world frame, i.e., ``T(position) @ R_mount @ J_1(θ1) @ J_2(θ2) @ T(concentrator)``.

        Parameters
        ----------
        motor_positions : torch.Tensor
            The motor positions.
            Shape is ``[number_of_active_heliostats, 2]``.
        device : torch.device | None
            The device on which to perform computations or load tensors and models (default is None).
            If None, ``ARTIST`` will automatically select the most appropriate
            device (CUDA or CPU) based on availability and OS.

        Returns
        -------
        torch.Tensor
            The orientation matrices.
            Shape is ``[number_of_active_heliostats, 4, 4]``.
        """
        device = get_device(device=device)

        joint_angles = self.actuators.motor_positions_to_angles(
            motor_positions=motor_positions,
            device=device,
        )

        # Base transforms from the heliostat-local frame into the world frame: translation to the heliostat
        # position and mounting rotation (rotates the whole kinematic chain about the up axis).
        base_transforms = transforms.translate_enu(
            e=self.active_heliostat_positions[:, indices.e],
            n=self.active_heliostat_positions[:, indices.n],
            u=self.active_heliostat_positions[:, indices.u],
            device=device,
        ) @ self._mounting_rotations(self.active_initial_orientations)

        joint_rotations = torch.zeros(
            (
                self.number_of_active_heliostats,
                constants.rigid_body_number_of_actuators,
                4,
                4,
            ),
            device=device,
        )

        joint_rotations[:, indices.first_joint_index] = (
            transforms.rotate_n(
                n=self.active_rotation_deviation_parameters[
                    :, indices.first_joint_tilt_n
                ],
                device=device,
            )
            @ transforms.rotate_u(
                u=self.active_rotation_deviation_parameters[
                    :, indices.first_joint_tilt_u
                ],
                device=device,
            )
            @ transforms.translate_enu(
                e=self.active_translation_deviation_parameters[
                    :, indices.first_joint_translation_e
                ],
                n=self.active_translation_deviation_parameters[
                    :, indices.first_joint_translation_n
                ],
                u=self.active_translation_deviation_parameters[
                    :, indices.first_joint_translation_u
                ],
                device=device,
            )
            @ transforms.rotate_e(
                e=joint_angles[:, indices.joint_angles_e], device=device
            )
        )
        joint_rotations[:, indices.second_joint_index] = (
            transforms.rotate_e(
                e=self.active_rotation_deviation_parameters[
                    :, indices.second_joint_tilt_e
                ],
                device=device,
            )
            @ transforms.rotate_n(
                n=self.active_rotation_deviation_parameters[
                    :, indices.second_joint_tilt_n
                ],
                device=device,
            )
            @ transforms.translate_enu(
                e=self.active_translation_deviation_parameters[
                    :, indices.second_joint_translation_e
                ],
                n=self.active_translation_deviation_parameters[
                    :, indices.second_joint_translation_n
                ],
                u=self.active_translation_deviation_parameters[
                    :, indices.second_joint_translation_u
                ],
                device=device,
            )
            @ transforms.rotate_u(
                u=joint_angles[:, indices.joint_angles_u], device=device
            )
        )

        orientations = (
            base_transforms
            @ joint_rotations[:, indices.first_joint_index]
            @ joint_rotations[:, indices.second_joint_index]
            @ transforms.translate_enu(
                e=self.active_translation_deviation_parameters[
                    :, indices.concentrator_translation_e
                ],
                n=self.active_translation_deviation_parameters[
                    :, indices.concentrator_translation_n
                ],
                u=self.active_translation_deviation_parameters[
                    :, indices.concentrator_translation_u
                ],
                device=device,
            )
        )

        return orientations

    def _compute_motor_positions_from_normal(
        self,
        normals: torch.Tensor,
        epsilon: float = 1e-8,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """
        Compute the motor positions from a normal vector.

        This is the inverse kinematics. First the joint angles are computed from the desired normal vector.
        Then the motor positions are computed from the joint angles.
        The inverse kinematics produces two solutions, the valid solution is chosen according to resulting
        motor positions which must lie within the minimum and maximum allowed motor positions defined in
        the actuator parameters.

        Parameters
        ----------
        normals : torch.Tensor
            Concentrator normals.
            Shape is ``[number_of_active_heliostats, 4]``.
        epsilon : float
            Small value to avoid divisions by zero (default is 1e-8).
        device : torch.device | None
            The device on which to perform computations or load tensors and models (default is None).
            If None, ``ARTIST`` will automatically select the most appropriate
            device (CUDA or CPU) based on availability and OS.

        Returns
        -------
        torch.Tensor
            The joint angles.
            Shape is ``[number_of_active_heliostats, 2]``.
        """
        device = get_device(device=device)

        # The forward kinematics model:
        # n = R_n(τ1n) * R_u(τ1u) * R_e(θ1) * R_e(τ2e) * R_n(τ2n) * R_u(θ2) * ref
        # where
        # n                     : normal
        # R                     : rotation matrices
        # τ1n, τ1u, τ2e, τ2n    : rotation_deviations for both axes
        # ref                   : reference normal in the heliostat-local frame (0,-1,0) ENU
        # θ1, θ2                : first_joint_angle, second_joint_angle
        #
        # This is inverted in the following, where
        # θ1 and θ2 are the two unknowns of this inverse problem we want to find out.
        #
        # The model above lives in the heliostat-local frame. The world normal is n_world = R_mount * n with the
        # mounting rotation R_mount, so the desired world normal is first rotated into the heliostat-local frame:
        # n = R_mount^T * n_world.
        normals = (
            self._mounting_rotations(self.active_initial_orientations).transpose(-1, -2)
            @ normals[:, :, None]
        )[:, :, indices.squeeze_index]

        first_rotation_axis_deviations = transforms.rotate_n(
            n=self.active_rotation_deviation_parameters[:, indices.first_joint_tilt_n],
            device=device,
        ) @ transforms.rotate_u(
            u=self.active_rotation_deviation_parameters[:, indices.first_joint_tilt_u],
            device=device,
        )

        second_rotation_axis_deviations = transforms.rotate_e(
            e=self.active_rotation_deviation_parameters[:, indices.second_joint_tilt_e],
            device=device,
        ) @ transforms.rotate_n(
            n=self.active_rotation_deviation_parameters[:, indices.second_joint_tilt_n],
            device=device,
        )

        # Factor out first-actuator rotation deviations:
        # n' := F1^T * n
        # where: F1 = R_n(τ1n) * R_u(τ1u)
        # This transforms the target normal into the intermediate frame where only (θ1, θ2) remain unknown.
        normal_after_first_deviation = (
            first_rotation_axis_deviations.transpose(-1, -2) @ normals[:, :, None]
        )[:, :, indices.squeeze_index]

        # Reduced kinematics after removing first joint rotation deviations:
        # n' = R_e(θ1) * v(θ2),      with v(θ2) := F2 R_u(θ2) * ref
        # where: F2 = R_e(τ2e) * R_n(τ2n).
        # As the first joint rotates around the e-axis, only the n- and u-components change and
        # n'_e = v_e(θ2).
        # Substituting v_e(θ2) back in and considering that the second joint rotates around the u-axis:
        # n'_e = v_e(θ2) = F2_00 * sin(θ2) - F2_01 * cos(θ2) + F2_02 * 0 = A * sin(θ2) + B * cos(θ2)
        # with A := F2_00 and B := - F2_01
        # In the above equation only θ2 is unknown. It is solved by reducing the expression
        # to a phase-shifted sinusoid via n'_e = a * sin(θ2 + φ) with a = sqrt(A^2 + B^2) and φ = atan2(B, A),
        # which results in two possible solutions:
        second_axis_deviation_00 = second_rotation_axis_deviations[
            :, indices.e, indices.e
        ]
        second_axis_deviation_01 = second_rotation_axis_deviations[
            :, indices.e, indices.n
        ]

        denominator = torch.sqrt(
            second_axis_deviation_00**2 + second_axis_deviation_01**2
        )
        phi = torch.atan2(-second_axis_deviation_01, second_axis_deviation_00)

        ratio = torch.clamp(
            (normal_after_first_deviation[:, indices.e] / (denominator + epsilon)),
            -1.0 + epsilon,
            1.0 - epsilon,
        )
        second_joint_angle_1 = torch.arcsin(ratio) - phi
        second_joint_angle_2 = torch.pi - torch.arcsin(ratio) - phi

        # Wrap both solutions into [-pi, pi].
        second_joint_angle_1 = torch.atan2(
            torch.sin(second_joint_angle_1), torch.cos(second_joint_angle_1)
        )
        second_joint_angle_2 = torch.atan2(
            torch.sin(second_joint_angle_2), torch.cos(second_joint_angle_2)
        )

        # As the second joint angle is now known, the first joint angle can be computed using
        # the expression from above: n' = R_e(θ1) * v(θ2)
        v_1 = (
            second_rotation_axis_deviations
            @ transforms.rotate_u(second_joint_angle_1, device=device)
            @ self.reference_normal
        )
        first_joint_angle_1 = torch.atan2(
            v_1[:, indices.n] * normal_after_first_deviation[:, indices.u]
            - v_1[:, indices.u] * normal_after_first_deviation[:, indices.n],
            v_1[:, indices.n] * normal_after_first_deviation[:, indices.n]
            + v_1[:, indices.u] * normal_after_first_deviation[:, indices.u],
        )
        v_2 = (
            second_rotation_axis_deviations
            @ transforms.rotate_u(second_joint_angle_2, device=device)
            @ self.reference_normal
        )
        first_joint_angle_2 = torch.atan2(
            v_2[:, indices.n] * normal_after_first_deviation[:, indices.u]
            - v_2[:, indices.u] * normal_after_first_deviation[:, indices.n],
            v_2[:, indices.n] * normal_after_first_deviation[:, indices.n]
            + v_2[:, indices.u] * normal_after_first_deviation[:, indices.u],
        )

        # Wrap both solutions into [-pi, pi].
        first_joint_angle_1 = torch.atan2(
            torch.sin(first_joint_angle_1), torch.cos(first_joint_angle_1)
        )
        first_joint_angle_2 = torch.atan2(
            torch.sin(first_joint_angle_2), torch.cos(first_joint_angle_2)
        )

        # Determine possible motor positions.
        motor_positions_1 = self.actuators.angles_to_motor_positions(
            angles=torch.stack([first_joint_angle_1, second_joint_angle_1], dim=-1),
            device=device,
        )
        motor_positions_2 = self.actuators.angles_to_motor_positions(
            angles=torch.stack([first_joint_angle_2, second_joint_angle_2], dim=-1),
            device=device,
        )

        min_pos = self.actuators.active_non_optimizable_parameters[
            :, indices.actuator_min_motor_position
        ]
        max_pos = self.actuators.active_non_optimizable_parameters[
            :, indices.actuator_max_motor_position
        ]

        violation_1 = (
            torch.relu(min_pos - motor_positions_1)
            + torch.relu(motor_positions_1 - max_pos)
        ).sum(dim=1)
        violation_2 = (
            torch.relu(min_pos - motor_positions_2)
            + torch.relu(motor_positions_2 - max_pos)
        ).sum(dim=1)

        # Prefer the solution that violates the limits less. If both are equally valid
        # (usually both 0), prefer the non-flipped branch with the smaller second joint angle.
        choose_1 = (violation_1 < violation_2) | (
            (violation_1 == violation_2)
            & (second_joint_angle_1.abs() <= second_joint_angle_2.abs())
        )

        invalid_rows = torch.nonzero(torch.minimum(violation_1, violation_2) > 0)[
            :, indices.squeeze_index
        ]
        if invalid_rows.numel() > 0:
            log.warning(
                f"No motor position combination within limits for active heliostat number(s): "
                f"{invalid_rows.tolist()}. Using the solution closest to the limits."
            )

        motor_positions = torch.where(
            choose_1[:, None], motor_positions_1, motor_positions_2
        )

        return motor_positions

    def motor_positions_to_orientations(
        self, motor_positions: torch.Tensor, device: torch.device | None = None
    ) -> torch.Tensor:
        """
        Compute orientation matrices given the motor positions.

        Parameters
        ----------
        motor_positions : torch.Tensor
            The motor positions.
            Shape is ``[number_of_active_heliostats, 2]``.
        device : torch.device | None
            The device on which to perform computations or load tensors and models (default is None).
            If None, ``ARTIST`` will automatically select the most appropriate
            device (CUDA or CPU) based on availability and OS.

        Returns
        -------
        torch.Tensor
            The orientation matrices.
            Shape is ``[number_of_active_heliostats, 4, 4]``.
        """
        device = get_device(device=device)

        orientations = self._compute_orientations_from_motor_positions(
            motor_positions=motor_positions, device=device
        )

        return orientations @ self.surface_to_reference_rotation

    def incident_ray_directions_to_orientations(
        self,
        incident_ray_directions: torch.Tensor,
        aim_points: torch.Tensor,
        device: torch.device | None = None,
        max_num_iterations: int = 4,
        min_eps: float = 0.0001,
    ) -> torch.Tensor:
        """
        Compute orientation matrices given incident ray directions.

        Parameters
        ----------
        incident_ray_directions : torch.Tensor
            The directions of the incident rays as seen from the heliostats.
            Shape is ``[number_of_active_heliostats, 4]``.
        aim_points : torch.Tensor
            The aim points for the active heliostats.
            Shape is ``[number_of_active_heliostats, 4]``.
        device : torch.device | None
            The device on which to perform computations or load tensors and models (default is None).
            If None, ``ARTIST`` will automatically select the most appropriate
            device (CUDA or CPU) based on availability and OS.
        max_num_iterations : int
            Maximum number of iterations (default is 4).
        min_eps : float
            Convergence criterion (default is 0.0001).

        Returns
        -------
        torch.Tensor
            The orientation matrices.
            Shape is ``[number_of_active_heliostats, 4, 4]``.
        """
        device = get_device(device=device)

        motor_positions = torch.zeros(
            (
                self.number_of_active_heliostats,
                constants.rigid_body_number_of_actuators,
            ),
            device=device,
        )
        last_iteration_loss = None

        # Forward kinematics to get orientation from initial motor positions.
        orientations = self._compute_orientations_from_motor_positions(
            motor_positions=motor_positions,
            device=device,
        )

        for _ in range(max_num_iterations):
            # In the reference pose, the mirror normals point along the reference normal (south in the heliostat-local
            # frame); the orientations map this into the world frame.
            concentrator_normals = orientations @ self.reference_normal
            concentrator_origins = orientations @ self.homogeneous_origin

            # Calculate desired normal from ray direction and aim point.
            desired_reflection_directions = torch.nn.functional.normalize(
                aim_points[:, : indices.slice_fourth_dimension]
                - concentrator_origins[:, : indices.slice_fourth_dimension],
                p=2,
                dim=1,
                eps=1e-8,
            )
            desired_concentrator_normals = torch.nn.functional.normalize(
                -incident_ray_directions[:, : indices.slice_fourth_dimension]
                + desired_reflection_directions,
                p=2,
                dim=1,
                eps=1e-8,
            )
            desired_concentrator_normals = (
                coordinates.convert_3d_directions_to_4d_format(
                    desired_concentrator_normals, device=device
                )
            )
            loss = torch.abs(desired_concentrator_normals - concentrator_normals).mean(
                dim=-1
            )

            # Stop if converged.
            if isinstance(last_iteration_loss, torch.Tensor):
                eps = torch.abs(last_iteration_loss - loss)
                if torch.all(eps <= min_eps):
                    break
            last_iteration_loss = loss

            # Use inverse kinematics to update motor positions given the desired normal vector.
            motor_positions = self._compute_motor_positions_from_normal(
                normals=desired_concentrator_normals, device=device
            )
            # Keep orientations consistent with the latest motor positions (also when the loop
            # ends because max_num_iterations is reached).
            orientations = self._compute_orientations_from_motor_positions(
                motor_positions=motor_positions,
                device=device,
            )

        self.active_motor_positions = motor_positions

        return orientations @ self.surface_to_reference_rotation
