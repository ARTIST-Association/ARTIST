import logging
from typing import Any, cast

import torch
from torch.optim.lr_scheduler import LRScheduler

from artist.field.actuators_ideal import IdealActuators
from artist.field.heliostat_group import HeliostatGroup
from artist.field.tower_target_areas_cylindrical import TowerTargetAreasCylindrical
from artist.field.tower_target_areas_planar import TowerTargetAreasPlanar
from artist.optim import training
from artist.optim.loss import Loss
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer
from artist.scenario.scenario import Scenario
from artist.util import constants, indices, runtime_log, track_runtime
from artist.util.env import DdpSetup, get_device

log = logging.getLogger(__name__)
"""A logger for the aim point optimizer."""


class AimPointOptimizer:
    """
    An optimizer used to find optimal aim points via individual motor positions for the heliostats.

    The optimization loss is defined as the loss between the combined predicted and target
    flux densities. Additionally, there is one constraint that maximizes the flux integral,
    one that maximizes the intercept factor, and one that constrains the local maximum intensity
    (maximum allowed flux density).

    Attributes
    ----------
    ddp_setup : DdpSetup
        Information about the distributed environment, process groups, devices, ranks, world size,
        and heliostat-group-to-ranks mapping.
    scenario : Scenario
        The scenario.
    optimizer_dict : dict[str, Any]
        Parameters for the optimization.
    scheduler_dict : dict[str, Any]
        Parameters for the scheduler.
    constraint_dict : dict[str, Any]
        Parameters for the constraints.
    incident_ray_direction : torch.Tensor
        Incident ray direction during the optimization.
        Shape is ``[4]``.
    target_area_index : int
        Index of the target used for the optimization.
    ground_truth : torch.Tensor
        Desired focal spot or distribution.
        Shape is ``[4]`` or ``[bitmap_resolution_e, bitmap_resolution_u]``.
    dni : float
        Direct normal irradiance in W/m^2.
    bitmap_resolution : torch.Tensor
        Resolution of all bitmaps during reconstruction.
        Shape is ``[2]``.
    bitmap_margin : int
        Number of extra pixels extending the original bitmap (default is 0).
        The original pixels are shifted by this margin, so the target area lies within the inner part of the bitmap.
    epsilon : float
        A small value to avoid division by zero.

    Methods
    -------
    optimize()
        Optimize the motor positions.
    """

    def __init__(
        self,
        ddp_setup: DdpSetup,
        scenario: Scenario,
        optimization_configuration: dict[str, Any],
        incident_ray_direction: torch.Tensor,
        target_area_index: int,
        ground_truth: torch.Tensor,
        dni: float,
        initial_aim_points: torch.Tensor | None = None,
        bitmap_resolution: torch.Tensor = torch.tensor([256, 256]),
        bitmap_margin: int = 0,
        epsilon: float = 1e-12,
        device: torch.device | None = None,
    ) -> None:
        """
        Initialize the aim points optimizer.

        Parameters
        ----------
        ddp_setup : DdpSetup
            Information about the distributed environment, process groups, devices, ranks, world size, and
            heliostat-group-to-ranks mapping.
        scenario : Scenario
            The scenario.
        optimization_configuration : dict[str, Any]
            Parameters for the optimizer, learning rate scheduler, regularizers, and early stopping.
        incident_ray_direction : torch.Tensor
            Incident ray direction during the optimization.
            Shape is ``[4]``.
        target_area_index : int
            Index of the target used for the optimization.
        ground_truth : torch.Tensor
            Desired focal spot or distribution.
            Shape is ``[4]`` or ``[bitmap_resolution_e, bitmap_resolution_u]``.
        dni : float
            Direct normal irradiance in W/m^2.
        bitmap_resolution : torch.Tensor
            Resolution of all bitmaps during optimization (default is ``torch.tensor([256,256])``).
            Shape is ``[2]``.
        bitmap_margin : int
            Number of extra pixels extending the original bitmap (default is 0).
            The original pixels are shifted by this margin, so the target area lies within the
            inner part of the bitmap. This is needed, so that flux leaving the target is
            penalized by the flux loss. The power and flux density constraints only consider
            the flux on the target itself.
        epsilon : float
            A small value to avoid division by zero (default is 1e-12).
        device : torch.device | None
            The device on which to perform computations or load tensors and models (default is None).
            If None, ``ARTIST`` will automatically select the most appropriate
            device (CUDA or CPU) based on availability and OS.
        """
        device = get_device(device=device)

        rank = ddp_setup["rank"]

        if rank == 0:
            log.info("Create an aim points optimizer.")

        self.ddp_setup = ddp_setup
        self.scenario = scenario
        self.optimizer_dict = optimization_configuration[constants.optimization]
        self.scheduler_dict = optimization_configuration[constants.scheduler]
        self.constraint_dict = optimization_configuration[constants.constraints]
        self.incident_ray_direction = incident_ray_direction
        self.target_area_index = target_area_index
        self.bitmap_margin = bitmap_margin
        # Pad a ground truth distribution with zeros, so that it matches the bitmaps including the margin.
        self.ground_truth = torch.nn.functional.pad(ground_truth, [bitmap_margin] * 4)
        self.dni = dni
        self.bitmap_resolution = bitmap_resolution.to(device)
        self.epsilon = epsilon
        self.initial_aim_points = initial_aim_points
        self.target_plane_dimensions = self._get_target_plane_dimensions(device=device)
        self.pixel_area = torch.prod(self.target_plane_dimensions) / torch.prod(
            self.bitmap_resolution
        )
        self.max_flux_per_pixel = self.pixel_area * float(
            self.constraint_dict[constants.max_flux_density]
        )
        self.scenario.heliostat_field.construct_heliostat_field_lbvh(device=device)

    def _initialize_group_parameters(
        self, device: torch.device
    ) -> tuple[
        list[torch.nn.Parameter],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        torch.Tensor,
    ]:
        """
        Pre-align all heliostat groups and set up their reparameterized motor positions.

        Each group is aligned once to the given incident ray direction and target to obtain the
        initial motor positions. The optimizable parameter is a zero-initialized reparameterization
        of the motor positions (see :meth:`optimize`).

        Parameters
        ----------
        device : torch.device
            The device on which to perform computations or load tensors and models.

        Returns
        -------
        list[torch.nn.Parameter]
            The optimizable reparameterized motor position parameters per group.
        list[torch.Tensor]
            The reparameterization scales per group.
        list[torch.Tensor]
            The initial motor positions per group.
        list[torch.Tensor]
            The active heliostats masks per group.
        list[torch.Tensor]
            The target area indices per group.
        list[torch.Tensor]
            The incident ray directions per group.
        torch.Tensor
            Offsets mapping group-local heliostat indices to global-flat index positions.
        """
        optimizable_parameters_all_groups: list[torch.nn.Parameter] = []
        scales_all_groups: list[torch.Tensor] = []
        initial_motor_positions_all_groups: list[torch.Tensor] = []

        active_heliostats_masks_all_groups: list[torch.Tensor] = []
        target_area_indices_all_groups: list[torch.Tensor] = []
        incident_ray_directions_all_groups: list[torch.Tensor] = []

        # Map group-local heliostat indices to global-flat index positions.
        group_offsets = torch.cat(
            [
                torch.tensor([0], device=device),
                self.scenario.heliostat_field.number_of_heliostats_per_group.cumsum(0)[
                    :-1
                ],
            ]
        )

        # Per-group pre-alignment.
        for group_index, group in enumerate(
            self.scenario.heliostat_field.heliostat_groups
        ):
            active_heliostats_masks_all_groups.append(
                torch.ones(
                    group.number_of_heliostats,
                    dtype=torch.int32,
                    device=device,
                )
            )
            target_area_indices = torch.full(
                (group.number_of_heliostats,),
                self.target_area_index,
                dtype=torch.int32,
                device=device,
            )
            target_area_indices_all_groups.append(target_area_indices)
            incident_ray_directions_all_groups.append(
                self.incident_ray_direction.repeat(group.number_of_heliostats, 1)
            )

            # Align all heliostats once, to the given incident ray direction and target, to set initial motor positions.
            group.activate_heliostats(
                active_heliostats_mask=active_heliostats_masks_all_groups[group_index],
                device=device,
            )

            if (
                self.initial_aim_points is None
                or self.initial_aim_points.shape[0] != group.number_of_heliostats
            ):
                initial_aim_points = self.get_initial_aim_points(
                    target_area_index=self.target_area_index,
                    positions=group.positions,
                    center_fraction=0.3,
                    device=device,
                )
            else:
                initial_aim_points = self.initial_aim_points

            group.align_surfaces_with_incident_ray_directions(
                aim_points=initial_aim_points,
                incident_ray_directions=incident_ray_directions_all_groups[group_index],
                active_heliostats_mask=active_heliostats_masks_all_groups[group_index],
                device=device,
            )

            # Reparametrization of the motor positions (optimizable parameter).
            # Limit the maximum motor position changes for both actuators.
            initial_motor_positions = (
                group.kinematics.active_motor_positions.detach().clone()
            )
            initial_motor_positions_all_groups.append(initial_motor_positions)
            motor_positions_minimum = (
                group.kinematics.actuators.active_non_optimizable_parameters[
                    :, indices.actuator_min_motor_position
                ]
            )
            motor_positions_maximum = (
                group.kinematics.actuators.active_non_optimizable_parameters[
                    :, indices.actuator_max_motor_position
                ]
            )

            # Distance of the initial motor positions to the physical motor limits in both directions.
            lower_margin = initial_motor_positions - motor_positions_minimum
            upper_margin = motor_positions_maximum - initial_motor_positions

            # Approximate angle change per motor step.
            if isinstance(group.kinematics.actuators, IdealActuators):
                # Ideal actuators use joint angles as motor positions.
                rad_per_step = torch.ones_like(initial_motor_positions)
            else:
                # For linear actuators one increment step changes the stroke length, which rotates
                # the joint by approximately 1 / (increment * pivot_radius) radians.
                parameters = (
                    group.kinematics.actuators.active_non_optimizable_parameters
                )
                rad_per_step = 1.0 / (
                    parameters[:, indices.actuator_increment]
                    * parameters[:, indices.actuator_pivot_radius]
                )

            solar_tower = self.scenario.solar_tower
            target_area = solar_tower.index_to_target_area[self.target_area_index][0]
            planar = (
                self.target_area_index
                < solar_tower.number_of_target_areas_per_type[
                    indices.planar_target_areas
                ]
            )
            # Determine the target dimensions. Width and height are flipped because the first actuator in the rigid body kinematic
            # determines elevation and the second actuator the azimuth. This part may need reconsideration when other kinematics are
            # implemented.
            if planar:
                target_area = cast(TowerTargetAreasPlanar, target_area)
                target_extent = torch.stack(
                    [
                        target_area.dimensions[
                            self.target_area_index, indices.target_dimensions_height
                        ],
                        target_area.dimensions[
                            self.target_area_index, indices.target_dimensions_width
                        ],
                    ]
                )
            else:
                target_area = cast(TowerTargetAreasCylindrical, target_area)
                target_area_index = (
                    self.target_area_index
                    - solar_tower.number_of_target_areas_per_type[
                        indices.planar_target_areas
                    ]
                )
                visible_width = (
                    2
                    * target_area.radii[target_area_index]
                    * torch.sin(
                        torch.clamp(
                            target_area.opening_angles[target_area_index], max=torch.pi
                        )
                        / 2
                    )
                )
                target_extent = torch.stack(
                    [target_area.heights[target_area_index], visible_width]
                )

            # The maximum allowed translation of the focal spot on the target is set as half the target extents plus
            # half the expected extent of the flux. This allows fluxes to leave the target area during optimization but
            # not to move too far away.
            # The expected flux radius grows linearly with distance of heliostat to target, due to the angular spread of the sun.
            distance = torch.norm(
                group.positions[:, :3] - initial_aim_points[:, :3], dim=-1
            )
            spot_radius = distance * torch.sqrt(
                torch.tensor(
                    self.scenario.light_sources.light_source_list[
                        0
                    ].distribution_parameters[constants.light_source_covariance],
                    device=device,
                )
            )
            max_shift = 0.5 * target_extent + 1.5 * spot_radius[:, None]
            # Number of motor steps needed for maximum shift.
            step_limit = max_shift / (2.0 * distance[:, None] * rad_per_step)
            scale = torch.minimum(
                torch.minimum(lower_margin, upper_margin), step_limit
            ).clamp(min=1.0)

            scales_all_groups.append(scale)

            optimizable_parameters_all_groups.append(
                torch.nn.Parameter(
                    torch.zeros_like(initial_motor_positions, device=device)
                )
            )

        return (
            optimizable_parameters_all_groups,
            scales_all_groups,
            initial_motor_positions_all_groups,
            active_heliostats_masks_all_groups,
            target_area_indices_all_groups,
            incident_ray_directions_all_groups,
            group_offsets,
        )

    def _setup_optimizer_scheduler_early_stopping(
        self, optimizable_parameters_all_groups: list[torch.nn.Parameter]
    ) -> tuple[torch.optim.Optimizer, LRScheduler, training.EarlyStopping]:
        """
        Create the optimizer, learning rate scheduler, and early stopping.

        Parameters
        ----------
        optimizable_parameters_all_groups : list[torch.nn.Parameter]
            The optimizable reparameterized motor position parameters per group.

        Returns
        -------
        torch.optim.Optimizer
            The Adam optimizer over all group parameter tensors.
        LRScheduler
            The learning rate scheduler.
        training.EarlyStopping
            The early stopping monitor.
        """
        # Create one Adam optimizer over all group parameter tensors.
        optimizer = torch.optim.Adam(
            optimizable_parameters_all_groups,
            lr=float(self.optimizer_dict[constants.initial_learning_rate]),
        )

        # Create a learning rate scheduler.
        scheduler_fn = getattr(
            training,
            self.scheduler_dict[constants.scheduler_type],
        )
        scheduler: LRScheduler = scheduler_fn(
            optimizer=optimizer, parameters=self.scheduler_dict
        )

        # Set up early stopping.
        early_stopper = training.EarlyStopping(
            window_size=self.optimizer_dict[constants.early_stopping_window],
            patience=self.optimizer_dict[constants.early_stopping_patience],
            min_improvement=self.optimizer_dict[constants.early_stopping_delta],
            relative=True,
        )

        return optimizer, scheduler, early_stopper

    def _get_target_plane_dimensions(self, device: torch.device) -> torch.Tensor:
        """
        Determine the target plane dimensions for the optimization target.

        Handles both planar and cylindrical target areas.

        Parameters
        ----------
        device : torch.device
            The device on which to perform computations or load tensors and models.

        Returns
        -------
        torch.Tensor
            The width and height of the target plane.
            Shape is ``[2]``.
        """
        target_plane_dimensions = torch.empty(2, device=device)
        target_areas, _ = self.scenario.solar_tower.index_to_target_area[
            self.target_area_index
        ]
        if (
            self.target_area_index
            < self.scenario.solar_tower.number_of_target_areas_per_type[
                indices.planar_target_areas
            ]
        ):
            target_plane_dimensions = target_areas.dimensions[self.target_area_index]  # type: ignore[attr-defined]
        else:
            cylinder_indices = (
                self.target_area_index
                - self.scenario.solar_tower.number_of_target_areas_per_type[
                    indices.planar_target_areas
                ]
            )
            target_plane_dimensions[indices.target_area_width] = (  # type: ignore[attr-defined]
                target_areas.radii[cylinder_indices]  # type: ignore[attr-defined]
                * target_areas.opening_angles[cylinder_indices]  # type: ignore[attr-defined]
            )
            target_plane_dimensions[indices.target_area_height] = target_areas.heights[  # type: ignore[attr-defined]
                cylinder_indices
            ]

        return target_plane_dimensions

    def _align_all_groups(
        self,
        optimizer: torch.optim.Optimizer,
        initial_motor_positions_all_groups: list[torch.Tensor],
        scales_all_groups: list[torch.Tensor],
        active_heliostats_masks_all_groups: list[torch.Tensor],
        device: torch.device,
    ) -> None:
        """
        Align all heliostat groups on this rank from the reparameterized motor positions.

        The true motor positions are reconstructed from the ``tanh``-reparameterized parameters.

        Parameters
        ----------
        optimizer : torch.optim.Optimizer
            The optimizer holding the reparameterized motor position parameters.
        initial_motor_positions_all_groups : list[torch.Tensor]
            The initial motor positions per group.
        scales_all_groups : list[torch.Tensor]
            The reparameterization scales per group.
        active_heliostats_masks_all_groups : list[torch.Tensor]
            The active heliostats masks per group.
        device : torch.device
            The device on which to perform computations or load tensors and models.
        """
        rank = self.ddp_setup["rank"]

        for heliostat_group_index in self.ddp_setup["groups_to_ranks_mapping"][rank]:
            heliostat_alignment_group: HeliostatGroup = (
                self.scenario.heliostat_field.heliostat_groups[heliostat_group_index]
            )

            # Reconstruct true motor positions from reparameterized version.
            motor_positions_normalized = torch.tanh(
                optimizer.param_groups[indices.optimizer_param_group_0]["params"][
                    heliostat_group_index
                ]
            )
            heliostat_alignment_group.kinematics.motor_positions = (
                initial_motor_positions_all_groups[heliostat_group_index]
                + motor_positions_normalized * scales_all_groups[heliostat_group_index]
            )

            heliostat_alignment_group.activate_heliostats(
                active_heliostats_mask=active_heliostats_masks_all_groups[
                    heliostat_group_index
                ],
                device=device,
            )

            # Align heliostats.
            heliostat_alignment_group.align_surfaces_with_motor_positions(
                motor_positions=heliostat_alignment_group.kinematics.active_motor_positions,
                active_heliostats_mask=active_heliostats_masks_all_groups[
                    heliostat_group_index
                ],
                device=device,
            )

    def _trace_and_accumulate_flux(
        self,
        active_heliostats_masks_all_groups: list[torch.Tensor],
        target_area_indices_all_groups: list[torch.Tensor],
        incident_ray_directions_all_groups: list[torch.Tensor],
        group_offsets: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Ray trace all heliostat groups on this rank and accumulate the flux on the target.

        Parameters
        ----------
        active_heliostats_masks_all_groups : list[torch.Tensor]
            The active heliostats masks per group.
        target_area_indices_all_groups : list[torch.Tensor]
            The target area indices per group.
        incident_ray_directions_all_groups : list[torch.Tensor]
            The incident ray directions per group.
        group_offsets : torch.Tensor
            Offsets mapping group-local heliostat indices to global-flat index positions.
        device : torch.device
            The device on which to perform computations or load tensors and models.

        Returns
        -------
        torch.Tensor
            The accumulated flux distribution on the target.
        torch.Tensor
            The intercept factors per heliostat.
        torch.Tensor
            The on-target factors per heliostat.
        torch.Tensor
            The blocking factors per heliostat.
        """
        rank = self.ddp_setup["rank"]

        total_flux = torch.zeros(
            (
                int(self.bitmap_resolution[indices.unbatched_bitmap_u])
                + 2 * self.bitmap_margin,
                int(self.bitmap_resolution[indices.unbatched_bitmap_e])
                + 2 * self.bitmap_margin,
            ),
            device=device,
        )

        # Trace rays and accumulate fluxes.
        for heliostat_group_index in self.ddp_setup["groups_to_ranks_mapping"][rank]:
            heliostat_group: HeliostatGroup = (
                self.scenario.heliostat_field.heliostat_groups[heliostat_group_index]
            )

            # Create a ray tracer.
            ray_tracer = HeliostatRayTracer(
                scenario=self.scenario,
                heliostat_group=heliostat_group,
                occlusion_active=True,
                world_size=self.ddp_setup["heliostat_group_world_size"],
                rank=self.ddp_setup["heliostat_group_rank"],
                batch_size=self.optimizer_dict["batch_size"],
                random_seed=self.ddp_setup["heliostat_group_rank"],
                bitmap_resolution=self.bitmap_resolution,
                dni=self.dni,
                bitmap_margin=self.bitmap_margin,
                use_checkpointing=self.optimizer_dict.get(
                    "gradient_checkpointing", True
                ),
                device=device,
            )
            shading_cache = self._shading_caches.setdefault(
                (tuple(self.incident_ray_direction.tolist()), heliostat_group_index), {}
            )
            flux_per_target, intercept_factor = ray_tracer.trace_rays_per_target(
                incident_ray_directions=incident_ray_directions_all_groups[
                    heliostat_group_index
                ],
                active_heliostats_mask=active_heliostats_masks_all_groups[
                    heliostat_group_index
                ],
                target_area_indices=target_area_indices_all_groups[
                    heliostat_group_index
                ],
                shading_cache=shading_cache,
                device=device,
            )
            total_flux = total_flux + flux_per_target[self.target_area_index]

        # Keep the graph connected when one rank has 0 heliostats.
        if not total_flux.requires_grad:
            total_flux = total_flux + 0.0 * sum(p.sum() for p in self._current_params)
        if self.ddp_setup["is_distributed"]:
            total_flux = torch.distributed.nn.functional.all_reduce(
                total_flux,
                op=torch.distributed.ReduceOp.SUM,
            )

        return total_flux, intercept_factor

    def _synchronize_distributed_gradients(
        self, optimizer: torch.optim.Optimizer
    ) -> None:
        """
        Reduce and average gradients across all ranks in the global process group.

        This is a no-op when not running in distributed mode.

        Parameters
        ----------
        optimizer : torch.optim.Optimizer
            The optimizer whose parameter gradients are synchronized.
        """
        if self.ddp_setup[constants.is_distributed]:  # type: ignore
            for param_group in optimizer.param_groups:
                for param in param_group["params"]:
                    if param.grad is not None:
                        torch.distributed.all_reduce(
                            param.grad, op=torch.distributed.ReduceOp.SUM
                        )
                        # Average the gradients.
                        param.grad /= self.ddp_setup[constants.world_size]  # type: ignore

    def _broadcast_motor_positions(self) -> None:
        """
        Broadcast the final motor positions of each heliostat group from its source rank.

        This is a no-op when not running in distributed mode.
        """
        rank = self.ddp_setup["rank"]

        if self.ddp_setup["is_distributed"]:
            for index, heliostat_group in enumerate(
                self.scenario.heliostat_field.heliostat_groups
            ):
                source = self.ddp_setup["ranks_to_groups_mapping"][index]
                torch.distributed.broadcast(
                    heliostat_group.kinematics.motor_positions,
                    src=source[indices.first_rank_from_group],
                )

            log.info(f"Rank: {rank}, synchronized after aim point optimization.")

    def _compute_power_penalty(
        self,
        total_flux: torch.Tensor,
        flux_integral_reference: torch.Tensor,
        weight_power: float,
        energy_tolerance: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the penalty on the loss of intercepted power.

        The intercepted power is not a hard limit but competes with the flux shape. It is therefore
        penalized with a fixed weight instead of an Augmented-Lagrangian multiplier, so that the
        trade-off between flux shape and intercepted power is explicit and controlled by
        ``weight_power``. A relative decrease up to ``energy_tolerance`` is not penalized.

        Parameters
        ----------
        total_flux : torch.Tensor
            The superimposed flux of all heliostats on the target (power per pixel).
            Shape is ``[bitmap_resolution_u, bitmap_resolution_e]``.
        flux_integral_reference : torch.Tensor
            The flux integral (intercepted power) captured in the first epoch.
        weight_power : float
            The weight of the power penalty.
        energy_tolerance : float
            The relative decrease of the intercepted power that is allowed without penalty.

        Returns
        -------
        torch.Tensor
            The power penalty.
        torch.Tensor
            The relative decrease of the intercepted power compared to the reference.
        """
        relative_decrease = (flux_integral_reference - total_flux.sum()) / (
            flux_integral_reference + self.epsilon
        )
        power_penalty = (
            weight_power
            * torch.clamp(relative_decrease - energy_tolerance, min=0.0) ** 2
        )
        return power_penalty

    def _compute_local_flux_constraint(
        self,
        total_flux: torch.Tensor,
        lambda_local_flux: torch.Tensor | float,
        rho_local_flux: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the Augmented-Lagrangian constraint on the maximum allowable flux density.

        The violation is the mean relative excess over all pixels that exceed the maximum
        allowable flux per pixel. The violation is zero if the flux limit is satisfied everywhere.

        Parameters
        ----------
        total_flux : torch.Tensor
            The superimposed flux of all heliostats on the target (power per pixel).
            Shape is ``[bitmap_resolution_u, bitmap_resolution_e]``.
        lambda_local_flux : torch.Tensor | float
            The current Augmented-Lagrangian multiplier.
        rho_local_flux : float
            The penalty parameter of the constraint.

        Returns
        -------
        torch.Tensor
            The Augmented-Lagrangian penalty term.
        torch.Tensor
            The constraint violation, used for the multiplier update.
        """
        relative_excess = torch.clamp(
            (total_flux - self.max_flux_per_pixel)
            / (self.max_flux_per_pixel + self.epsilon),
            min=0.0,
        )
        number_of_violating_pixels = (relative_excess > 0).sum().detach().clamp(min=1)
        local_flux_violation = relative_excess.sum() / number_of_violating_pixels
        local_flux_constraint = (
            lambda_local_flux * local_flux_violation
            + 0.5 * rho_local_flux * local_flux_violation**2
        )
        return local_flux_constraint, local_flux_violation

    @track_runtime(runtime_log)
    def optimize(
        self,
        loss_definition: Loss,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, dict[str, list], torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""
        Optimize the motor positions for optimal aim points.

        The motor positions are optimized through a reparameterization to ensure stable training
        across different heliostats with widely varying initial motor positions and ranges. Motor
        positions can range from 0 to up to ~80000. Instead of directly optimizing the absolute
        motor positions, which can differ in magnitudes, an unconstrained parameter is optimized.
        Directly optimizing the absolute motor positions would have very different effects depending
        on the scale of the motors. For small initial motor positions (e.g. ~100), a gradient update
        of size 10 may cause a ~10% relative change, drastically altering the motor positions of this
        heliostat. For large initial motor positions (e.g. ~50000), the same optimizer step would
        correspond to only a 0.02% relative change in motor positions, effectively freezing the
        optimization of this heliostat. This mismatch makes it impossible to choose a single learning
        rate that works robustly across all heliostats.
        Reparameterizing the motor positions to be optimized defines the optimizable parameter as:

        .. math::

            \text{motor\_positions\_optimized} = \tanh(
                \text{torch.nn.Parameter(optimizable\_parameter)}
            )

        The true motor positions can be reconstructed by:

        .. math::

            \text{motor\_positions} = \text{initial\_motor\_positions} +
            \text{motor\_positions\_normalized} \cdot \text{scale}

        where scale defines the range (e.g. up to ~80000) for adjustments.
        By optimizing reparameterized instead of raw motor positions, every heliostat sees updates
        of comparable relative magnitude, regardless of the absolute size of its motors positions.

        Parameters
        ----------
        loss_definition : Loss
            The definition of the loss function and pre-processing of the prediction.
        device : torch.device | None
            The device on which to perform computations or load tensors and models (default is None).
            If None, ``ARTIST`` will automatically select the most appropriate
            device (CUDA or CPU) based on availability and OS.

        Returns
        -------
        torch.Tensor
            Final loss of the aim point optimization.
        dict[str, list]
            Loss history over epochs, with keys ``"total_loss"``, ``"flux_loss"``,
            ``"local_flux_constraint"``, ``"intercept_constraint"``, ``"flux_integral_constraint"``,
            and ``"flux_integral"``. Each value is a list of per-epoch scalar floats.
        torch.Tensor
            Final intercept factors for each heliostat.
        torch.Tensor
            Final fraction of rays hitting the target, neglecting blocking effects, for each heliostat.
        torch.Tensor
            Final fraction of rays not being blocked, for each heliostat.
        """
        device = get_device(device)
        rank = self.ddp_setup["rank"]

        if rank == 0:
            log.info("Start the aim point optimization.")

        (
            optimizable_parameters_all_groups,
            scales_all_groups,
            initial_motor_positions_all_groups,
            active_heliostats_masks_all_groups,
            target_area_indices_all_groups,
            incident_ray_directions_all_groups,
            group_offsets,
        ) = self._initialize_group_parameters(device=device)

        optimizer, scheduler, early_stopper = (
            self._setup_optimizer_scheduler_early_stopping(
                optimizable_parameters_all_groups=optimizable_parameters_all_groups
            )
        )

        self._shading_caches: dict[
            tuple, dict[int, tuple[torch.Tensor, torch.Tensor]]
        ] = {}

        flux_reference = None

        # Soft penalty on the loss of intercepted power (explicit trade-off with the flux shape).
        weight_power = self.constraint_dict[constants.intercepted_loss_weight]
        energy_tolerance = self.constraint_dict[constants.energy_tolerance]

        # Augmented-Lagrangian constraint for the maximum allowable flux density.
        lambda_local_flux: torch.Tensor | float = 0.0
        rho_local_flux = self.constraint_dict[constants.rho_local_flux]

        loss_history = []

        # Start the optimization.
        loss = torch.tensor(torch.inf)
        epoch = 0
        log_step = (
            self.optimizer_dict[constants.max_epoch]
            if self.optimizer_dict[constants.log_step] == 0
            else self.optimizer_dict[constants.log_step]
        )
        while (
            loss > float(self.optimizer_dict[constants.tolerance])
            and epoch <= self.optimizer_dict[constants.max_epoch]
        ):
            optimizer.zero_grad()

            # Align all heliostats from all groups.
            self._align_all_groups(
                optimizer=optimizer,
                initial_motor_positions_all_groups=initial_motor_positions_all_groups,
                scales_all_groups=scales_all_groups,
                active_heliostats_masks_all_groups=active_heliostats_masks_all_groups,
                device=device,
            )

            # Trace rays and accumulate fluxes.
            total_flux, intercept_factor = self._trace_and_accumulate_flux(
                active_heliostats_masks_all_groups=active_heliostats_masks_all_groups,
                target_area_indices_all_groups=target_area_indices_all_groups,
                incident_ray_directions_all_groups=incident_ray_directions_all_groups,
                group_offsets=group_offsets,
                device=device,
            )
            # Flux on the target itself, without the margin.
            margin = self.bitmap_margin
            flux_on_target = total_flux[
                margin : total_flux.shape[0] - margin,
                margin : total_flux.shape[1] - margin,
            ]

            # Penalty on the loss of intercepted power relative to the first epoch.
            if flux_reference is None:
                flux_reference = flux_on_target.sum().detach()
            power_penalty = self._compute_power_penalty(
                total_flux=flux_on_target,
                flux_integral_reference=flux_reference,
                weight_power=weight_power,
                energy_tolerance=energy_tolerance,
            )

            # Augmented-Lagrangian constraint: no pixel may exceed the maximum allowable flux density.
            local_flux_constraint, local_flux_violation = (
                self._compute_local_flux_constraint(
                    total_flux=flux_on_target,
                    lambda_local_flux=lambda_local_flux,
                    rho_local_flux=rho_local_flux,
                )
            )

            # Flux loss: Compare predicted total flux vs. ground truth.
            flux_loss = loss_definition(
                prediction=total_flux[None, ...],
                ground_truth=self.ground_truth[None, ...],
                reduction_dimensions=(
                    indices.batched_bitmap_e,
                    indices.batched_bitmap_u,
                ),
                device=device,
            )

            loss = flux_loss + power_penalty + local_flux_constraint

            # if epoch % 5 == 0:
            #     loss_history.append([flux_loss, power_penalty, local_flux_constraint, total_flux.sum(), intercept_factor, self.scenario.heliostat_field.heliostat_groups[0].kinematics.active_motor_positions.detach()])

            loss.backward()
            self._synchronize_distributed_gradients(optimizer=optimizer)

            # Update Augmented-Lagrangian multiplier: grows only while the flux limit is violated.
            with torch.no_grad():
                lambda_local_flux = (
                    lambda_local_flux + rho_local_flux * local_flux_violation.detach()
                )

            optimizer.step()
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(loss.detach())
            else:
                scheduler.step()

            if epoch % log_step == 0 and rank == 0:
                log.info(
                    f"Epoch: {epoch}, Loss: {loss.item():.5e}, LR: {optimizer.param_groups[indices.optimizer_param_group_0]['lr']}"
                )

            # if epoch % 2 == 0:
            #     flux = flux_on_target / self.pixel_area

            #     fig, ax = plt.subplots()
            #     im = ax.imshow(
            #         flux.cpu().detach(),
            #         extent=[
            #             -self.target_plane_dimensions[0].cpu().detach() / 2, self.target_plane_dimensions[0].cpu().detach() / 2,
            #             -self.target_plane_dimensions[1].cpu().detach() / 2, self.target_plane_dimensions[1].cpu().detach() / 2
            #         ],
            #     )

            #     ax.set_title(
            #         f"Aim point optimization\n{(total_flux.sum().item() / 1000000):.3f} MW"
            #     )
            #     ax.set_ylabel("Target height relative to center (m)", labelpad=2.5)
            #     ax.set_xlabel("Target width relative to center (m)", labelpad=4)
            #     ax.set_xlim(-self.target_plane_dimensions[0].cpu().detach() / 2, self.target_plane_dimensions[0].cpu().detach() / 2)
            #     ax.set_ylim(-self.target_plane_dimensions[1].cpu().detach() / 2, self.target_plane_dimensions[1].cpu().detach() / 2)

            #     cbar = fig.colorbar(im, ax=ax)
            #     cbar.set_label(
            #         r"Flux density ($10^6\,\mathrm{W}/\mathrm{m}^2$)",
            #     )
            #     cbar.ax.yaxis.set_major_formatter(
            #         FuncFormatter(lambda x, pos: f"{x/1e6:g}")
            #     )

            #     fig.tight_layout()
            #     fig.savefig(f"opt_try.png", dpi=100, bbox_inches="tight")
            #     plt.close(fig)

            # Early stopping when loss did not improve for a predefined number of epochs.
            stop = early_stopper.step(loss.item())

            if stop:
                log.info(f"Early stopping at epoch {epoch}.")
                break

            epoch += 1

        log.info(f"Rank: {rank}, aim points optimized.")

        # Broadcast final motor positions for each heliostat group from source rank to others.
        self._broadcast_motor_positions()

        if self.ddp_setup["is_distributed"]:
            torch.distributed.barrier()

        return loss.detach().cpu(), intercept_factor, loss_history

    def get_initial_aim_points(
        self,
        target_area_index: int,
        positions: torch.Tensor,
        center_fraction: float = 0.3,
        offset_fraction: float = 0.25,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """
        Get initial aim points distributed over three horizontal levels on the target areas.

        For planar target areas this returns three different aim points. For cylinders and cylinder
        sections it returns aim points on three horizontal lines on the target area.
        Heliostats are distributed into three groups. Heliostats furthest away from the target
        aim at the center level. The remaining heliostats alternate between the upper and lower aim
        level. The field is distributed into sectors to assure equal distributions in asymmetric fields.

        Parameters
        ----------
        target_area_index : int
            Index of the target area used in the optimization.
        positions : torch.Tensor
            Heliostat positions.
            Shape is ``[number_of_active_heliostats, 4]``.
        center_fraction : float
            Fraction of heliostats aiming at the center line (default is 0.3).
        offset_fraction : float
            Offset of the upper and lower line from the center as a fraction of the
            target area height (default is 0.25).
        device : torch.device | None
            The device on which to perform computations or load tensors and models (default is None).
            If None, ``ARTIST`` will automatically select the most appropriate
            device (CUDA or CPU) based on availability and OS.

        Returns
        -------
        torch.Tensor
            Initial aim points.
            Shape is ``[number_of_active_heliostats, 4]``.
        """
        device = get_device(device=device)
        solar_tower = self.scenario.solar_tower

        target_area_indices = torch.full(
            (positions.shape[0],), target_area_index, device=device
        )
        aim_points = solar_tower.get_centers_of_target_areas(
            target_area_indices=target_area_indices, positions=positions, device=device
        )

        local_target_up_axis = torch.zeros(4, device=device)
        target_height = torch.zeros(1, device=device)

        target_area = solar_tower.index_to_target_area[target_area_index][0]
        planar = (
            target_area_index
            < solar_tower.number_of_target_areas_per_type[indices.planar_target_areas]
        )
        if planar:
            target_area = cast(TowerTargetAreasPlanar, target_area)
            local_target_up_axis = torch.tensor([0.0, 0.0, 1.0], device=device)
            target_height = target_area.dimensions[
                target_area_index, indices.target_dimensions_height
            ]

        else:
            target_area = cast(TowerTargetAreasCylindrical, target_area)
            target_area_index -= solar_tower.number_of_target_areas_per_type[
                indices.planar_target_areas
            ]
            local_target_up_axis = target_area.axes[target_area_index, :3]
            target_height = target_area.heights[target_area_index]

        # Horizontal distances relative to the farthest heliostat per azimuth sector, so that
        # sparse sectors also contribute to the center line.
        number_of_sectors = 16
        to_heliostat = positions[:, :2] - aim_points[:, :2]
        distances = to_heliostat.norm(dim=-1)
        azimuths = torch.atan2(to_heliostat[:, 0], to_heliostat[:, 1])
        sectors = (
            ((azimuths + torch.pi) / (2 * torch.pi) * number_of_sectors)
            .long()
            .clamp(max=number_of_sectors - 1)
        )
        sector_max = torch.zeros(number_of_sectors, device=device).scatter_reduce(
            0, sectors, distances, reduce="amax"
        )
        relative_distances = distances / sector_max[sectors].clamp_min(1e-12)

        # Farthest heliostats aim at the center.
        threshold = torch.quantile(relative_distances, 1.0 - center_fraction)
        center_band = relative_distances >= threshold

        # Closer heliostats alternate between upper and lower level.
        signs = torch.where(
            torch.arange(target_area_indices.shape[0], device=device) % 2 == 0,
            1.0,
            -1.0,
        )
        signs[center_band] = 0.0

        aim_points[:, :3] += (signs * offset_fraction * target_height)[
            :, None
        ] * local_target_up_axis
        return aim_points
