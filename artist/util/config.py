from typing import Any

import torch

from artist.util import constants


class PowerPlantConfig:
    """
    Store the power plant configuration parameters.

    Attributes
    ----------
    power_plant_position : torch.Tensor
        The position of the power plant as latitude, longitude, altitude.

    Methods
    -------
    create_power_plant_dict()
       Create a dictionary containing the configuration parameters for the power plant.
    """

    def __init__(
        self,
        power_plant_position: torch.Tensor,
    ) -> None:
        """
        Initialize the power plant configuration.

        Parameters
        ----------
        power_plant_position : torch.Tensor
            The position of the power plant as latitude, longitude, altitude.
        """
        self.power_plant_position = power_plant_position

    def create_power_plant_dict(self) -> dict[str, Any]:
        """
        Create a dictionary containing the configuration parameters for the power plant.

        Returns
        -------
        dict[str, Any]
            A dictionary containing the configuration parameters for the power plant.
        """
        power_plant_dict = {
            constants.power_plant_position: self.power_plant_position,
        }
        return power_plant_dict


class TargetAreaPlanarConfig:
    """
    Store the tower target area configuration parameters for planar target areas.

    Attributes
    ----------
    target_area_key : str
        ID used to identify the target area in the HDF5 file.
    center : torch.Tensor
        Position of the target area's center.
    normal_vector : torch.Tensor
        Normal vector to the target plane.
    plane_e : torch.Tensor
        Size of the target area in the east direction.
    plane_u : torch.Tensor
        Size of the target area in the up direction.

    Methods
    -------
    create_target_area_dict()
       Create a dictionary containing the configuration parameters for the planar target area.
    """

    def __init__(
        self,
        target_area_key: str,
        center: torch.Tensor,
        normal_vector: torch.Tensor,
        plane_e: torch.Tensor,
        plane_u: torch.Tensor,
    ) -> None:
        """
        Initialize the target area configuration for planar target areas.

        Parameters
        ----------
        target_area_key : str
            ID used to identify the target area in the HDF5 file.
        center : torch.Tensor
            Position of the target area's center.
        normal_vector : torch.Tensor
            Normal vector to the target plane.
        plane_e : torch.Tensor
            Size of the target area in the east direction.
        plane_u : torch.Tensor
            Size of the target area in the up direction.
        """
        self.target_area_key = target_area_key
        self.center = center
        self.normal_vector = normal_vector
        self.plane_e = plane_e
        self.plane_u = plane_u

    def create_target_area_dict(self) -> dict[str, Any]:
        """
        Create a dictionary containing the configuration parameters for the planar target area.

        Returns
        -------
        dict[str, Any]
            A dictionary containing the configuration parameters for the planar target area.
        """
        target_area_dict = {
            constants.target_area_position_center: self.center,
            constants.target_area_normal_vector: self.normal_vector,
            constants.target_area_plane_e: self.plane_e,
            constants.target_area_plane_u: self.plane_u,
        }

        return target_area_dict


class TargetAreaPlanarListConfig:
    """
    Store the target area list configuration parameters for planar target areas.

    Attributes
    ----------
    target_area_list : list[TargetAreaPlanarConfig]
        A list of planar target area configurations to be included in the scenario.

    Methods
    -------
    create_target_area_list_dict()
       Create a dictionary containing the configuration parameters for the list of planar target areas.
    """

    def __init__(self, target_area_list: list[TargetAreaPlanarConfig]) -> None:
        """
        Initialize the planar target area list configuration.

        Parameters
        ----------
        target_area_list : list[TargetAreaPlanarConfig]
            The list of planar target area configurations included in the scenario.
        """
        self.target_area_list = target_area_list

    def create_target_area_list_dict(self) -> dict[str, Any]:
        """
        Create a dictionary containing the configuration parameters for the list of planar target areas.

        Returns
        -------
        dict[str, Any]
            A dictionary containing the configuration parameters for the list of planar target areas.
        """
        return {
            target_area.target_area_key: target_area.create_target_area_dict()
            for target_area in self.target_area_list
        }


class TargetAreaCylindricalConfig:
    """
    Store the tower target area configuration parameters for cylindrical target areas.

    Attributes
    ----------
    target_area_key : str
        ID used to identify the target area in the HDF5 file.
    radius : torch.Tensor
        Radius of the cylindrical target area.
    center : torch.Tensor
        Position of the center of the cylindrical target area.
    height : torch.Tensor
        Height of the cylindrical target area.
    axis : torch.Tensor
        Axis of the cylindrical target area.
    normal : torch.Tensor
        Normal vector of the cylindrical target area.
    opening_angle : torch.Tensor
        Opening angle of the cylindrical target area.

    Methods
    -------
    create_target_area_dict()
       Create a dictionary containing the configuration parameters for the cylindrical target area.
    """

    def __init__(
        self,
        target_area_key: str,
        radius: torch.Tensor,
        center: torch.Tensor,
        height: torch.Tensor,
        axis: torch.Tensor,
        normal: torch.Tensor,
        opening_angle: torch.Tensor,
    ) -> None:
        """
        Initialize the target area configuration for cylindrical target areas.

        Parameters
        ----------
        target_area_key : str
            ID used to identify the target area in the HDF5 file.
        radius : torch.Tensor
            Radius of the cylindrical target area.
        center : torch.Tensor
            Position of the center of the cylindrical target area.
        height : torch.Tensor
            Height of the cylindrical target area.
        axis : torch.Tensor
            Axis of the cylindrical target area.
        normal : torch.Tensor
            Normal vector of the cylindrical target area.
        opening_angle : torch.Tensor
            Opening angle of the cylindrical target area.
        """
        self.target_area_key = target_area_key
        self.radius = radius
        self.center = center
        self.height = height
        self.axis = axis
        self.normal = normal
        self.opening_angle = opening_angle

    def create_target_area_dict(self) -> dict[str, Any]:
        """
        Create a dictionary containing the configuration parameters for the cylindrical target area.

        Returns
        -------
        dict[str, Any]
            A dictionary containing the configuration parameters for the cylindrical target area.
        """
        target_area_dict = {
            constants.target_area_cylinder_radius: self.radius,
            constants.target_area_cylinder_center: self.center,
            constants.target_area_cylinder_height: self.height,
            constants.target_area_cylinder_axis: self.axis,
            constants.target_area_cylinder_normal: self.normal,
            constants.target_area_cylinder_opening_angle: self.opening_angle,
        }

        return target_area_dict


class TargetAreaCylindricalListConfig:
    """
    Store the target area list configuration parameters for cylindrical target areas.

    Attributes
    ----------
    target_area_list : list[TargetAreaPlanarConfig]
        A list of cylindrical target area configurations to be included in the scenario.

    Methods
    -------
    create_target_area_list_dict()
       Create a dictionary containing the configuration parameters for the list of cylindrical target areas.
    """

    def __init__(self, target_area_list: list[TargetAreaCylindricalConfig]) -> None:
        """
        Initialize the cylindrical target area list configuration.

        Parameters
        ----------
        target_area_list : list[TargetAreaCylindricalConfig]
            The list of cylindrical target area configurations included in the scenario.
        """
        self.target_area_list = target_area_list

    def create_target_area_list_dict(self) -> dict[str, Any]:
        """
        Create a dictionary containing the configuration parameters for the list of cylindrical target areas.

        Returns
        -------
        dict[str, Any]
            A dictionary containing the configuration parameters for the list of cylindrical target areas.
        """
        return {
            target_area.target_area_key: target_area.create_target_area_dict()
            for target_area in self.target_area_list
        }


class LightSourceConfig:
    """
    Store the light source configuration parameters.

    Attributes
    ----------
    light_source_key : str
        The ID string used to identify the light source in the HDF5 file.
    light_source_type:
        The type of light source used, e.g., a sun.
    number_of_rays : int
        The number of rays generated by the light source.
    distribution_type : str
        The distribution type used to model the light source.
    mean : float | None
        The mean used for modeling the light source.
    covariance : float | None
        The covariance used for modeling the light source.

    Methods
    -------
    create_light_source_dict()
        Create a dictionary containing the configuration parameters for the light source.
    """

    def __init__(
        self,
        light_source_key: str,
        light_source_type: str,
        number_of_rays: int,
        distribution_type: str,
        mean: float | None = None,
        covariance: float | None = None,
    ) -> None:
        """
        Initialize the light source configuration.

        Parameters
        ----------
        light_source_key : str
            The key used to identify the light source in the HDF5 file.
        light_source_type:
            The type of light source used, e.g. a sun.
        number_of_rays : int
            The number of rays generated by the light source.
        distribution_type : str
            The distribution type used to model the light source.
        mean : float | None
            The mean used for modeling the light source.
        covariance : float | None
            The covariance used for modeling the light source.

        Raises
        ------
        ValueError
            If the specified light source distribution type is unknown.
        """
        self.light_source_key = light_source_key
        self.light_source_type = light_source_type
        self.number_of_rays = number_of_rays
        self.distribution_type = distribution_type

        if self.distribution_type != constants.light_source_distribution_is_normal:
            raise ValueError("Unknown light source distribution type.")

        else:
            self.mean = mean
            self.covariance = covariance

    def create_light_source_dict(self) -> dict[str, Any]:
        """
        Create a dictionary containing the configuration parameters for the light source.

        Returns
        -------
        dict[str, Any]
            A dictionary containing the configuration parameters for the light source.
        """
        light_source_distribution_parameters_dict = {
            constants.light_source_distribution_type: str(self.distribution_type),
            constants.light_source_mean: self.mean,
            constants.light_source_covariance: self.covariance,
        }

        return {
            constants.light_source_type: self.light_source_type,
            constants.light_source_number_of_rays: self.number_of_rays,
            constants.light_source_distribution_parameters: light_source_distribution_parameters_dict,
        }


class LightSourceListConfig:
    """
    Store the light source list configuration parameters.

    Attributes
    ----------
    light_source_list : list[LightSourceConfig]
        The list of light source configs to be included in the scenario.

    Methods
    -------
    create_light_list_dict()
       Create a dictionary containing the configuration parameters for the light source list.
    """

    def __init__(self, light_source_list: list[LightSourceConfig]) -> None:
        """
        Initialize the light source list configuration.

        Parameters
        ----------
        light_source_list : list[LightSourceConfig]
            The list of light source configs to be included in the scenario.
        """
        self.light_source_list = light_source_list

    def create_light_source_list_dict(self) -> dict[str, Any]:
        """
        Create a dictionary containing the configuration parameters for the light source list.

        Returns
        -------
        dict[str, Any]
            A dictionary containing the configuration parameters for the light source list.
        """
        return {
            ls.light_source_key: ls.create_light_source_dict()
            for ls in self.light_source_list
        }


class FacetConfig:
    """
    Store the facet configuration parameters.

    Attributes
    ----------
    facet_key : str
        The key used to identify the facet in the HDF5 file.
    control_points : torch.Tensor
        The NURBS control points.
    degrees : torch.Tensor
        The NURBS degree in the east and north direction.
    facet_translations : torch.Tensor
        The translation vector of the facet.
    canting : torch.Tensor
        The canting vectors in the east and north direction.

    Methods
    -------
    create_facet_dict()
       Create a dictionary containing the configuration parameters for a facet.
    """

    def __init__(
        self,
        facet_key: str,
        control_points: torch.Tensor,
        degrees: torch.Tensor,
        facet_translations: torch.Tensor,
        canting: torch.Tensor,
    ) -> None:
        """
        Initialize the facet configuration.

        Parameters
        ----------
        facet_key : str
            The key used to identify the facet in the HDF5 file.
        control_points : torch.Tensor
            The NURBS control points.
        degrees : torch.Tensor
            The NURBS degree in the east and north direction.
        facet_translations : torch.Tensor
            The translation vector of the facet.
        canting : torch.Tensor
            The canting vectors in the east and north direction.
        """
        self.facet_key = facet_key
        self.control_points = control_points
        self.degrees = degrees
        self.facet_translations = facet_translations
        self.canting = canting

    def create_facet_dict(self) -> dict[str, Any]:
        """
        Create a dictionary containing the configuration parameters for a facet.

        Returns
        -------
        dict[str, Any]
            A dictionary containing the configuration parameters for the facet.
        """
        return {
            constants.facet_control_points: self.control_points,
            constants.facet_degrees: self.degrees,
            constants.facets_translation_vector: self.facet_translations,
            constants.facets_canting: self.canting,
        }


class SurfaceConfig:
    """
    Store the surface configuration parameters.

    Attributes
    ----------
    facet_list : list[FacetsConfiguration]
        The list of facets to be used for the surface of the heliostat.

    Methods
    -------
    create_surface_dict()
       Create a dictionary containing the configuration parameters for the surface.
    """

    def __init__(self, facet_list: list[FacetConfig]) -> None:
        """
        Initialize the surface configuration.

        Parameters
        ----------
        facet_list : list[FacetsConfig]
            The list of facets to be used for the surface of the heliostat.
        """
        self.facet_list = facet_list

    def create_surface_dict(self) -> dict[str, Any]:
        """
        Create a dictionary containing the configuration parameters for the surface.

        Returns
        -------
        dict[str, Any]
            A dictionary containing the configuration parameters for the surface.
        """
        facet_dict = {
            facet.facet_key: facet.create_facet_dict() for facet in self.facet_list
        }
        return {constants.facets_key: facet_dict}


class SurfacePrototypeConfig(SurfaceConfig):
    """
    Store the configuration parameters for a surface prototype.

    See Also
    --------
    :class:`SurfaceConfig` : Reference to the parent class.
    """

    def __init__(self, facet_list: list[FacetConfig]) -> None:
        """
        Initialize the surface prototype configuration.

        Parameters
        ----------
        facet_list : list[FacetsConfig]
            The list of facets to be used for the surface of the heliostat prototype.
        """
        super().__init__(facet_list=facet_list)


class MirrorConfig:
    """
    Store the optical properties of the heliostat mirrors, which apply to all heliostats in the scenario.

    The properties are part of the heliostat list configuration and are stored as attributes of the heliostat
    group in the scenario file.

    Attributes
    ----------
    mirror_roughness : float
        Additional scattering of the reflected rays in mrad (standard deviation per direction).
        A surface property independent of the sun shape.
    mirror_reflectivity : float
        The fraction of the incident power that is reflected by the mirror surface, between 0 and 1.

    Methods
    -------
    create_mirror_dict()
        Create a dictionary containing the optical mirror properties.
    """

    def __init__(
        self,
        mirror_roughness: float = constants.default_mirror_roughness,
        mirror_reflectivity: float = constants.default_mirror_reflectivity,
    ) -> None:
        """
        Initialize the mirror configuration.

        Parameters
        ----------
        mirror_roughness : float
            Additional scattering of the reflected rays in mrad (standard deviation per direction)
            (default is ``constants.default_mirror_roughness``).
        mirror_reflectivity : float
            The fraction of the incident power that is reflected by the mirror surface, between 0 and 1
            (default is ``constants.default_mirror_reflectivity``).

        Raises
        ------
        ValueError
            If the mirror roughness is negative or the mirror reflectivity is not between 0 and 1.
        """
        if mirror_roughness < 0:
            raise ValueError(
                f"The mirror roughness must not be negative, but is {mirror_roughness}."
            )
        if not 0 <= mirror_reflectivity <= 1:
            raise ValueError(
                f"The mirror reflectivity must be between 0 and 1, but is {mirror_reflectivity}."
            )
        self.mirror_roughness = mirror_roughness
        self.mirror_reflectivity = mirror_reflectivity

    def create_mirror_dict(self) -> dict[str, Any]:
        """
        Create a dictionary containing the optical mirror properties.

        Returns
        -------
        dict[str, Any]
            A dictionary containing the optical mirror properties.
        """
        return {
            constants.mirror_roughness: self.mirror_roughness,
            constants.mirror_reflectivity: self.mirror_reflectivity,
        }


class KinematicsDeviations:
    """
    Store the kinematics deviations.

    Attributes
    ----------
    first_joint_translation_e : torch.Tensor | None
        The first joint translation in the east direction.
    first_joint_translation_n : torch.Tensor | None
        The first joint translation in the north direction.
    first_joint_translation_u : torch.Tensor | None
        The first joint translation in the up direction.
    first_joint_tilt_n : torch.Tensor | None
        The first joint tilt in the north direction.
    first_joint_tilt_u : torch.Tensor | None
        The first joint tilt in the up direction.
    second_joint_translation_e : torch.Tensor | None
        The second joint translation in the east direction.
    second_joint_translation_n : torch.Tensor | None
        The second joint translation in the north direction.
    second_joint_translation_u : torch.Tensor | None
        The second joint translation in the up direction.
    second_joint_tilt_e : torch.Tensor | None
        The second joint tilt in the east direction.
    second_joint_tilt_n : torch.Tensor | None
        The second joint tilt in the north direction.
    concentrator_translation_e : torch.Tensor | None
        The concentrator translation in the east direction.
    concentrator_translation_n : torch.Tensor | None
        The concentrator translation in the north direction.
    concentrator_translation_u : torch.Tensor | None
        The concentrator translation in the up direction.

    Methods
    -------
    create_kinematics_deviations_dict()
        Create a dictionary containing the configuration parameters for the kinematics deviations.
    """

    def __init__(
        self,
        first_joint_translation_e: torch.Tensor | None = None,
        first_joint_translation_n: torch.Tensor | None = None,
        first_joint_translation_u: torch.Tensor | None = None,
        first_joint_tilt_n: torch.Tensor | None = None,
        first_joint_tilt_u: torch.Tensor | None = None,
        second_joint_translation_e: torch.Tensor | None = None,
        second_joint_translation_n: torch.Tensor | None = None,
        second_joint_translation_u: torch.Tensor | None = None,
        second_joint_tilt_e: torch.Tensor | None = None,
        second_joint_tilt_n: torch.Tensor | None = None,
        concentrator_translation_e: torch.Tensor | None = None,
        concentrator_translation_n: torch.Tensor | None = None,
        concentrator_translation_u: torch.Tensor | None = None,
    ) -> None:
        """
        Initialize the kinematics deviations.

        Parameters
        ----------
        first_joint_translation_e : torch.Tensor | None
            The first joint translation in the east direction.
        first_joint_translation_n : torch.Tensor | None
            The first joint translation in the north direction.
        first_joint_translation_u : torch.Tensor | None
            The first joint translation in the up direction.
        first_joint_tilt_n : torch.Tensor | None
            The first joint tilt in the north direction.
        first_joint_tilt_u : torch.Tensor | None
            The first joint tilt in the up direction.
        second_joint_translation_e : torch.Tensor | None
            The second joint translation in the east direction.
        second_joint_translation_n : torch.Tensor | None
            The second joint translation in the north direction.
        second_joint_translation_u : torch.Tensor | None
            The second joint translation in the up direction.
        second_joint_tilt_e : torch.Tensor | None
            The second joint tilt in the east direction.
        second_joint_tilt_n : torch.Tensor | None
            The second joint tilt in the north direction.
        concentrator_translation_e : torch.Tensor | None
            The concentrator translation in the east direction.
        concentrator_translation_n : torch.Tensor | None
            The concentrator translation in the north direction.
        concentrator_translation_u : torch.Tensor | None
            The concentrator translation in the up direction.
        """
        self.first_joint_translation_e = first_joint_translation_e
        self.first_joint_translation_n = first_joint_translation_n
        self.first_joint_translation_u = first_joint_translation_u
        self.first_joint_tilt_n = first_joint_tilt_n
        self.first_joint_tilt_u = first_joint_tilt_u
        self.second_joint_translation_e = second_joint_translation_e
        self.second_joint_translation_n = second_joint_translation_n
        self.second_joint_translation_u = second_joint_translation_u
        self.second_joint_tilt_e = second_joint_tilt_e
        self.second_joint_tilt_n = second_joint_tilt_n
        self.concentrator_translation_e = concentrator_translation_e
        self.concentrator_translation_n = concentrator_translation_n
        self.concentrator_translation_u = concentrator_translation_u

    def create_kinematics_deviations_dict(self) -> dict[str, Any]:
        """
        Create a dictionary containing the configuration parameters for the kinematics deviations.

        Returns
        -------
        dict[str, Any]
            A dictionary containing the configuration parameters for the kinematics deviations.
        """
        deviations_dict = {}
        if self.first_joint_translation_e is not None:
            deviations_dict.update(
                {constants.first_joint_translation_e: self.first_joint_translation_e}
            )
        if self.first_joint_translation_n is not None:
            deviations_dict.update(
                {constants.first_joint_translation_n: self.first_joint_translation_n}
            )
        if self.first_joint_translation_u is not None:
            deviations_dict.update(
                {constants.first_joint_translation_u: self.first_joint_translation_u}
            )
        if self.first_joint_tilt_n is not None:
            deviations_dict.update(
                {constants.first_joint_tilt_n: self.first_joint_tilt_n}
            )
        if self.first_joint_tilt_u is not None:
            deviations_dict.update(
                {constants.first_joint_tilt_u: self.first_joint_tilt_u}
            )
        if self.second_joint_translation_e is not None:
            deviations_dict.update(
                {constants.second_joint_translation_e: self.second_joint_translation_e}
            )
        if self.second_joint_translation_n is not None:
            deviations_dict.update(
                {constants.second_joint_translation_n: self.second_joint_translation_n}
            )
        if self.second_joint_translation_u is not None:
            deviations_dict.update(
                {constants.second_joint_translation_u: self.second_joint_translation_u}
            )
        if self.second_joint_tilt_e is not None:
            deviations_dict.update(
                {constants.second_joint_tilt_e: self.second_joint_tilt_e}
            )
        if self.second_joint_tilt_n is not None:
            deviations_dict.update(
                {constants.second_joint_tilt_n: self.second_joint_tilt_n}
            )
        if self.concentrator_translation_e is not None:
            deviations_dict.update(
                {constants.concentrator_translation_e: self.concentrator_translation_e}
            )
        if self.concentrator_translation_n is not None:
            deviations_dict.update(
                {constants.concentrator_translation_n: self.concentrator_translation_n}
            )
        if self.concentrator_translation_u is not None:
            deviations_dict.update(
                {constants.concentrator_translation_u: self.concentrator_translation_u}
            )
        return deviations_dict


class KinematicsConfig:
    """
    Store the configuration parameters for the kinematics.

    Attributes
    ----------
    kinematics_type : str
        The type of kinematics used.
    initial_orientation : torch.Tensor
        The initial orientation of the kinematics configuration.
    deviations : KinematicsDeviations | None
        The kinematics deviations.

    Methods
    -------
    create_kinematics_dict()
        Create a dictionary containing the configuration parameters for the kinematics.
    """

    def __init__(
        self,
        kinematics_type: str,
        initial_orientation: torch.Tensor,
        deviations: KinematicsDeviations | None = None,
    ) -> None:
        """
        Initialize the kinematics configuration.

        Parameters
        ----------
        kinematics_type : str
            The type of kinematics used.
        initial_orientation : torch.Tensor
            The initial orientation of the kinematics configuration.
        deviations : KinematicsDeviations | None
            The kinematics deviations.
        """
        self.kinematics_type = kinematics_type
        self.initial_orientation = initial_orientation
        self.deviations = deviations

    def create_kinematics_dict(self) -> dict[str, Any]:
        """
        Create a dictionary containing the configuration parameters for the kinematics.

        Returns
        -------
        dict[str, Any]
            A dictionary containing the configuration parameters for the kinematics.
        """
        kinematics_dict: dict[str, Any] = {
            constants.kinematics_type: self.kinematics_type,
            constants.kinematics_initial_orientation: self.initial_orientation,
        }
        if self.deviations is not None:
            kinematics_dict.update(
                {
                    constants.kinematics_deviations: self.deviations.create_kinematics_deviations_dict()
                }
            )
        return kinematics_dict


class KinematicsPrototypeConfig(KinematicsConfig):
    """
    Store the configuration parameters for the kinematics prototype.

    See Also
    --------
    :class:`KinematicsConfig` : Reference to the parent class.
    """

    def __init__(
        self,
        kinematics_type: str,
        initial_orientation: torch.Tensor,
        deviations: KinematicsDeviations | None = None,
    ) -> None:
        """
        Initialize the kinematics prototype configuration.

        Parameters
        ----------
        kinematics_type : str
            The type of kinematics used.
        initial_orientation : torch.Tensor
            The initial orientation of the kinematics configuration.
        deviations : KinematicsDeviations | None
            The kinematics deviations.
        """
        super().__init__(
            kinematics_type=kinematics_type,
            initial_orientation=initial_orientation,
            deviations=deviations,
        )


class ActuatorParameters:
    """
    Store the actuator parameters.

    Attributes
    ----------
    increment : torch.Tensor | None
        The increment for the actuator
    initial_stroke_length : torch.Tensor | None
        The initial stroke length.
    offset : torch.Tensor | None
        The initial actuator offset.
    pivot_radius : torch.Tensor | None
        The pivot radius of the considered joint.
    initial_angle : torch.Tensor | None
        The initial angle of the actuator.

    Methods
    -------
    create_actuator_parameters_dict()
        Create a dictionary containing the configuration parameters for the actuator parameters.
    """

    def __init__(
        self,
        increment: torch.Tensor | None = None,
        initial_stroke_length: torch.Tensor | None = None,
        offset: torch.Tensor | None = None,
        pivot_radius: torch.Tensor | None = None,
        initial_angle: torch.Tensor | None = None,
    ) -> None:
        """
        Initialize the actuator parameters.

        Parameters
        ----------
        increment : torch.Tensor | None
            The increment for the actuator
        initial_stroke_length : torch.Tensor | None
            The initial stroke length.
        offset : torch.Tensor | None
            The initial actuator offset.
        pivot_radius : torch.Tensor | None
            The pivot radius of the considered joint.
        initial_angle : torch.Tensor | None
            The initial angle of the actuator.
        """
        self.increment = increment
        self.initial_stroke_length = initial_stroke_length
        self.offset = offset
        self.pivot_radius = pivot_radius
        self.initial_angle = initial_angle

    def create_actuator_parameters_dict(self) -> dict[str, torch.Tensor]:
        """
        Create a dictionary containing the parameters for the actuator.

        Returns
        -------
        dict[str, torch.Tensor]
            A dictionary containing the configuration parameters for the actuator.
        """
        actuator_parameters_dict: dict[str, torch.Tensor] = {}
        if self.increment is not None:
            actuator_parameters_dict.update(
                {constants.actuator_increment: self.increment}
            )
        if self.initial_stroke_length is not None:
            actuator_parameters_dict.update(
                {constants.actuator_initial_stroke_length: self.initial_stroke_length}
            )
        if self.offset is not None:
            actuator_parameters_dict.update({constants.actuator_offset: self.offset})
        if self.pivot_radius is not None:
            actuator_parameters_dict.update(
                {constants.actuator_pivot_radius: self.pivot_radius}
            )
        if self.initial_angle is not None:
            actuator_parameters_dict.update(
                {constants.actuator_initial_angle: self.initial_angle}
            )
        return actuator_parameters_dict


class ActuatorConfig:
    """
    Store the configuration parameters for the actuator.

    Attributes
    ----------
    key : str
        The name or descriptor of the actuator.
    actuator_type : str
        The type of actuator to use, e.g. linear or ideal.
    clockwise_axis_movement : bool
        Boolean indicating if the actuator operates in a clockwise manner.
    min_max_motor_positions : list[float]
        The minimum and maximum motor positions.
    parameters : ActuatorParameters | None
        The parameters of the actuator

    Methods
    -------
    create_actuator_dict()
        Create a dictionary containing the configuration parameters for the actuator.
    """

    def __init__(
        self,
        key: str,
        actuator_type: str,
        clockwise_axis_movement: bool,
        min_max_motor_positions: list[float],
        parameters: ActuatorParameters | None = None,
    ) -> None:
        """
        Initialize the actuator configuration.

        Parameters
        ----------
        key : str
            The name or descriptor of the actuator.
        actuator_type : str
            The type of actuator to use, e.g. linear or ideal.
        clockwise_axis_movement : bool
            Boolean indicating if the actuator operates in a clockwise or counterclockwise manner.
        min_max_motor_positions : list[float]
            The minimum and maximum motor positions.
        parameters : ActuatorParameters | None
            The parameters of the actuator.
        """
        self.key = key
        self.actuator_type = actuator_type
        self.clockwise_axis_movement = clockwise_axis_movement
        self.min_max_motor_positions = min_max_motor_positions
        self.parameters = parameters

    def create_actuator_dict(self) -> dict[str, Any]:
        """
        Create a dictionary containing the actuator configuration.

        Returns
        -------
        dict[str, Any]
            A dictionary containing the actuator configuration.
        """
        actuator_dict = {
            constants.actuator_type_key: self.actuator_type,
            constants.actuator_clockwise_axis_movement: self.clockwise_axis_movement,
            constants.actuator_min_max_motor_positions: self.min_max_motor_positions,
        }
        if self.parameters is not None:
            actuator_dict.update(
                {
                    constants.actuator_parameters_key: self.parameters.create_actuator_parameters_dict()
                }
            )
        return actuator_dict


class ActuatorListConfig:
    """
    Store the configuration parameters for a list of actuators.

    Attributes
    ----------
    actuator_list : list[ActuatorConfig]
        A list of actuator configurations.

    Methods
    -------
    create_actuator_list_dict()
        Create a dictionary containing a list of actuator configurations.
    """

    def __init__(self, actuator_list: list[ActuatorConfig]) -> None:
        """
        Initialize the actuator list configuration.

        Parameters
        ----------
        actuator_list : list[ActuatorConfig]
            A list of actuator configurations.
        """
        self.actuator_list = actuator_list

    def create_actuator_list_dict(self) -> dict[str, Any]:
        """
        Create a dictionary containing a list of actuator configurations.

        Returns
        -------
        dict[str, Any]
            A dictionary containing a list of actuator configurations.
        """
        return {
            actuator_config.key: actuator_config.create_actuator_dict()
            for actuator_config in self.actuator_list
        }


class ActuatorPrototypeConfig(ActuatorListConfig):
    """
    Store the configuration parameters for the actuator prototype.

    Attributes
    ----------
    actuator_list : list[ActuatorConfig]
        A list of actuator configurations.

    See Also
    --------
    :class:`ActuatorListConfig` : Reference to the parent class.
    """

    def __init__(
        self,
        actuator_list: list[ActuatorConfig],
    ) -> None:
        """
        Initialize the actuator list prototype configuration.

        Parameters
        ----------
        actuator_list : list[ActuatorConfig]
            A list of actuator configurations.
        """
        super().__init__(actuator_list=actuator_list)


class PrototypeConfig:
    """
    Store the prototype configuration.

    Attributes
    ----------
    surface_prototype : SurfacePrototypeConfig
        The prototype for the surface.
    kinematics_prototype : KinematicsPrototypeConfig
        The prototype for the kinematics.
    actuators_prototype : ActuatorPrototypeConfig
        The prototype for the actuators.

    Methods
    -------
    create_prototype_dict()
        Create a dictionary containing the prototypes.
    """

    def __init__(
        self,
        surface_prototype: SurfacePrototypeConfig,
        kinematics_prototype: KinematicsPrototypeConfig,
        actuators_prototype: ActuatorPrototypeConfig,
    ) -> None:
        """
        Initialize the prototype configuration.

        Parameters
        ----------
        surface_prototype : SurfacePrototypeConfig
            The prototype for the surface.
        kinematics_prototype : KinematicsPrototypeConfig
            The prototype for the kinematics.
        actuators_prototype : ActuatorPrototypeConfig
            The prototype for the actuators.
        """
        self.surface_prototype = surface_prototype
        self.kinematics_prototype = kinematics_prototype
        self.actuators_prototype = actuators_prototype

    def create_prototype_dict(self) -> dict[str, Any]:
        """
        Create a dictionary containing the prototypes.

        Returns
        -------
        dict[str, Any]
            A dictionary containing the prototypes.
        """
        return {
            constants.surface_prototype_key: self.surface_prototype.create_surface_dict(),
            constants.kinematics_prototype_key: self.kinematics_prototype.create_kinematics_dict(),
            constants.actuators_prototype_key: self.actuators_prototype.create_actuator_list_dict(),
        }


class HeliostatConfig:
    """
    Store the configurations for a single heliostat.

    Attributes
    ----------
    name : str
        The name used to identify the heliostat in the HDF5 file.
    heliostat_id : int
        The numerical ID of the heliostat.
    position : torch.Tensor
        The position of the heliostat.
    surface : SurfaceConfig | None
        An optional individual surface config for the heliostat.
    kinematics : KinematicsConfig | None
        An optional kinematics config for the heliostat.
    actuators : ActuatorListConfig | None
        An optional actuator list config for the heliostat.

    Methods
    -------
    create_heliostat_config_dict()
        Create a dictionary containing the configuration parameters for a heliostat.
    """

    def __init__(
        self,
        name: str,
        heliostat_id: int,
        position: torch.Tensor,
        surface: SurfaceConfig | None = None,
        kinematics: KinematicsConfig | None = None,
        actuators: ActuatorListConfig | None = None,
    ) -> None:
        """
        Initialize the single heliostat configuration.

        Parameters
        ----------
        name : str
            The name used to identify the heliostat in the HDF5 file.
        heliostat_id : int
            The numerical ID of the heliostat.
        position : torch.Tensor
            The position of the heliostat.
        surface : SurfaceConfig | None
            An optional individual surface config for the heliostat.
        kinematics : KinematicsConfig | None
            An optional kinematics config for the heliostat.
        actuators : ActuatorListConfig | None
            An optional actuator list config for the heliostat.
        """
        self.name = name
        self.heliostat_id = heliostat_id
        self.position = position
        self.surface = surface
        self.kinematics = kinematics
        self.actuators = actuators

    def create_heliostat_config_dict(self) -> dict[str, Any]:
        """
        Create a dictionary containing the heliostat configuration parameters.

        Returns
        -------
        dict[str, Any]
            A dictionary containing the heliostat configuration parameters.
        """
        heliostat_dict = {
            constants.heliostat_id: self.heliostat_id,
            constants.heliostat_position: self.position,
        }
        if self.surface is not None:
            heliostat_dict.update(
                {constants.heliostat_surface_key: self.surface.create_surface_dict()}
            )
        if self.kinematics is not None:
            heliostat_dict.update(
                {
                    constants.heliostat_kinematics_key: self.kinematics.create_kinematics_dict()
                }
            )
        if self.actuators is not None:
            heliostat_dict.update(
                {
                    constants.heliostat_actuator_key: self.actuators.create_actuator_list_dict()
                }
            )

        return heliostat_dict


class HeliostatListConfig:
    """
    Store the configurations for the list of heliostats included in the scenario.

    Attributes
    ----------
    heliostat_list : list[HeliostatConfig]
        The list of heliostats to include.
    mirror_config : MirrorConfig
        The optical mirror properties, which apply to all heliostats.

    Methods
    -------
    create_heliostat_list_dict()
        Create a dict containing the parameters for the heliostat list configuration.
    """

    def __init__(
        self,
        heliostat_list: list[HeliostatConfig],
        mirror_config: MirrorConfig | None = None,
    ) -> None:
        """
        Initialize the heliostat list configuration.

        Parameters
        ----------
        heliostat_list : list[HeliostatConfig]
            The list of heliostats to include.
        mirror_config : MirrorConfig | None
            The optical mirror properties, which apply to all heliostats (default is None).
            If None, the default mirror roughness and reflectivity are used.
        """
        self.heliostat_list = heliostat_list
        self.mirror_config = (
            mirror_config if mirror_config is not None else MirrorConfig()
        )

    def create_heliostat_list_dict(self) -> dict[str, Any]:
        """
        Create a dictionary containing the heliostat list configuration parameters.

        Returns
        -------
        dict[str, Any]
            A dictionary containing the heliostat list configuration parameters.
        """
        return {
            heliostat.name: heliostat.create_heliostat_config_dict()
            for heliostat in self.heliostat_list
        }
