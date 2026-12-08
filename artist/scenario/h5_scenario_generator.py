import logging
import pathlib
from collections.abc import Generator, MutableMapping
from typing import Any

import h5py
import torch

from artist.io import h5_columnar_heliostats
from artist.util import constants
from artist.util.config import (
    ActuatorConfig,
    ActuatorListConfig,
    HeliostatListConfig,
    KinematicsConfig,
    LightSourceListConfig,
    PowerPlantConfig,
    PrototypeConfig,
    TargetAreaCylindricalListConfig,
    TargetAreaPlanarListConfig,
)

log = logging.getLogger(__name__)
"""A logger for the scenario generator."""


class H5ScenarioGenerator:
    """
    Generate an ``ARTIST`` scenario, saving it as an HDF5 file.

    Attributes
    ----------
    file_path : pathlib.Path
        File path to the HDF5 to be saved.
    power_plant_config : PowerPlantConfig
        The power plant configuration object.
    target_area_list_planar_config : TargetAreaPlanarListConfig
        Planar target area list configuration object.
    target_area_list_cylindrical_config : TargetAreaCylindricalListConfig
        Cylindrical target area list configuration object.
    light_source_list_config : LightSourceListConfig
        The light source list configuration object.
    heliostat_list_config : HeliostatListConfig
        The heliostat_list configuration object.
    prototype_config : PrototypeConfig
        The prototype configuration object,
    version : float
        The version of the scenario generator being used.

    Methods
    -------
    generate_scenario()
        Generate the scenario and save it as an HDF5 file.
    """

    def __init__(
        self,
        file_path: pathlib.Path,
        power_plant_config: PowerPlantConfig,
        target_area_list_planar_config: TargetAreaPlanarListConfig,
        target_area_list_cylindrical_config: TargetAreaCylindricalListConfig,
        light_source_list_config: LightSourceListConfig,
        heliostat_list_config: HeliostatListConfig,
        prototype_config: PrototypeConfig,
        version: float = 1.0,
    ) -> None:
        """
        Initialize the scenario generator.

        Scenarios in ``ARTIST`` describe the whole environment and all the components of a solar tower power
        plant. The scenario generator creates the scenarios. A scenario encompasses the tower target area(s), the
        light source(s), prototypes, and the heliostat(s). The generated scenarios are then saved in HDF5
        files.

        Parameters
        ----------
        file_path : pathlib.Path
            File path to the HDF5 to be saved.
        power_plant_config : PowerPlantConfig
            Power plant configuration object.
        target_area_list_planar_config : TargetAreaPlanarListConfig
            Planar target area list configuration object.
        target_area_list_cylindrical_config : TargetAreaCylindricalListConfig
            Cylindrical target area list configuration object.
        light_source_list_config : LightSourceListConfig
            Light source list configuration object.
        heliostat_list_config : HeliostatListConfig
            Heliostat_list configuration object.
        prototype_config : PrototypeConfig
            Prototype configuration object.
        version : float
            Version of the scenario generator being used (default is 1.0).
        """
        self.file_path = file_path
        if not self.file_path.parent.is_dir():
            raise FileNotFoundError(
                f"The folder ``{self.file_path.parent}`` selected to save the scenario does not exist. "
                "Please create the folder or adjust the file path before running again!"
            )
        self.power_plant_config = power_plant_config
        self.target_area_list_planar_config = target_area_list_planar_config
        self.target_area_list_cylindrical_config = target_area_list_cylindrical_config
        self.light_source_list_config = light_source_list_config
        self.heliostat_list_config = heliostat_list_config
        self.prototype_config = prototype_config
        self._check_equal_facet_numbers()
        self.version = version

    def _get_number_of_heliostat_groups(self) -> int:
        """
        Get the number of heliostat groups in the scenario.

        Returns
        -------
        int
            Number of heliostat groups in the scenario.
        """
        unique_groups = set()
        for heliostat_config in self.heliostat_list_config.heliostat_list:
            if isinstance(heliostat_config.kinematics, KinematicsConfig):
                selected_kinematics_type = heliostat_config.kinematics.kinematics_type
            else:
                selected_kinematics_type = (
                    self.prototype_config.kinematics_prototype.kinematics_type
                )
            if isinstance(heliostat_config.actuators, ActuatorListConfig):
                for actuator_config in heliostat_config.actuators.actuator_list:
                    assert isinstance(actuator_config, ActuatorConfig)
                    selected_actuator_type = actuator_config.actuator_type
                    unique_groups.add(
                        (selected_kinematics_type, selected_actuator_type)
                    )
            else:
                for (
                    actuator_config
                ) in self.prototype_config.actuators_prototype.actuator_list:
                    assert isinstance(actuator_config, ActuatorConfig)
                    selected_actuator_type = actuator_config.actuator_type
                    unique_groups.add(
                        (selected_kinematics_type, selected_actuator_type)
                    )
        return len(unique_groups)

    def _check_equal_facet_numbers(self) -> None:
        """
        Check that each heliostat has the same number of facets.

        Raises
        ------
        ValueError
            If at least one heliostat has a different number of facets.
        """
        # Define accepted number of facets based on the prototype.
        accepted_number_of_facets = len(
            self.prototype_config.surface_prototype.facet_list
        )

        # Check that every heliostat has the same number of facets.
        for heliostat in self.heliostat_list_config.heliostat_list:
            if heliostat.surface:
                if len(heliostat.surface.facet_list) != accepted_number_of_facets:
                    raise ValueError(
                        "Individual heliostats must all have the same number of facets!"
                    )

    def _flatten_dict(
        self, dictionary: MutableMapping[str, Any], parent_key: str = "", sep: str = "/"
    ) -> dict[str, Any]:
        """
        Flatten nested dictionaries to first-level keys.

        Parameters
        ----------
        dictionary : MutableMapping[str, Any]
            Original nested dictionary to flatten.
        parent_key : str
            The parent key of nested dictionaries. Should be empty upon initialization.
        sep : str
            The separator used to separate keys in nested dictionaries.

        Returns
        -------
        dict[str, Any]
            A flattened version of the original dictionary.
        """
        return dict(self._flatten_dict_gen(dictionary, parent_key, sep))

    def _flatten_dict_gen(
        self, d: MutableMapping[str, Any], parent_key: str, sep: str
    ) -> Generator[tuple[str, Any], None, None]:
        # Flattens the keys in a nested dictionary so that the resulting key is a concatenation of all nested keys
        # separated by a defined separator.
        for k, v in d.items():
            new_key = parent_key + sep + k if parent_key else k
            if isinstance(v, MutableMapping):
                yield from self._flatten_dict_gen(v, new_key, sep=sep)
            else:
                yield new_key, v

    @staticmethod
    def _include_parameters(
        file: h5py.File, prefix: str, parameters: dict[str, Any]
    ) -> None:
        """
        Include the parameters from a parameter dictionary.

        Parameters
        ----------
        file : h5py.File
            The HDF5 file to write to.
        prefix : str
            The prefix used for naming the parameters.
        parameters : dict[str, Any]
            The parameters to be included into the HDF5 file.
        """
        for key, value in parameters.items():
            if torch.is_tensor(value):
                value = value.cpu()
            file[f"{prefix}/{key}"] = value

    def generate_scenario(self) -> None:
        """
        Generate the scenario and save it as an HDF5 file.

        The heliostats are stored in the columnar layout, which stores each heliostat parameter of all heliostats
        in one dataset and loads fast even for large heliostat fields. If the heliostats cannot be stored in this
        layout, e.g., because their surfaces have different numbers of control points, they are stored in the
        legacy layout with one HDF5 group per heliostat instead.
        """
        log.info(f"Generating a scenario saved to: {self.file_path}.")
        if self.file_path.suffix == ".h5":
            save_name = self.file_path
        elif self.file_path.suffix == "":
            save_name = self.file_path.with_suffix(".h5")
        else:
            log.warning(
                f"ARTIST only supports HDF5 files in the scenario generator, "
                f"your extension {self.file_path.suffix} is unsupported! "
                f"A .h5 file will be produced instead."
            )
            save_name = self.file_path.with_suffix(".h5")
        with h5py.File(save_name, "w") as f:
            # Set scenario version as attribute.
            log.info(f"Using scenario generator version {self.version}.")
            f.attrs["version"] = self.version

            # Include number of heliostat groups in the top level.
            f[constants.number_of_heliostat_groups] = (
                self._get_number_of_heliostat_groups()
            )

            # Include parameters for the power plant.
            log.info("Including parameters for the power plant.")
            self._include_parameters(
                file=f,
                prefix=constants.power_plant_key,
                parameters=self._flatten_dict(
                    self.power_plant_config.create_power_plant_dict()
                ),
            )

            # Include parameters for the planar tower target areas.
            log.info("Including parameters for the planar target areas.")
            self._include_parameters(
                file=f,
                prefix=constants.target_area_planar_key,
                parameters=self._flatten_dict(
                    self.target_area_list_planar_config.create_target_area_list_dict()
                ),
            )
            # Include parameters for the cylindrical tower target areas.
            log.info("Including parameters for the cylindrical target areas.")
            self._include_parameters(
                file=f,
                prefix=constants.target_area_cylindrical_key,
                parameters=self._flatten_dict(
                    self.target_area_list_cylindrical_config.create_target_area_list_dict()
                ),
            )

            # Include parameters for the light sources.
            log.info("Including parameters for the light sources.")
            self._include_parameters(
                file=f,
                prefix=constants.light_source_key,
                parameters=self._flatten_dict(
                    self.light_source_list_config.create_light_source_list_dict()
                ),
            )

            # Include parameters for the prototype.
            log.info("Including parameters for the prototype.")
            self._include_parameters(
                file=f,
                prefix=constants.prototype_key,
                parameters=self._flatten_dict(
                    self.prototype_config.create_prototype_dict()
                ),
            )

            # Include heliostat parameters.
            log.info("Including parameters for the heliostats.")
            heliostat_parameters = (
                self.heliostat_list_config.create_heliostat_list_dict()
            )
            try:
                columns = h5_columnar_heliostats.heliostat_columns(
                    [
                        (name, self._flatten_dict(parameters))
                        for name, parameters in heliostat_parameters.items()
                    ]
                )
            except h5_columnar_heliostats.ColumnarLayoutError as error:
                log.warning(
                    f"Storing the heliostats in the legacy layout, which loads slower for large heliostat fields: {error}"
                )
                self._include_parameters(
                    file=f,
                    prefix=constants.heliostat_key,
                    parameters=self._flatten_dict(heliostat_parameters),
                )
            else:
                h5_columnar_heliostats.write_columnar_heliostats(
                    heliostats_config=f.create_group(constants.heliostat_key),
                    columns=columns,
                )

            # Include the optical mirror properties, which apply to all heliostats, as attributes of the heliostats.
            heliostats_config = f.require_group(constants.heliostat_key)
            for (
                key,
                value,
            ) in self.heliostat_list_config.mirror_config.create_mirror_dict().items():
                heliostats_config.attrs[key] = value
