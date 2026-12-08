from typing import cast

import torch
from typing_extensions import Self

from artist.field.tower_target_areas import TowerTargetAreas
from artist.field.tower_target_areas_cylindrical import TowerTargetAreasCylindrical
from artist.field.tower_target_areas_planar import TowerTargetAreasPlanar
from artist.util import indices


class TowerOcclusion:
    """
    Rectangular occlusion primitives representing the tower structure.

    The tower primitives shade heliostats, by occluding incoming rays. Each shading primitive is a
    rectangle given by four corner points in order:

        3 | 2
        -----
        0 | 1

    Attributes
    ----------
    corners : torch.Tensor
        The primitives corners.
        Shape is ``[number_of_primitives, 4, 4]``.
    spans : torch.Tensor
        The primitives spans in u and v direction.
        Shape is ``[number_of_primitives, 2, 4]``.
    normals : torch.Tensor
        The primitives normals.
        Shape is ``[number_of_primitives, 4]``.

    Methods
    -------
    from_rectangle()
        Create rectangular tower primitives from known coordinates.
    from_target_areas()
        Create one tower primitive below each target area.
    """

    def __init__(self, corners: torch.Tensor) -> None:
        """
        Initialize the tower occlusion from corner points.

        Parameters
        ----------
        corners : torch.Tensor
            The primitives corners.
            Shape is ``[number_of_primitives, 4, 4]``.
        """
        self.corners = corners
        self.spans = torch.stack(
            [corners[:, 1] - corners[:, 0], corners[:, 3] - corners[:, 0]], dim=1
        )
        self.normals = torch.nn.functional.pad(
            torch.nn.functional.normalize(
                torch.cross(self.spans[:, 1, :3], self.spans[:, 0, :3], dim=-1), dim=-1
            ),
            (0, 1),
        )

    @classmethod
    def from_rectangle(
        cls,
        centers: torch.Tensor,
        widths: torch.Tensor,
        bottoms: torch.Tensor,
        tops: torch.Tensor,
        normals: torch.Tensor,
    ) -> Self:
        """
        Create rectangular tower primitives from known coordinates.

        Parameters
        ----------
        centers : torch.Tensor
            Points on the vertical center line of each rectangle (only east and north are used).
            Shape is ``[number_of_primitives, 4]``.
        widths : torch.Tensor
            The width of each rectangle.
            Shape is ``[number_of_primitives]``.
        bottoms : torch.Tensor
            The up coordinate of the lower edge of each rectangle.
            Shape is ``[number_of_primitives]``.
        tops : torch.Tensor
            The up coordinate of the upper edge of each rectangle.
            Shape is ``[number_of_primitives]``.
        normals : torch.Tensor
            The horizontal normal vector of each rectangle.
            Shape is ``[number_of_primitives, 4]``.

        Returns
        -------
        TowerOcclusion
            The tower occlusion.
        """
        up = torch.tensor([0.0, 0.0, 1.0], device=centers.device)
        half_widths = (
            torch.nn.functional.normalize(
                torch.cross(normals[:, :3], up.expand_as(normals[:, :3]), dim=-1),
                dim=-1,
            )
            * widths[:, None]
            / 2
        )

        def corner(sign: float, heights: torch.Tensor) -> torch.Tensor:
            points = centers[:, :3] + sign * half_widths
            points = torch.cat([points[:, :2], heights[:, None]], dim=-1)
            return torch.nn.functional.pad(points, (0, 1), value=1.0)

        corners = torch.stack(
            [
                corner(-1.0, bottoms),
                corner(1.0, bottoms),
                corner(1.0, tops),
                corner(-1.0, tops),
            ],
            dim=1,
        )

        return cls(corners=corners)

    @classmethod
    def from_target_areas(
        cls,
        target_areas: list[TowerTargetAreas],
        ground_height: float = 0.0,
        tower_distance: float = 1.0,
    ) -> Self:
        """
        Create primitives from target area positions saved in scenario.

        Target areas with centers closer than ``max_distance`` are considered to be on the same solar tower.
        One box-shaped tower with a square base-area per tower is created. The normals of the box-sides
        only ever have east and north components. For planar target areas the position of the tower base is derived
        from the target area with the lowest u-center-coordinate. For cylinder sectors it is placed into the middle
        of the cylinder, but still box-shaped, (not a cylinder itself).
        The width of the square base is derived from the width of the target areas or respectively the radius of the
        cylinder.

        Parameters
        ----------
        target_areas : list[TowerTargetAreas]
            The target areas of the solar tower.
        ground_height : float
            The up coordinate of the lower edge of each primitive (default is 0.0).
        max_distance: float
            Maximum horizontal distance between target area centers on the same tower (default is 1.0).

        Returns
        -------
        TowerOcclusion
            The tower occlusion.
        """
        # Get all information on the target areas.
        centers, normals, half_sides, bottoms, tops, planar = [], [], [], [], [], []
        for target_area_type in target_areas:
            if target_area_type.number_of_target_areas == 0:
                continue
            if isinstance(target_area_type, TowerTargetAreasPlanar):
                target_area_type = cast(TowerTargetAreasPlanar, target_area_type)
                heights = target_area_type.dimensions[:, indices.target_area_plane_u]
                half_sides.append(
                    target_area_type.dimensions[:, indices.target_area_plane_e] / 2
                )
                planar.append(torch.ones_like(heights, dtype=torch.bool))
            else:
                target_area_type = cast(TowerTargetAreasCylindrical, target_area_type)
                heights = target_area_type.heights
                half_sides.append(target_area_type.radii / 2**0.5)
                planar.append(torch.zeros_like(heights, dtype=torch.bool))
            centers.append(target_area_type.centers)
            normals.append(target_area_type.normals)
            bottoms.append(target_area_type.centers[:, 2] - heights / 2)
            tops.append(target_area_type.centers[:, 2] + heights / 2)

        centers = torch.cat(centers)
        half_sides = torch.cat(half_sides)
        bottoms = torch.cat(bottoms)
        tops = torch.cat(tops)
        planar = torch.cat(planar)

        # Determine normals with no up component.
        horizontal_normals = torch.cat(normals)[:, :2]
        horizontal_normals = torch.nn.functional.normalize(horizontal_normals, dim=-1)

        # Assign each target area to its tower.
        tower_indices = (
            (torch.cdist(centers[:, :2], centers[:, :2]) <= tower_distance)
            .int()
            .argmax(dim=1)
        )

        face_centers, face_normals, face_widths, face_tops = [], [], [], []
        for tower_index in tower_indices.unique():
            members = torch.nonzero(tower_indices == tower_index).squeeze(-1)
            lowest = members[bottoms[members].argmin()]

            front = horizontal_normals[lowest]
            left = torch.stack([-front[1], front[0]])
            half_side = half_sides[lowest]
            box_center = centers[lowest, :2]
            if planar[lowest]:
                # The front face lies in the normal direction, the box extends behind it.
                box_center = box_center - front * half_side

            for direction in [front, -front, left, -left]:
                face_centers.append(box_center + direction * half_side)
                face_normals.append(direction)
                face_widths.append(2 * half_side)
                face_tops.append(tops[members].max())

        face_centers = torch.stack(face_centers)
        face_normals = torch.stack(face_normals)
        face_tops = torch.stack(face_tops)

        return cls.from_rectangle(
            centers=torch.nn.functional.pad(face_centers, (0, 2), value=1.0),
            widths=torch.stack(face_widths),
            bottoms=torch.full_like(face_tops, ground_height),
            tops=face_tops,
            normals=torch.nn.functional.pad(face_normals, (0, 2)),
        )
