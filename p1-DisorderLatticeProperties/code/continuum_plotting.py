"""Smooth display of reconstructed lattice-cell fields on their original connectivity."""
import numpy as np
from matplotlib.tri import Triangulation


def continuum_nodal_field(coordinates, triangles, cell_values):
    """Map cell values to area-weighted vertex values on the supplied triangles.

    The triangulation keeps the supplied connectivity, including openings and cut
    struts. The interpolated values are for display and do not change cell strains.
    """
    coordinates = np.asarray(coordinates, dtype=float)
    triangles = np.asarray(triangles, dtype=int)
    cell_values = np.asarray(cell_values, dtype=float)
    if (coordinates.ndim != 2 or coordinates.shape[1] != 2
            or triangles.ndim != 2 or triangles.shape[1] != 3
            or len(triangles) == 0 or cell_values.shape != (len(triangles),)):
        raise ValueError("Expected planar vertices, triangle indices and one value per cell.")
    if (not np.isfinite(coordinates).all() or not np.isfinite(cell_values).all()
            or np.any(triangles < 0) or np.any(triangles >= len(coordinates))):
        raise ValueError("Nonfinite cell field or invalid triangle vertex index.")

    corners = coordinates[triangles]
    first = corners[:, 1] - corners[:, 0]
    second = corners[:, 2] - corners[:, 0]
    areas = np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
    if np.any(areas == 0):
        raise ValueError("Cannot interpolate a field on degenerate triangles.")

    # Twice each area suffices because the common factor cancels in the average.
    vertices = triangles.ravel()
    weight = np.bincount(vertices, np.repeat(areas, 3), minlength=len(coordinates))
    total = np.bincount(vertices, np.repeat(areas * cell_values, 3), minlength=len(coordinates))
    values = np.divide(total, weight, out=np.zeros_like(total), where=weight > 0)
    return Triangulation(coordinates[:, 0], coordinates[:, 1], triangles=triangles), values


def draw_continuum_fill(ax, coordinates, triangles, cell_values, *, vmin, vmax, cmap):
    """Draw the smooth continuum fill on an existing axes with a prescribed scale."""
    triangulation, values = continuum_nodal_field(coordinates, triangles, cell_values)
    return ax.tricontourf(triangulation, values, levels=np.linspace(vmin, vmax, 120),
                         cmap=cmap, extend="both")
