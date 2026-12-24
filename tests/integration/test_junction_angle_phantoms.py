"""Junction angles against Y-shaped vessels whose angle is known.

Each Y is drawn as a mask -- a parent tube splitting into two daughters a
known angle apart -- and taken through the pipeline's own skeletonisation and
graph building at the default settings. Where the vessels merge, the skeleton
puts the junction node a few microns into the fork and bends the centrelines
sideways there; read from the node itself, a 40 degree Y measured 59.6
(daughter-daughter) and 65.1 (smallest junction angle).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import tifffile

from haemolynx.pipeline import default_schema, resolve_settings
from haemolynx.pipeline.stages import build_network, segment, skeletonise
from haemolynx.statistics.bifurcation import _outgoing_unit_tangent, _angle_between_unit_vectors
from haemolynx.statistics.layout import junction_angle_triples

pytestmark = pytest.mark.integration

SCHEMA = default_schema()
SHAPE = (24, 160, 160)
JUNCTION = (12.0, 50.0, 80.0)
RADIUS_UM = 3.0


def _tube(p0, p1, radius):
    """The voxels within *radius* of the segment from *p0* to *p1* (z, y, x)."""
    points = np.stack(np.indices(SHAPE), axis=-1).astype(float)
    a, b = np.asarray(p0, float), np.asarray(p1, float)
    t = np.clip(((points - a) @ (b - a)) / ((b - a) @ (b - a)), 0.0, 1.0)
    return np.linalg.norm(points - (a + t[..., None] * (b - a)), axis=-1) <= radius


def _y_mask(angle_deg):
    """A parent along y up to the junction, two daughters *angle_deg* apart."""
    half = math.radians(angle_deg / 2.0)
    z, y, x = JUNCTION
    left = (z, y + 110 * math.cos(half), x - 110 * math.sin(half))
    right = (z, y + 110 * math.cos(half), x + 110 * math.sin(half))
    parent = _tube((z, -5.0, x), JUNCTION, RADIUS_UM)
    return parent | _tube(JUNCTION, left, 0.85 * RADIUS_UM) | _tube(JUNCTION, right, 0.85 * RADIUS_UM)


def _graph(tmp_path: Path, angle_deg):
    tifffile.imwrite(tmp_path / "y.tif", _y_mask(angle_deg).astype(np.uint8) * 255)
    values = SCHEMA.defaults()
    values.update(
        {
            "input_path": tmp_path / "y.tif",
            "output_dir": tmp_path / "out",
            "plot_dir": tmp_path / "plots",
            "voxel_size_override_xyz": [1.0, 1.0, 1.0],
            "show_plots_in_ide": False,
            "interactive_plots": False,
        }
    )
    settings = resolve_settings(values, schema=SCHEMA, config_path=None)
    return build_network(settings, skeletonise(settings, segment(settings)), SCHEMA).graph


def _daughter_angle(G):
    """The angle between the two vessels leaving the junction towards larger y."""
    (node,) = [n for n in G if G.degree(n) == 3]
    y = G.nodes[node]["pos"][1]
    tangents = [
        _outgoing_unit_tangent(G, node, u, v, data, 10.0)
        for u, v, data in G.edges(node, data=True)
        if G.nodes[v if u == node else u]["pos"][1] > y
    ]
    return _angle_between_unit_vectors(*tangents)


@pytest.mark.parametrize("angle_deg", [40.0, 60.0, 90.0, 120.0])
def test_a_y_of_known_angle_measures_within_five_degrees_of_it(tmp_path, angle_deg):
    """The daughters' angle, and the smallest of the junction's three: the
    daughters' own, or for a 120 degree Y the 120 between parent and each."""
    G = _graph(tmp_path, angle_deg)
    (smallest, _middle, _largest), = junction_angle_triples(G)
    assert _daughter_angle(G) == pytest.approx(angle_deg, abs=5.0)
    assert smallest == pytest.approx(min(angle_deg, 180.0 - angle_deg / 2.0), abs=5.0)
