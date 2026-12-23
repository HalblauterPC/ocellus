"""Where the draw tool puts an atom bonded to another one (no Qt).

An atom offers a set of directions: the symmetry axes in reach, the ideal directions of
its bonds (tetrahedral, trigonal, periplanar, opposite to a bond) and whole fractions of
the turn of its axis; where these are few, also points in between.
The cursor picks one of them.

Two atoms are on the same kind of site if every operation leaves equally many atoms of
their orbits in place: then the orbits span the same irreps.
"""
from __future__ import annotations

from itertools import combinations
from typing import NamedTuple

import numpy as np

from . import pointgroups as pg
from . import symmetry as sym
from .chemistry import capacity
from .elements import TETRAHEDRAL_DEGREES, covalent_radius

SAME_DIRECTION = np.cos(np.radians(8))      # directions closer than this count as one
CROWDED = np.cos(np.radians(59))            # no direction this close to a bond
ENOUGH = 24         # fewer directions than this get others in between,
GAP = 25            # about this many degrees apart, at most 3 between two neighbours
OVERLAP = 0.7       # × the sum of the covalent radii: atoms closer than this overlap


class Site(NamedTuple):
    """The atom to bond to, seen from the symmetry centre (Å)."""
    element: str
    position: np.ndarray        # exactly on its symmetry elements
    neighbours: np.ndarray      # (n, 3) unit vectors to the bonded atoms
    second: np.ndarray          # (m, 3) unit vectors from the only neighbour to its others
    operations: np.ndarray      # of the whole group
    fixing: np.ndarray          # the operations that leave the atom in place


def orbit_character(position, operations, tol=10 * sym.MERGE_TOL):
    """Returns how many images of ``position`` each operation leaves in place."""
    images = operations @ position
    size = np.sum(np.linalg.norm(images - position, axis=1) < tol)     # of the site group
    moved = np.einsum('gij,hj->ghi', operations, images)
    return np.sum(np.linalg.norm(moved - images, axis=2) < tol, axis=1) / size


def same_irreps(a, b, operations):
    """Returns whether the orbits of two positions span the same irreps."""
    return np.allclose(orbit_character(a, operations), orbit_character(b, operations))


def default_direction(neighbours, right, up):
    """Returns a sensible direction for the next bond, away from ``neighbours``;
    ``right`` and ``up`` (of the screen) decide where nothing else does."""
    if not len(neighbours):
        return right
    if len(neighbours) == 1:                # tetrahedral angle, towards up
        u = neighbours[0]
        w = up - (up @ u) * u
        if np.linalg.norm(w) < 1e-3:
            w = right - (right @ u) * u
        return _at_angle(u, pg.unit(w), TETRAHEDRAL_DEGREES)
    away = -np.sum(neighbours, axis=0)
    if np.linalg.norm(away) < 0.2:
        away = np.cross(neighbours[0], neighbours[1])
        if np.linalg.norm(away) < 1e-3:
            away = np.cross(neighbours[0], up)
        if np.linalg.norm(away) < 1e-3:
            away = right
    return pg.unit(away)


def directions(site, bond, up, everywhere=False, between=True):
    """Returns the directions a new bond of length ``bond`` snaps to, (n, 3) unit vectors.
    ``everywhere``: also those that reach symmetry elements the atom is not on.
    ``between``: where they are few, also directions in between, after the ideal ones."""
    axes, planes = _elements(site.operations)
    own_axes, own_planes = _elements(site.fixing)
    top = max((n for _, n in axes), default=1)
    wanted = [d for axis, _ in axes for d in _reaching(site.position, bond, axis, [axis, -axis])]
    wanted += _bond_directions(site, own_planes, up)
    principal = [(a, n) for a, n in own_axes if n == max(m for _, m in own_axes)]
    if len(principal) == 1 or principal and principal[0][1] == 2:
        for axis, n in principal:
            wanted += _fan(axis, _reference(axis, own_axes, own_planes, site.neighbours), n)
    for normal in planes if everywhere else [] if own_axes else own_planes:
        in_plane = [a for a, _ in axes if abs(a @ normal) < 1e-6]
        start = in_plane[0] if in_plane else _perpendicular_part(site.position, normal)
        if start is None:
            start = pg.perpendicular(normal)
        wanted += _reaching(site.position, bond, normal, _fan(normal, start, max(top, 2)),
                            plane=True)
    if not wanted:                          # a lone atom without symmetry
        right = pg.perpendicular(up)
        wanted = [*_fan(right, up, 3), *_fan(up, right, 3)]
    kept = _add_distinct([], wanted, site.neighbours)
    if between and len(kept) < ENOUGH:
        kept = _add_distinct(kept, _in_between(kept), site.neighbours)
    return np.array(kept).reshape(-1, 3)


def outwards(site, element, others, fallback):
    """Returns the position of a new ``element`` atom on the same kind of site as the atom:
    further out from the centre, one bond length beyond it and beyond the atoms in the way.
    ``others``: [(element, position)] of all atoms; ``fallback``: the direction to prefer
    for an atom at the centre.  Returns None if its site is a single point."""
    x = site.position
    if np.linalg.norm(x) > 1e-3:
        out = pg.unit(x)
    else:
        projector = sym.fixed_projector(site.fixing)
        if np.trace(projector) < 0.5:
            return None
        out = projector @ fallback
        if np.linalg.norm(out) < 1e-3:      # the longest column lies in the element
            out = projector[:, np.linalg.norm(projector, axis=0).argmax()]
        out = pg.unit(out)
    radius = covalent_radius(element)
    distance = covalent_radius(site.element) + radius
    reach = [(p - x, covalent_radius(e) + radius) for e, p in others]
    while True:
        beyond = max((v @ out + bond for v, bond in reach
                      if np.linalg.norm(v - distance * out) < OVERLAP * bond), default=0.0)
        if beyond <= distance + 1e-6:
            break
        distance = beyond
    new = x + distance * out
    return new if same_irreps(x, new, site.operations) else None


# ---------------------------------------------------------------- directions
def _add_distinct(kept, wanted, bonds):
    """Returns ``kept`` and those of ``wanted`` that are new and not crowded by a bond."""
    kept = list(kept)
    for d in wanted:
        if all(d @ u < CROWDED for u in bonds) and all(d @ k < SAME_DIRECTION for k in kept):
            kept.append(d)
    return kept


def _in_between(ways):
    """Returns directions dividing the arcs between neighbours evenly
    (neighbours: no other direction is closer to the middle of their arc)."""
    out = []
    for a, b in combinations(ways, 2):
        gap = np.arccos(np.clip(a @ b, -1, 1))
        middle = a + b
        if gap > np.radians(170) or max(w @ middle for w in ways) > a @ middle + 1e-6:
            continue
        parts = min(4, round(np.degrees(gap) / GAP))
        out += [(np.sin((1 - t) * gap) * a + np.sin(t * gap) * b) / np.sin(gap)
                for t in np.arange(1, parts) / parts]
    return out


def _elements(operations):
    """Returns (axes, planes): [(unit vector, order n)], highest order first, and [normal]."""
    axes, planes = [], []
    for g in operations:
        proper = np.linalg.det(g) > 0
        if proper and np.trace(g) < 3 - 1e-6:
            axis = pg.unit(_longest_column(sym.fixed_projector(pg.powers(g))))
            for entry in axes:
                if abs(entry[0] @ axis) > 1 - 1e-6:
                    entry[1] += 1           # Cn has n - 1 rotations besides E
                    break
            else:
                axes.append([axis, 2])
        elif not proper and abs(np.trace(g) - 1) < 1e-6:
            planes.append(pg.unit(_longest_column(np.eye(3) - g)))
    return sorted(((a, n) for a, n in axes), key=lambda entry: -entry[1]), planes


def _longest_column(matrix):
    return matrix[:, np.linalg.norm(matrix, axis=0).argmax()]


def _at_angle(u, w, degrees):
    """Returns the direction at an angle from u, turned towards w (perpendicular to u)."""
    t = np.radians(degrees)
    return np.cos(t) * u + np.sin(t) * w


def _fan(axis, start, n):
    """Returns the directions perpendicular to ``axis`` in steps of 360°/n/4 from ``start``."""
    return [pg.rotation(axis, 2 * np.pi * k / (4 * n)) @ start for k in range(4 * n)]


def _perpendicular_part(v, axis):
    """Returns the unit vector along the part of v perpendicular to ``axis``, or None."""
    w = v - (v @ axis) * axis
    return pg.unit(w) if np.linalg.norm(w) > 1e-3 else None


def _reference(axis, axes, planes, neighbours):
    """Returns where the fan around ``axis`` starts: a plane through the axis,
    another axis, a bond, or anything."""
    for normal in planes:
        if abs(normal @ axis) < 1e-6:
            return np.cross(normal, axis)
    for v in [*(a for a, _ in axes), *neighbours]:
        w = _perpendicular_part(v, axis)
        if w is not None:
            return w
    return pg.perpendicular(axis)


def _reaching(position, bond, vector, wanted, plane=False):
    """Returns the directions whose bond ends on the element through the centre along
    ``vector`` (an axis, or with ``plane`` the plane normal to it),
    going the ``wanted`` ways within it; none if it is out of reach."""
    along = (position @ vector) * vector
    foot = position - along if plane else along
    height = np.linalg.norm(foot - position)
    if height >= bond:
        return []
    within = np.sqrt(bond ** 2 - height ** 2)
    return [(foot + within * w - position) / bond for w in wanted]


def _bond_directions(site, planes, up):
    """Returns the ideal directions of the next bond, given the present ones."""
    bonds = site.neighbours
    if len(bonds) == 0:
        return []
    opposite = [-u for u in bonds]
    if len(bonds) == 1:
        u = bonds[0]
        # azimuth 0: eclipses a bond of the neighbour (syn), else a mirror plane, else up
        ways = [_perpendicular_part(v, u) for v in site.second]
        ways += [np.cross(n, u) for n in planes if abs(n @ u) < 1e-6]
        ways += [_perpendicular_part(up, u), pg.perpendicular(u)]
        start = next(w for w in ways if w is not None)

        def around(degrees, step):
            return [_at_angle(u, pg.rotation(u, np.radians(t)) @ start, degrees)
                    for t in range(0, 360, step)]
        square = around(90, 90) if capacity(site.element) > 4 else []
        return opposite + around(TETRAHEDRAL_DEGREES, 60) + around(120, 180) + square
    out = []
    total = np.sum(bonds, axis=0)
    if np.linalg.norm(total) > 0.2:
        out.append(-pg.unit(total))
    pairs = [(u, v, np.cross(u, v)) for u, v in combinations(bonds[:4], 2)]
    pairs = [(u, v, pg.unit(n)) for u, v, n in pairs if np.linalg.norm(n) > 0.05]
    if len(bonds) == 2:                     # the two other corners of a tetrahedron
        for u, v, normal in pairs:
            half = pg.unit(u + v)
            c = 1 / 3 / (half @ u)
            if c < 1:
                out += [-c * half + s * np.sqrt(1 - c * c) * normal for s in (1, -1)]
    return out + opposite + [s * n for _, _, n in pairs for s in (1, -1)]
