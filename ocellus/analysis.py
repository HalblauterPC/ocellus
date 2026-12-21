"""Symmetry analysis of a molecule: groups, frame, orbits, site groups, irreps.

Qray's names (plan question 12): the **electronic group** sees positions and
ghost flags; the **description group** also tells isotopes apart, and is the
group the geometry is written in (Qray's ``group``).  The user may describe the
geometry in any subgroup of the highest description group that fits a
standard frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import displacement
from . import pointgroups as pg
from . import symmetry as sym

# Rotations by π about x, y, z (and the identity).  They map every standard
# group onto itself, so F and D @ F are equally good standard frames.
INFINITE_GROUPS = ('Kh', 'D∞h', 'C∞v')
SIGN_FLIPS = [np.diag(d) for d in ((1, 1, 1.), (1, -1, -1.), (-1, 1, -1.), (-1, -1, 1.))]


@dataclass
class Analysis:
    electronic_group: str = 'C1'
    highest_description_group: str = 'C1'
    description_group: str = 'C1'                 # the chosen one
    group_choices: list = field(default_factory=lambda: ['C1'])
    frame_count: int = 1                          # equivalent standard frames
    frame: np.ndarray = field(default_factory=lambda: np.eye(3))  # rows: standard x, y, z
    centre: np.ndarray = field(default_factory=lambda: np.zeros(3))
    operations: np.ndarray | None = None          # description group, current coordinates
    perms: np.ndarray | None = None               # atom permutation per operation
    orbit: np.ndarray | None = None               # orbit number per atom
    unique: list = field(default_factory=list)    # representative atom of each orbit
    site_group: list = field(default_factory=list)    # per atom
    orbit_irreps: list = field(default_factory=list)  # per atom: its orbit's displacements
    valid: bool = True
    message: str = ''


def analyze(atoms, tol=0.1, chosen_group=None, frame_index=0, locked_group=None):
    """Analyse ``atoms`` (a list of Atom).

    locked_group: the positions are already exact and in this group's standard
    frame, centred at the origin (the molecule's locked mode).
    """
    result = Analysis()
    if not atoms:
        if locked_group:        # an empty molecule locked to a group, ready for atoms
            result.highest_description_group = result.description_group = locked_group
            result.group_choices = [locked_group]
            result.operations = pg.standard_operations(locked_group)
            result.perms = np.zeros((len(result.operations), 0), int)
        return result
    positions = np.array([a.position for a in atoms])
    description_labels = [a.label for a in atoms]
    result.centre = positions.mean(0)
    centred = positions - result.centre
    electronic_labels = [a.electronic_label for a in atoms]
    electronic = sym.detect_group(centred, electronic_labels, tol)
    result.electronic_group = electronic[0]
    # without isotopes and ghosts both groups are the same: detect once
    same = electronic if electronic_labels == description_labels else None
    if locked_group:
        result.highest_description_group = result.description_group = locked_group
        result.group_choices = [locked_group]
        result.centre = np.zeros(3)
        centred = positions
        operations = pg.standard_operations(locked_group)
    else:
        operations = _choose_group_and_frame(result, centred, description_labels, tol,
                                             chosen_group, frame_index, same)
    result.operations = operations
    perms = sym.permutations(centred, description_labels, operations, 2.5 * tol)
    if perms is None:
        result.valid = False
        result.message = 'geometry does not match the group within the tolerance'
        result.orbit = np.arange(len(atoms))
        result.unique = list(range(len(atoms)))
        result.site_group = ['?'] * len(atoms)
        result.orbit_irreps = [''] * len(atoms)
        return result
    result.perms = perms
    result.orbit = sym.orbits(perms)
    symmetrized = sym.symmetrize(centred, perms, operations)
    _site_groups_and_irreps(result)
    if not locked_group:
        shift = _origin_shift(result, symmetrized)
        result.centre = result.centre + shift
        symmetrized = symmetrized - shift
        flips = SIGN_FLIPS
    else:
        flips = SIGN_FLIPS[:1]
    _choose_representatives(result, symmetrized, flips)
    return result


def _choose_group_and_frame(result, centred, labels, tol, chosen_group, frame_index,
                            detected=None):
    highest, highest_ops = detected or sym.detect_group(centred, labels, tol)
    result.highest_description_group = highest
    infinite = highest in INFINITE_GROUPS
    if infinite:
        # highest_ops is only the abelian stand-in (D2h or C2v): test every
        # group directly, so a lone atom takes Td and a linear molecule D6h
        fitting = _fitting_frames_infinite(centred, labels, tol)
        choices = list(fitting)
        default = pg.name_group(highest_ops)
    else:   # every standard group that fits into the highest one
        choices = [name for name in pg.group_names()
                   if len(highest_ops) % len(pg.standard_operations(name)) == 0
                   and pg.find_frames(highest_ops, name, first=True)]
        default = highest
    result.group_choices = choices or ['C1']
    for name in (chosen_group, default, result.group_choices[0]):
        if name in result.group_choices:
            result.description_group = name
            break
    if infinite:
        frames = list(fitting.get(result.description_group, [np.eye(3)]))
    else:
        frames = pg.find_frames(highest_ops, result.description_group) or [np.eye(3)]
    result.frame_count = len(frames)
    # frame 0 is the one closest to the current orientation
    frames.sort(key=lambda f: -max(np.trace(d @ f) for d in SIGN_FLIPS))
    result.frame = frames[frame_index % len(frames)]
    return np.array([result.frame.T @ m @ result.frame
                     for m in pg.standard_operations(result.description_group)])


def _fitting_frames_infinite(centred, labels, tol):
    """{group: frames} for a lone atom (any frame) or a linear molecule, whose
    groups are the finite subgroups of D∞h or C∞v.  Two frames cover them: the
    axis along z (Cn, Cnv, Dnh, ...) and along x (a C2 perpendicular to it, a
    plane containing it)."""
    if len(centred) < 2:
        frames = [np.eye(3)]
    else:
        axis = pg.sign_normalized(np.linalg.svd(centred)[2][0])
        other = pg.unit(np.cross(axis, pg.X_AXIS if abs(axis[0]) < 0.9 else pg.Y_AXIS))
        frames = [np.array([other, np.cross(axis, other), axis]),
                  np.array([axis, other, np.cross(axis, other)])]
    matcher = sym.AtomMatcher(centred, labels, tol)
    fitting = {}
    for name in pg.group_names():
        found = [f for f in frames
                 if all(matcher.is_symmetry(f.T @ g @ f) for g in pg.standard_generators(name))]
        if found:
            fitting[name] = found
    return fitting


def _site_groups_and_irreps(result):
    """Site group of each atom, and the irreps its orbit's displacements span
    (each totally symmetric one is a coordinate that keeps the group)."""
    n = len(result.orbit)
    result.site_group, result.orbit_irreps = [''] * n, [''] * n
    for k in range(result.orbit.max() + 1):
        members = np.where(result.orbit == k)[0]
        stabiliser = [g for g, p in zip(result.operations, result.perms)
                      if p[members[0]] == members[0]]
        site = pg.name_group(stabiliser)
        irreps = displacement.decompose(result.description_group, result.operations,
                                        result.perms, members)
        for i in members:
            result.site_group[i], result.orbit_irreps[i] = site, irreps


def _origin_shift(result, symmetrized):
    """If the group leaves a line or plane fixed (Cn, Cnv, Cs), the centroid is
    not the only choice of origin: put the most central atom on all symmetry
    elements there (C in CH3D, O in H2O)."""
    on_all_elements = [i for i, s in enumerate(result.site_group)
                       if s == result.description_group]
    stacked = np.vstack([g - np.eye(3) for g in result.operations])
    _, singular, vt = np.linalg.svd(stacked)
    free = vt[np.sum(singular > 1e-6):]          # directions every operation fixes
    if not len(free) or not on_all_elements:
        return np.zeros(3)
    central = min(on_all_elements, key=lambda i: np.linalg.norm(symmetrized[i]))
    return free.T @ (free @ symmetrized[central])


def _choose_representatives(result, symmetrized, flips):
    """Pick the representative of each orbit and the axis signs of the frame:
    the image with the most zero coordinates, then the most positive ones."""
    def score(v):
        zeros = int(np.sum(np.abs(v) < 1e-4))
        positive = int(np.sum(v > 1e-4))
        return (zeros, positive, tuple(int(c >= -1e-4) for c in v), *v)

    best = None
    for flip in flips:
        frame = flip @ result.frame
        coords = symmetrized @ frame.T
        reps = [max(np.where(result.orbit == k)[0], key=lambda i: score(coords[i]))
                for k in range(result.orbit.max() + 1)]
        positives = [score(coords[r])[1] for r in reps]
        key = (sum(positives), positives, round(float(np.trace(frame)), 6))
        if best is None or key > best[0]:
            best = (key, frame, reps)
    _, result.frame, reps = best
    result.unique = sorted(int(r) for r in reps)


def standard_coordinates(positions, result):
    """Symmetrised positions in the standard frame of the description group."""
    centred = np.asarray(positions, float) - result.centre
    if result.perms is not None:
        centred = sym.symmetrize(centred, result.perms, result.operations)
    coords = centred @ result.frame.T
    coords[np.abs(coords) < 5e-7] = 0.0
    return coords
