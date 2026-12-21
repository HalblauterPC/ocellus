"""Symmetry of a set of atoms: detection, atom permutations, orbits, expansion.

Positions are rows of an (n, 3) array, relative to the symmetry centre (the
centroid, which every operation fixes).  Atoms are told apart by their labels:
Atom.electronic_label for the electronic group, Atom.label for the description
group (Qray plan question 12).
"""
from __future__ import annotations

import numpy as np

from . import pointgroups as pg

# Plan question 11: with the group given, coinciding images merge; images that
# nearly coincide are input errors.  Qray has not fixed these numbers yet.
MERGE_TOL = 1e-3    # Å: an atom this close to a symmetry element lies on it
NEAR_MISS = 0.5     # Å: two distinct nuclei this close are an input error


def label_ids(labels):
    """Small integers per distinct label, in order of first appearance."""
    ids = {}
    return np.array([ids.setdefault(lab, len(ids)) for lab in labels])


class AtomMatcher:
    """Finds the atom permutation an operation induces, if it is a symmetry."""

    def __init__(self, positions, labels, tol):
        self.positions = np.asarray(positions, float)
        self.tol = tol
        ids = label_ids(labels)
        self.same_label = ids[:, None] == ids[None, :]
        # a few atoms of the rarest label reject most candidate operations quickly
        counts = np.bincount(ids)
        self.probe = np.where(ids == np.argmin(counts))[0][:4]

    def _nearest(self, rows, matrix):
        """For the given atoms: index of the nearest equal atom after ``matrix``, and distance."""
        moved = self.positions[rows] @ matrix.T
        dist = np.linalg.norm(moved[:, None] - self.positions[None], axis=2)
        dist = np.where(self.same_label[rows], dist, np.inf)
        nearest = dist.argmin(1)
        return nearest, dist[np.arange(len(nearest)), nearest]

    def permutation(self, matrix, tol=None):
        """perm[i] = image of atom i, or None if ``matrix`` is no symmetry."""
        nearest, dist = self._nearest(slice(None), matrix)
        return nearest if dist.max() <= (self.tol if tol is None else tol) else None

    def is_symmetry(self, matrix):
        if self._nearest(self.probe, matrix)[1].max() > self.tol:
            return False
        return self.permutation(matrix) is not None


def is_linear(positions, tol):
    if len(positions) < 2:
        return True
    centred = positions - positions.mean(0)
    direction = np.linalg.svd(centred)[2][0]
    off_axis = centred - np.outer(centred @ direction, direction)
    return np.linalg.norm(off_axis, axis=1).max() < tol


def _candidate_directions(positions, ids, tol):
    """Directions that may carry an axis or a plane normal: atoms, sums,
    differences and cross products of equal atoms, and the principal axes."""
    raw = [p for p in positions if np.linalg.norm(p) > tol]
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            if ids[i] != ids[j]:
                continue
            a, b = positions[i], positions[j]
            if np.linalg.norm(a + b) > tol:
                raw.append(a + b)
            raw.append(a - b)
            cross = np.cross(a, b)
            if np.linalg.norm(cross) > tol * max(1.0, np.linalg.norm(a)):
                raw.append(cross)
    raw += list(np.linalg.eigh(positions.T @ positions)[1].T)
    kept = np.zeros((0, 3))
    for r in raw:
        norm = np.linalg.norm(r)
        if norm > 1e-8 and (not len(kept) or np.abs(kept @ (r / norm)).max() <= 0.9995):
            kept = np.vstack([kept, r / norm])
    return kept


def detect_operations(positions, labels, tol=0.1):
    """Symmetry operations of centred, non-linear positions (a closed group)."""
    positions = np.asarray(positions, float)
    matcher = AtomMatcher(positions, labels, tol)
    found = [np.eye(3)]
    if matcher.is_symmetry(pg.INVERSION):
        found.append(pg.INVERSION)
    for d in _candidate_directions(positions, label_ids(labels), tol):
        if matcher.is_symmetry(pg.reflection(d)):
            found.append(pg.reflection(d))
        for n in range(pg.MAX_AXIS_ORDER, 1, -1):          # highest Cn only
            if matcher.is_symmetry(pg.proper_rotation(d, n)):
                found.append(pg.proper_rotation(d, n))
                break
        for n in (12, 10, 8, 6, 4):                         # highest Sn only
            if n <= 2 * pg.MAX_AXIS_ORDER and matcher.is_symmetry(pg.improper_rotation(d, n)):
                found.append(pg.improper_rotation(d, n))
                break
    elements = {}       # (permutation, proper): distinct, bijective only
    for g in found:
        p = matcher.permutation(g, 1.5 * tol)
        if p is not None and len(set(p.tolist())) == len(p):
            elements.setdefault((tuple(p.tolist()), bool(np.linalg.det(g) > 0)), None)
    elements = list(elements)
    group = exact_group(positions, elements, 1.5 * tol)
    if group is None:   # some operations don't fit together: add them one by one
        kept, closed = elements[:1], set(_close_elements(elements[:1]))
        for e in elements[1:]:
            if e not in closed and exact_group(positions, kept + [e], 1.5 * tol) is not None:
                kept.append(e)
                closed = set(_close_elements(kept))
        group = exact_group(positions, kept, 1.5 * tol)
    return group


def _close_elements(elements, limit=240):
    """Close (permutation, proper) pairs under composition: exact, no drift.
    g x_i = x_p(i), so the product g h has the permutation p_g[p_h]."""
    group = {(tuple(range(len(elements[0][0]))), True)}
    group |= {(tuple(int(i) for i in p), bool(proper)) for p, proper in elements}
    if len(group) > limit:
        return None
    frontier = list(group)
    while frontier:
        new = []
        for p, a in frontier:
            for q, b in list(group):
                for product in ((tuple(p[i] for i in q), a == b), (tuple(q[i] for i in p), a == b)):
                    if product not in group:
                        group.add(product)
                        new.append(product)
                        if len(group) > limit:      # wrong permutations: a huge group
                            return None
        frontier = new
    return sorted(group, key=lambda e: (e[0] != tuple(range(len(e[0]))), not e[1]))


def _procrustes(x, y, proper):
    """The orthogonal matrix R (det +1 if ``proper``, else -1) that maps the rows
    of x closest onto those of y (least squares)."""
    u, _, vt = np.linalg.svd(y.T @ x)
    if (np.linalg.det(u @ vt) > 0) != proper:
        u[:, -1] *= -1                  # the smallest singular value's direction
    return u @ vt


def exact_group(positions, elements, tol, sweeps=4):
    """Exact operations of noisy, centred, non-linear positions, from atom
    permutations with their properness (elements: [(perm, proper)]).  The
    permutations are closed into a group combinatorially; each gets the
    orthogonal matrix that fits it best (Procrustes) on the symmetrized
    positions, which a few sweeps make exactly symmetric.  None if the group
    is too large or an operation moves an atom more than ``tol``."""
    if not elements:
        return np.eye(3)[None]
    closed = _close_elements(elements)
    if closed is None:
        return None
    positions = np.asarray(positions, float)
    perms = np.array([p for p, _ in closed])
    x = positions
    for _ in range(sweeps):
        ops = np.array([_procrustes(x, x[list(p)], proper) for p, proper in closed])
        x = symmetrize(positions, perms, ops)
    for g, p in zip(ops, perms):
        if np.linalg.norm(positions @ g.T - positions[p], axis=1).max() > tol:
            return None
    return ops


def detect_group(positions, labels, tol):
    """(name, operations) of centred positions.

    Linear molecules are named D∞h or C∞v; their operations are those of the
    largest abelian subgroup (D2h or C2v) with z along the molecular axis.
    """
    positions = np.asarray(positions, float)
    if not is_linear(positions, tol):
        ops = detect_operations(positions, labels, tol)
        return pg.name_group(ops), ops
    if len(positions) < 2:
        z = pg.Z_AXIS
    else:
        z = pg.sign_normalized(np.linalg.svd(positions)[2][0])
    x = pg.unit(np.cross(z, pg.X_AXIS if abs(z[0]) < 0.9 else pg.Y_AXIS))
    frame = np.array([x, np.cross(z, x), z])
    centrosymmetric = (len(positions) > 0 and AtomMatcher(positions, labels, 0.05)
                       .permutation(pg.INVERSION, 0.2) is not None)
    subgroup = 'D2h' if centrosymmetric else 'C2v'
    ops = np.array([frame.T @ m @ frame for m in pg.standard_operations(subgroup)])
    if len(positions) < 2:
        return 'Kh', ops
    return ('D∞h' if centrosymmetric else 'C∞v'), ops


def fit_group(positions, labels, name, tol):
    """Fit group ``name`` exactly to centred positions that are only roughly
    symmetric.  Frames are built from candidate directions (z along one, x
    along a perpendicular one); a frame fits if the group's generators map
    every atom within ``tol`` of an equal one.  Returns (operations, perms) of
    the fitting frame that moves the atoms least, or None."""
    positions = np.asarray(positions, float)
    generators = pg.standard_generators(name)
    standard = pg.standard_operations(name)
    matcher = AtomMatcher(positions, labels, tol)
    directions = _candidate_directions(positions, label_ids(labels), tol)
    best = None
    for z in directions:
        perpendicular = [d for d in directions if abs(np.dot(d, z)) < 0.25]
        for x in perpendicular or [np.cross(z, pg.X_AXIS if abs(z[0]) < 0.9 else pg.Y_AXIS)]:
            x = pg.unit(x - np.dot(x, z) * z)
            frame = np.array([x, np.cross(z, x), z])
            if not all(matcher.is_symmetry(frame.T @ g @ frame) for g in generators):
                continue
            ops = np.array([frame.T @ g @ frame for g in standard])
            perms = permutations(positions, labels, ops, tol)
            if perms is None:
                continue
            moved = np.abs(symmetrize(positions, perms, ops) - positions).max()
            if best is None or moved < best[0]:
                best = (moved, ops, perms)
    return None if best is None else best[1:]


def permutations(positions, labels, operations, tol):
    """One atom permutation per operation, or None if any is no symmetry."""
    matcher = AtomMatcher(positions, labels, tol)
    perms = [matcher.permutation(g) for g in operations]
    return None if any(p is None for p in perms) else np.array(perms)


def orbits(perms):
    """Orbit number of each atom, numbered by the first atom of each orbit."""
    n = perms.shape[1]
    orbit = -np.ones(n, int)
    count = 0
    for i in range(n):
        if orbit[i] < 0:
            orbit[list(set(perms[:, i]))] = count
            count += 1
    return orbit


def symmetrize(positions, perms, operations):
    """Group average: the nearest exactly symmetric positions."""
    positions = np.asarray(positions, float)
    total = np.zeros_like(positions)
    for g, p in zip(operations, perms):
        total += positions[p] @ g      # row form of g⁻¹ x_p(i) = gᵀ x_p(i)
    return total / len(operations)


def project_to_site(position, operations, snap):
    """Snap a point near symmetry elements onto them: while an operation moves
    it by less than ``snap`` (its image is that close), project it onto the
    nearest such element, keeping the ones it already sits on.  The projector
    onto the common element of a set of operations is the mean of the group
    they generate."""
    position = np.asarray(position, float)
    chosen, x = [np.eye(3)], position
    while True:
        moves = [(np.linalg.norm(g @ x - x), k) for k, g in enumerate(operations)]
        near = [(d, k) for d, k in moves if 1e-9 < d < snap]
        if not near:
            return x
        chosen.append(operations[min(near)[1]])
        x = np.mean(pg.close_group(chosen, tol=1e-6), axis=0) @ position


def expand(unique, operations, merge=MERGE_TOL):
    """Generate all atoms from the unique ones.

    unique: [(key, position)].  An atom within ``merge`` of a symmetry element
    is projected onto it first, so its coinciding images become one atom.
    Returns [(key, position, unique_index, operation_index)] in orbit order.
    """
    out = []
    for k, (key, p) in enumerate(unique):
        p = project_to_site(np.asarray(p, float), operations, merge)
        images = []
        for gi, g in enumerate(operations):
            q = g @ p
            if all(np.linalg.norm(q - r) > merge for r in images):
                images.append(q)
                out.append((key, q, k, gi))
    return out


def close_pairs(positions, limit=NEAR_MISS):
    """Index pairs (i, j, distance) of atoms closer than ``limit``."""
    x = np.asarray(positions, float).reshape(-1, 3)
    dist = np.linalg.norm(x[:, None] - x[None], axis=2)
    i, j = np.where(np.triu(dist < limit, 1))
    return [(int(a), int(b), float(dist[a, b])) for a, b in zip(i, j)]
