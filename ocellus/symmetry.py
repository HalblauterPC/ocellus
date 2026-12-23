"""Symmetry of a set of atoms: detection, atom permutations, orbits, expansion.

Positions are rows of an (n, 3) array, relative to the symmetry centre
(the centroid, which every operation fixes).
Atoms are told apart by their labels:
Atom.electronic_label for the electronic group, Atom.label (with the isotope)
for the description group.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

from . import displacement as disp
from . import pointgroups as pg

# Reading unique atoms with a given group: images that coincide are one atom;
# images that nearly coincide are an error in the input.
MERGE_TOL = 1e-3    # Å: an atom this close to a symmetry element lies on it
NEAR_MISS = 0.5     # Å: two distinct nuclei this close are an input error
LOOSE = 6           # times the tolerance: an operation aligned on two noisy atoms only
                    # can miss the others by a few tolerances
BATCH_ENTRIES = 2 ** 20     # atom pairs times operations compared at once (8 MB)


def label_ids(labels):
    """Returns small integers per distinct label, in order of first appearance."""
    ids = {}
    return np.array([ids.setdefault(lab, len(ids)) for lab in labels])


class AtomMatcher:
    """An atom matcher: the atom permutation an operation induces, if it is a symmetry."""

    def __init__(self, positions, labels, tol):
        self.positions = np.asarray(positions, float)
        self.tol = tol
        ids = label_ids(labels)
        self.same_label = ids[:, None] == ids[None, :]
        # a few atoms of the rarest label reject most candidate operations quickly,
        # some from all over the molecule nearly all the others
        counts = np.bincount(ids)
        self.probe = np.where(ids == np.argmin(counts))[0][:4]
        self.spread = np.unique(np.linspace(0, len(ids) - 1, 32).astype(int))
        self._find_shells(ids)

    def _find_shells(self, ids):
        """Finds per atom its shell: the equal atoms about as far from the centre.
        An operation keeps that distance, so an equal atom within LOOSE tol of an image
        is in the shell."""
        radius = np.linalg.norm(self.positions, axis=1)
        reach = LOOSE * self.tol + 1e-9
        gap = 2 * reach + radius.max(initial=0) + 1        # keeps the labels apart
        key = ids * gap + radius
        order = np.argsort(key)
        start = np.searchsorted(key[order], key - reach)
        size = np.searchsorted(key[order], key + reach, side='right') - start
        place = np.arange(size.max(initial=0))
        inside = place < size[:, None]
        self.shell = order[np.where(inside, start[:, None] + place, start[:, None])]
        self.outside = ~inside

    def nearest(self, rows, matrices):
        """Returns, per matrix and given atom, the index of the nearest equal atom after the
        (orthogonal) matrix, and the distance.  Beyond LOOSE tol the nearest one
        may be another than that."""
        start, shell = self.positions[rows], self.shell[rows]
        around = self.positions[shell]                      # (atom, place, xyz)
        half_square = 0.5 * np.sum(around ** 2, axis=2)
        half_square[self.outside[rows]] = np.inf
        moved = start @ np.swapaxes(matrices, 1, 2)
        index = np.empty((len(matrices), len(start)), int)
        step = max(1, BATCH_ENTRIES // max(shell.size, 1))
        for k in range(0, len(matrices), step):
            # |x - y|² = |x|² + |y|² - 2 x·y: the nearest y has the largest x·y - |y|²/2
            closeness = around @ moved[k:k + step].transpose(1, 2, 0) - half_square[..., None]
            index[k:k + step] = np.take_along_axis(shell, closeness.argmax(1), axis=1).T
        return index, np.linalg.norm(moved - self.positions[index], axis=2)

    def permutations(self, matrices):
        """Returns perms[g, i] = image of atom i under matrix g,
        or None if any matrix is no symmetry."""
        nearest, dist = self.nearest(slice(None), np.asarray(matrices))
        return nearest if dist.max() <= self.tol else None

    def worst_distances(self, rows, matrices):
        """Returns, per matrix, how far it takes the worst of the given atoms from an equal one."""
        moved = self.positions[rows] @ np.swapaxes(matrices, 1, 2)
        worst = np.zeros(len(matrices))
        for k, row in enumerate(rows):
            equal = self.positions[self.same_label[row]]
            dist = np.linalg.norm(moved[:, k, None] - equal, axis=2)
            worst = np.maximum(worst, dist.min(1))
        return worst

    def is_symmetry(self, matrix):
        if self.nearest(self.probe, matrix[None])[1].max() > self.tol:
            return False
        return self.permutations(matrix[None]) is not None


def is_linear(positions, tol):
    if len(positions) < 2:
        return True
    centred = positions - positions.mean(0)
    direction = np.linalg.svd(centred)[2][0]
    off_axis = centred - np.outer(centred @ direction, direction)
    return np.linalg.norm(off_axis, axis=1).max() < tol


def _candidate_operations(positions, same_label, tol):
    """Returns the orthogonal matrices that may be symmetries of centred, non-linear positions.

    An operation keeps every atom's label and distance from the centre,
    and it is fixed, up to a reflection, by the images of two atoms.
    So two atoms with few possible images give all operations,
    without a search over directions."""
    radius = np.linalg.norm(positions, axis=1)
    images = same_label & (np.abs(radius[:, None] - radius) <= tol)     # row i: where i can go
    count = images.sum(1)
    # noise turns the operation least if the two span a large triangle with the centre
    dots = positions @ positions.T
    area = np.sqrt(np.maximum(np.outer(radius, radius) ** 2 - dots ** 2, 0))
    cost = np.where(area >= area.max() / 2, np.outer(count, count), np.inf)
    a, b = np.unravel_index(np.argmin(cost), cost.shape)
    if radius[a] < radius[b]:
        a, b = b, a                     # the outer atom sets the first axis
    i, j = np.where(np.outer(images[a], images[b]))
    apart = np.linalg.norm(positions[i] - positions[j], axis=1)
    keep = np.abs(apart - np.linalg.norm(positions[a] - positions[b])) <= 2 * tol
    keep &= area[i, j] > 1e-6
    start = _triangle_frames(positions[[a]], positions[[b]])[0]
    end = _triangle_frames(positions[i[keep]], positions[j[keep]]).transpose(0, 2, 1)
    return np.concatenate([end @ start, end @ np.diag([1, 1, -1.]) @ start])


def _triangle_frames(p, q):
    """Returns, for each pair of rows, the axes (as rows) along p,
    in the plane of p and q, and normal to it."""
    x = p / np.linalg.norm(p, axis=1)[:, None]
    z = np.cross(p, q)
    z /= np.linalg.norm(z, axis=1)[:, None]
    return np.stack([x, np.cross(z, x), z], axis=1)


def detect_operations(positions, labels, tol=0.1, known=None):
    """Returns the symmetry operations of centred, non-linear positions (a closed group).

    known: operations of a group the positions have exactly.  Only candidates beyond them
    are tested on all atoms; without any, ``known`` itself is returned."""
    positions = np.asarray(positions, float)
    matcher = AtomMatcher(positions, labels, tol)
    candidates = _candidate_operations(positions, matcher.same_label, tol)
    if known is not None:
        apart = np.abs(candidates[:, None] - known).max((2, 3)).min(1)
        candidates = candidates[apart > 1e-6]
    for rows in (matcher.probe, matcher.spread):
        candidates = candidates[matcher.worst_distances(rows, candidates) <= LOOSE * tol]
    if known is None:
        elements = _matching_elements(matcher, candidates)
    else:
        if not len(candidates):
            return known
        perms, _ = matcher.nearest(slice(None), known)
        have = [_signed_permutation(p, d > 0) for p, d in zip(perms, np.linalg.det(known))]
        more = _matching_elements(matcher, candidates, have)
        if not more:
            return known
        elements = have + more
    group = exact_group(positions, elements, 1.5 * tol)
    if group is None:   # some operations don't fit together: add them one by one
        kept, closed = [], set()
        for e in elements:
            if (e.tobytes() not in closed
                    and exact_group(positions, kept + [e], 1.5 * tol) is not None):
                kept.append(e)
                closed = {c.tobytes() for c in _close_elements(kept)}
        group = exact_group(positions, kept, 1.5 * tol)
    return group


def _matching_elements(matcher, candidates, have=()):
    """Returns the signed permutations of the candidate operations that, refined on all atoms,
    are symmetries; the best first.  Those in ``have`` are left out."""
    if not len(candidates):
        return []
    positions, tol = matcher.positions, matcher.tol
    proper = np.linalg.det(candidates) > 0
    nearest, _ = matcher.nearest(slice(None), candidates)
    have = {e.tobytes() for e in have}
    for _ in range(3):                  # refine the matrices on all atoms
        # the images fix the refined matrix: many candidates are the same operation
        nearest, proper = _distinct(nearest, proper)
        new = [_signed_permutation(p, sign).tobytes() not in have
               for p, sign in zip(nearest, proper)]
        nearest, proper = nearest[new], proper[new]
        if not len(nearest):
            return []
        candidates = _procrustes(positions, positions[nearest], proper)
        nearest, distance = matcher.nearest(slice(None), candidates)
    found = {}          # signed permutation -> how far it misses
    for perm, sign, miss in zip(nearest, proper, distance.max(1)):
        if miss <= tol and len(np.unique(perm)) == len(perm):
            element = _signed_permutation(perm, sign)
            if (element.tobytes() not in have
                    and _element_order(element) <= (1 if sign else 2) * pg.MAX_AXIS_ORDER):
                found[element.tobytes()] = (miss, element)
    return [e for _, e in sorted(found.values(), key=lambda f: f[0])]


def _distinct(nearest, proper):
    """Returns the distinct rows of (image indices, proper), in order of first appearance."""
    _, first = np.unique(np.column_stack([nearest, proper]), axis=0, return_index=True)
    first.sort()
    return nearest[first], proper[first]


def _signed_permutation(perm, proper):
    """Returns an operation as one integer array:
    the atom permutation followed by two entries that an improper operation swaps.
    The product g h is g[h]."""
    n = len(perm)
    return np.append(perm, [n, n + 1] if proper else [n + 1, n])


def _element_order(element):
    identity, power, order = np.arange(len(element)), element, 1
    while not np.array_equal(power, identity):
        power, order = power[element], order + 1
        if order > 2 * pg.MAX_AXIS_ORDER:
            break
    return order


def _close_elements(elements, limit=240):
    """Closes signed permutations under composition: exact, no drift.
    Returns them as rows, the identity first, or None above ``limit``."""
    generators = np.array(elements)
    frontier = [np.arange(generators.shape[1])]
    group = {frontier[0].tobytes(): frontier[0]}
    while frontier:
        products = np.array(frontier)[:, generators].reshape(-1, generators.shape[1])
        frontier = []
        for product in products:
            key = product.tobytes()
            if key not in group:
                group[key] = product
                frontier.append(product)
        if len(group) > limit:      # wrong permutations: a huge group
            return None
    return np.array(list(group.values()))


def _procrustes(x, y, proper):
    """Returns, per operation, the orthogonal matrix R (det +1 where ``proper``, else -1)
    that maps the rows of x closest onto those of y[operation] (least squares)."""
    u, _, vt = np.linalg.svd(np.swapaxes(y, 1, 2) @ x)
    wrong = (np.linalg.det(u @ vt) > 0) != proper
    u[wrong, :, -1] *= -1               # the smallest singular value's direction
    return u @ vt


def exact_group(positions, elements, tol, sweeps=4):
    """Returns the exact operations of noisy, centred, non-linear positions from signed
    permutations, or None if their group is too large or an operation misses an
    atom by more than ``tol``.
    Each gets the orthogonal matrix that fits it best on the symmetrized positions,
    exactly symmetric after a few sweeps."""
    if not len(elements):
        return np.eye(3)[None]
    closed = _close_elements(elements)
    if closed is None:
        return None
    positions = np.asarray(positions, float)
    n = len(positions)
    perms, proper = closed[:, :n], closed[:, n] == n
    x = positions
    for _ in range(sweeps):
        ops = _procrustes(x, x[perms], proper)
        x = symmetrize(positions, perms, ops)
    for g, p in zip(ops, perms):
        if np.linalg.norm(positions @ g.T - positions[p], axis=1).max() > tol:
            return None
    return ops


def detect_group(positions, labels, tol, known=None):
    """Returns (name, operations) of centred positions;
    ``known``: see detect_operations.

    Linear molecules are named D∞h or C∞v;
    their operations are those of the largest abelian subgroup (D2h or C2v)
    with z along the molecular axis.
    """
    positions = np.asarray(positions, float)
    if not is_linear(positions, tol):
        ops = detect_operations(positions, labels, tol, known)
        return pg.name_group(ops), ops
    frame = linear_frames(positions)[0]
    centrosymmetric = (len(positions) > 0 and AtomMatcher(positions, labels, 0.2)
                       .permutations(pg.INVERSION[None]) is not None)
    subgroup = 'D2h' if centrosymmetric else 'C2v'
    ops = frame.T @ pg.standard_operations(subgroup) @ frame
    if len(positions) < 2:
        return 'Kh', ops
    return ('D∞h' if centrosymmetric else 'C∞v'), ops


def linear_frames(positions):
    """Returns the standard frames that cover the finite subgroups of a lone atom (any frame)
    or a linear molecule: the axis along z (Cn, Cnv, Dnh, ...)
    and along x (a C2 perpendicular to it, a plane containing it)."""
    if len(positions) < 2:
        return [np.eye(3)]
    axis = pg.sign_normalized(np.linalg.svd(positions)[2][0])
    other = pg.perpendicular(axis)
    return [np.array([other, np.cross(axis, other), axis]),
            np.array([axis, other, np.cross(axis, other)])]


def fit_group(positions, labels, name, tol):
    """Fits group ``name`` exactly to centred positions that have it within ``tol``.
    Returns (operations, perms) of the frame that moves the atoms least, or None."""
    positions = np.asarray(positions, float)
    if is_linear(positions, tol):
        frames = linear_frames(positions)
    else:
        frames = pg.find_frames(detect_operations(positions, labels, tol), name)
    best = None
    for frame in frames:
        ops = frame.T @ pg.standard_operations(name) @ frame
        perms = permutations(positions, labels, ops, 1.5 * tol)
        if perms is None:
            continue
        moved = np.abs(symmetrize(positions, perms, ops) - positions).max()
        if best is None or moved < best[0]:
            best = (moved, ops, perms)
    return None if best is None else best[1:]


def permutations(positions, labels, operations, tol):
    """Returns one atom permutation per operation, or None if any is no symmetry."""
    return AtomMatcher(positions, labels, tol).permutations(operations)


def orbits(perms):
    """Returns the orbit number of each atom, numbered by the first atom of each orbit."""
    n = perms.shape[1]
    orbit = -np.ones(n, int)
    count = 0
    for i in range(n):
        if orbit[i] < 0:
            orbit[list(set(perms[:, i]))] = count
            count += 1
    return orbit


def symmetrize(positions, perms, operations):
    """Returns the group average: the nearest exactly symmetric positions."""
    positions = np.asarray(positions, float)
    return np.mean(positions[perms] @ operations, axis=0)   # row form of gᵀ x_p(i)


def stabiliser(operations, x, tol=1e-6):
    """Returns the operations that leave the point x where it is, within ``tol``."""
    operations = np.asarray(operations)
    return operations[np.linalg.norm(operations @ x - x, axis=1) < tol]


def fixed_projector(operations):
    """Returns the projector onto the points that every operation of a group leaves fixed:
    a plane, an axis, the centre, or all space for the identity alone."""
    return np.mean(operations, axis=0)


def project_to_site(position, operations, snap):
    """Snaps a point near symmetry elements onto them:
    while an operation moves it by less than ``snap`` (its image is that close),
    projects it onto the nearest such element, keeping the ones it already sits on."""
    position, operations = np.asarray(position, float), np.asarray(operations)
    chosen, x = [np.eye(3)], position
    while True:
        moves = np.linalg.norm(operations @ x - x, axis=1)
        near = np.where((moves > 1e-9) & (moves < snap))[0]
        if not len(near):
            return x
        chosen.append(operations[near[moves[near].argmin()]])
        x = fixed_projector(pg.close_group(chosen, tol=1e-6)) @ position


def expand(unique, operations, merge=MERGE_TOL):
    """Generates all atoms from the unique ones.

    unique: [(key, position)].
    An atom within ``merge`` of a symmetry element is projected onto it first,
    so its coinciding images become one atom.
    Returns [(key, position, unique_index, operation_index)] in orbit order.
    """
    operations = np.asarray(operations)
    out = []
    for k, (key, p) in enumerate(unique):
        p = project_to_site(p, operations, merge)
        images = operations @ p
        # on its site, two images either coincide or are further than ``merge`` apart
        coincide = np.linalg.norm(images[:, None] - images, axis=2) <= merge
        first = np.where(coincide.argmax(1) == np.arange(len(images)))[0]
        out += [(key, images[g], k, int(g)) for g in first]
    return out


def close_pairs(positions, limit=NEAR_MISS):
    """Returns the index pairs (i, j, distance) of atoms closer than ``limit``."""
    x = np.asarray(positions, float).reshape(-1, 3)
    dist = np.linalg.norm(x[:, None] - x[None], axis=2)
    i, j = np.where(np.triu(dist < limit, 1))
    return [(int(a), int(b), float(dist[a, b])) for a, b in zip(i, j)]


# ------------------------------------------------------------------- sites
@dataclass
class Site:
    """A kind of site an orbit can take in a group."""
    element: str            # 'centre', 'C3', 'σv', 'C2′', 'general', ...
    site_group: str
    count: int              # atoms in the orbit
    irreps: str             # Γ of the orbit's displacements
    position: np.ndarray    # where the unique atom goes
    current: bool


SITE_STEPS = (0.6, 0.8, 1.1, 1.5, 2.0, 2.5)  # Å: leaving an element: the first whose images
SITE_SPACING = 0.55     # Å, are this far apart (beyond the 0.5 Å merge distance)


def _directions(free):
    """Returns the unit directions spanning the rows of ``free`` (1, 2 or 3 orthonormal vectors):
    both signs, 72 angles in a plane, 200 points on a sphere."""
    if len(free) == 1:
        return [free[0], -free[0]]
    if len(free) == 2:
        return [np.cos(t) * free[0] + np.sin(t) * free[1]
                for t in np.linspace(0, 2 * np.pi, 72, endpoint=False)]
    k = np.arange(200) + 0.5                    # Fibonacci sphere
    z, phi = 1 - 2 * k / 200, np.pi * (1 + 5 ** 0.5) * k
    r = np.sqrt(1 - z * z)
    return list(np.column_stack([r * np.cos(phi), r * np.sin(phi), z]) @ free)


def _spacing(x, operations):
    """Returns the smallest distance between distinct images of x."""
    d = np.linalg.norm(np.asarray(operations) @ x - x, axis=1)
    return d[d > 1e-6].min(initial=np.inf)


def free_parameters(name, position, tol=1e-6):
    """Returns the coordinates an atom at ``position`` (standard frame of group ``name``)
    can change without leaving its site: [(name, unit vector)],
    an orthonormal basis of the space its site group fixes;
    a coordinate's value is vector · position.
    Names:

    - x, y, z where the site allows it (the z axis: z; the xz plane: x and z)
    - r along any other axis, and in a plane with one Cartesian axis the distance
      from that axis;
       r points towards the atom (r ≥ 0)
    - a, b in any other plane"""
    x = np.asarray(position, float)
    fixed = fixed_projector(stabiliser(pg.standard_operations(name), x, tol))
    values, vectors = np.linalg.eigh((fixed + fixed.T) / 2)
    free = vectors[:, values > 0.5].T                       # rows: orthonormal basis
    axes = np.eye(3)

    def towards_atom(v):
        d = float(v @ x)
        if abs(d) > 1e-9:
            return v * np.sign(d)
        return v * np.sign(v[np.argmax(np.abs(v) > 1e-9)])     # canonical sign

    def cartesian(v):
        k = int(np.argmax(np.abs(v)))
        return k if abs(abs(v[k]) - 1) < 1e-9 else None

    if len(free) == 0:
        return []
    if len(free) == 3:
        return [(c, axes[k]) for k, c in enumerate('xyz')]
    if len(free) == 1:
        k = cartesian(free[0])
        return [('xyz'[k], axes[k])] if k is not None else [('r', towards_atom(free[0]))]
    normal = np.cross(free[0], free[1])
    k = cartesian(normal)
    if k is not None:                                       # a coordinate plane
        return [(c, axes[j]) for j, c in enumerate('xyz') if j != k]
    for k in (2, 0, 1):                                     # a plane holding one axis
        if abs(normal[k]) < 1e-9:
            radial = np.cross(normal, axes[k])
            return [('r', towards_atom(radial / np.linalg.norm(radial))), ('xyz'[k], axes[k])]
    return [('a', free[0]), ('b', free[1])]


@cache
def _element_classes(name):
    """Returns the symmetry elements of group ``name``, equivalent ones together:
    [(kind, [projector onto each element])], with the centre and all space."""
    ops = pg.standard_operations(name)
    headers = {int(i): header.lstrip('0123456789')
               for header, members in pg.labelled_classes(name) for i in members}
    # the centre comes last, so that the axis of C3v is 'C3', not 'centre'
    elements = [(fixed_projector(pg.powers(g)), headers[k]) for k, g in enumerate(ops[1:], 1)]
    elements += [(fixed_projector(ops), 'centre'), (np.eye(3), 'general')]
    classes, seen = [], []

    def is_new(projector):
        if any(np.allclose(projector, q, atol=1e-9) for q in seen):
            return False
        seen.append(projector)
        return True

    for projector, kind in elements:
        if is_new(projector):
            images = ops @ projector @ ops.transpose(0, 2, 1)
            images = [projector] + [p for p in images if is_new(p)]
            dimension = round(np.trace(projector))
            classes.append(({0: 'centre', 3: 'general'}.get(dimension, kind), images))
    return classes


def _step_off(y, projector, operations, outwards):
    """Returns a point near y inside the element of ``projector`` but on no smaller one:
    the shortest of SITE_STEPS whose images are SITE_SPACING apart,
    in the direction of the widest spacing, then ``outwards``.
    Returns None if there is none."""
    dimension = round(np.trace(projector))
    if dimension == 3:
        free = np.eye(3)
    else:
        smaller = fixed_projector(stabiliser(operations, y))
        values, vectors = np.linalg.eigh(projector - smaller)
        free = vectors[:, values > 0.5].T
    directions = _directions(free)
    for length in SITE_STEPS:
        best = None
        for d in directions:
            z = y + length * d
            if round(np.trace(fixed_projector(stabiliser(operations, z)))) != dimension:
                continue
            key = (round(_spacing(z, operations), 6), round(d @ outwards, 6))
            if key[0] > SITE_SPACING and (best is None or key > best[0]):
                best = (key, z)
        if best is not None:
            return best[1]
    return None


def site_choices(name, position):
    """Returns every kind of site of group ``name`` (standard frame) for an atom at
    ``position``, the most symmetric first.
    Each choice moves the atom as little as possible:
    onto the nearest such element, or off a smaller one."""
    ops = pg.standard_operations(name)
    x = np.asarray(position, float)
    here = fixed_projector(stabiliser(ops, x))
    choices = {}
    for kind, projectors in _element_classes(name):
        projector = min(projectors, key=lambda p: np.linalg.norm(x - p @ x))
        y = projector @ x
        site = fixed_projector(stabiliser(ops, y))
        if round(np.trace(site)) < round(np.trace(projector)):      # on a smaller element
            y = _step_off(y, projector, ops, outwards=x)
            if y is None:
                continue
        fixing = stabiliser(ops, y)
        orbit = [q for _, q, _, _ in expand([(None, y)], ops)]
        perms = permutations(orbit, ['X'] * len(orbit), ops, 1e-6)
        current = (np.linalg.norm(y - x) < 1e-9
                   and np.allclose(fixed_projector(fixing), here, atol=1e-9))
        choice = Site(kind, pg.name_group(fixing), len(orbit),
                      disp.decompose(name, ops, perms, range(len(orbit))), y, bool(current))
        key = (kind, choice.site_group, choice.count)
        if key not in choices or (choice.current and not choices[key].current):
            choices[key] = choice
    return sorted(choices.values(), key=lambda c: (c.count, not c.current))
