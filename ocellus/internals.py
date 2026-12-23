"""Internal coordinates and geometry targets solved under symmetry.

One mechanism for setting a measured value and for Relax:
a list of targets (internal coordinate, value, weight) is met in least squares
while the geometry moves only along totally symmetric displacements, x = x0 + S c.
Such a displacement of a symmetric geometry is symmetric itself,
so every step keeps the group exactly.

Internally angles are radians;
``to_display`` and ``from_display`` convert to Å and degrees.
Gradients are the rows of Wilson's B matrix.
Values and gradients are computed for all coordinates of a kind at once.
Equivalent coordinates of an exactly symmetric geometry stay equivalent,
so one of each kind, counted as often as it occurs, stands for all (``one_per_orbit``).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

KINDS = {2: 'distance', 3: 'angle', 4: 'dihedral'}
LINEAR = 1e-6           # sin θ below this: the angle has no defined bending direction


def _norm(v):
    return np.linalg.norm(v, axis=-1)


def _dot(u, v):
    return np.sum(u * v, axis=-1)


def _values(p):
    """Returns the values of m coordinates of one kind from their atoms' positions, (m, k, 3):
    distances (k = 2), angles (3) or dihedrals (4)."""
    if p.shape[1] == 2:
        return _norm(p[:, 0] - p[:, 1])
    if p.shape[1] == 3:
        u, v = p[:, 0] - p[:, 1], p[:, 2] - p[:, 1]
        return np.arctan2(_norm(np.cross(u, v)), _dot(u, v))
    b1, b2, b3 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 1], p[:, 3] - p[:, 2]
    m, n = np.cross(b1, b2), np.cross(b2, b3)
    return np.arctan2(_norm(b2) * _dot(b1, n), _dot(m, n))


def _gradients(p):
    """Returns the gradients of ``_values`` with respect to the k atoms, (m, k, 3);
    zero where undefined (an angle of 0 or 180°, a dihedral with three atoms on a line)."""
    if p.shape[1] == 2:
        u = p[:, 0] - p[:, 1]
        length = _norm(u)[:, None]
        e = u / np.where(length > 0, length, 1)
        return np.stack([e, -e], axis=1)
    if p.shape[1] == 3:
        u, v = p[:, 0] - p[:, 1], p[:, 2] - p[:, 1]
        r1, r2 = (np.maximum(_norm(w), 1e-300)[:, None] for w in (u, v))
        e1, e2 = u / r1, v / r2
        cos, sin = _dot(e1, e2)[:, None], _norm(np.cross(e1, e2))[:, None]
        defined = sin >= LINEAR
        sin = np.where(defined, sin, 1)
        ga = (cos * e1 - e2) / (r1 * sin)
        gc = (cos * e2 - e1) / (r2 * sin)
        return np.stack([ga, -ga - gc, gc], axis=1) * defined[:, None]
    b1, b2, b3 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 1], p[:, 3] - p[:, 2]
    m, n = np.cross(b1, b2), np.cross(b2, b3)
    mm, nn, bb = (_dot(w, w)[:, None] for w in (m, n, b2))
    defined = (mm >= LINEAR ** 2 * bb) & (nn >= LINEAR ** 2 * bb) & (bb > 0)
    mm, nn, bb = (np.where(defined, w, 1) for w in (mm, nn, bb))
    length = np.sqrt(bb)
    g0 = -length / mm * m
    g3 = length / nn * n
    f1, f3 = _dot(b1, b2)[:, None] / bb, _dot(b3, b2)[:, None] / bb
    return np.stack([g0, f3 * g3 - (1 + f1) * g0,       # Blondel and Karplus (1996)
                     f1 * g0 - (1 + f3) * g3, g3], axis=1) * defined[:, None]


def _wrapped(angle):
    """Returns the angle wrapped into (-π, π]."""
    return -((-angle + np.pi) % (2 * np.pi) - np.pi)


@dataclass(frozen=True)
class Internal:
    """A distance (a, b), an angle a-b-c (vertex b) or a dihedral a-b-c-d."""
    atoms: tuple[int, ...]

    def __post_init__(self):
        if len(self.atoms) not in KINDS or len(set(self.atoms)) != len(self.atoms):
            raise ValueError('an internal coordinate needs 2, 3 or 4 different atoms')

    @property
    def kind(self):
        return KINDS[len(self.atoms)]

    @property
    def periodic(self):
        return self.kind == 'dihedral'

    def _points(self, positions):
        return np.array([[positions[i] for i in self.atoms]], float)

    def value(self, positions):
        return float(_values(self._points(positions))[0])

    def gradient(self, positions):
        """Returns the gradient d value / d positions, shape (n atoms, 3); zero where undefined."""
        grad = np.zeros((len(positions), 3))
        grad[list(self.atoms)] = _gradients(self._points(positions))[0]
        return grad

    def difference(self, value, target):
        """Returns value - target;
        dihedrals wrapped into (-π, π]."""
        delta = value - target
        if self.periodic:
            delta = _wrapped(delta)
        return delta

    def to_display(self, value):
        return value if self.kind == 'distance' else float(np.degrees(value))

    def from_display(self, value):
        return value if self.kind == 'distance' else float(np.radians(value))

    @property
    def unit(self):
        return 'Å' if self.kind == 'distance' else '°'


@dataclass(frozen=True)
class Target:
    coordinate: Internal
    value: float            # Å or radians
    weight: float = 1.0
    exact: bool = False     # met first; the others move only where it leaves room

    @property
    def atoms(self):
        return self.coordinate.atoms


@dataclass(frozen=True)
class Straight:
    """a-b-c on a line: the unit vectors from b to a and c cancel.
    Their sum has the length 2 cos(θ/2), close to π - θ in radians,
    and is smooth at its goal,
    where the angle itself has a kink that stalls the solver."""
    atoms: tuple[int, int, int]
    weight: float = 1.0
    value = 0.0
    exact = False


def _project(atoms, gradients, basis):
    """Returns gradients along the columns of ``basis`` (3n, c), (m, c),
    from gradients for the atoms (m, k), (m, k, 3)."""
    rows = np.zeros((len(atoms), basis.shape[1]))
    for k in range(atoms.shape[1]):
        for axis in range(3):
            rows += gradients[:, k, axis, None] * basis[3 * atoms[:, k] + axis]
    return rows


class _Batch:
    """Targets of one kind, as arrays."""

    def __init__(self, targets):
        self.straight = isinstance(targets[0], Straight)
        self.atoms = np.array([t.atoms for t in targets])
        self.value = np.array([t.value for t in targets])
        self.scale = np.sqrt([t.weight for t in targets])

    def _arms(self, positions):
        a, b, c = np.moveaxis(positions[self.atoms], 1, 0)
        for v in (a - b, c - b):
            length = np.maximum(_norm(v), 1e-9)[:, None]
            yield v / length, length

    def errors(self, positions):
        if self.straight:
            (e1, _), (e2, _) = self._arms(positions)
            return (self.scale[:, None] * (e1 + e2)).ravel()
        d = _values(positions[self.atoms]) - self.value
        return self.scale * (_wrapped(d) if self.atoms.shape[1] == 4 else d)

    def rows(self, positions, basis):
        if self.straight:
            d1, d2 = ((np.eye(3) - e[:, :, None] * e[:, None]) / r[:, None]
                      for e, r in self._arms(positions))      # (m, component, xyz)
            gradients = np.stack([d1, -d1 - d2, d2], axis=2).reshape(-1, 3, 3)
            atoms, scale = np.repeat(self.atoms, 3, axis=0), np.repeat(self.scale, 3)
        else:
            gradients = _gradients(positions[self.atoms])
            atoms, scale = self.atoms, self.scale
        return _project(atoms, scale[:, None, None] * gradients, basis)


class Residuals:
    """The weighted residuals of a list of targets, sorted by kind."""

    def __init__(self, targets):
        kinds = {}
        for t in targets:
            kinds.setdefault((type(t), len(t.atoms)), []).append(t)
        self.batches = [_Batch(ts) for ts in kinds.values()]

    def errors(self, positions):
        """Returns the residuals: one per target, three for a Straight."""
        return np.concatenate([np.zeros(0), *(b.errors(positions) for b in self.batches)])

    def rows(self, positions, basis):
        """Returns the gradients of ``errors`` along the columns of ``basis``."""
        return np.vstack([np.zeros((0, basis.shape[1])),
                          *(b.rows(positions, basis) for b in self.batches)])


@dataclass(frozen=True)
class Contacts:
    """Pairs of atoms pushed apart to at least ``minimum`` Å;
    farther apart they do nothing.
    Most of the many pairs are, so only the others get a row."""
    pairs: np.ndarray       # (m, 2) atom indices
    minimum: np.ndarray     # (m,) Å
    weight: float | np.ndarray = 1.0        # of all pairs, or (m,)

    def _too_close(self, positions):
        i, j = self.pairs.T
        vector = positions[i] - positions[j]
        distance = np.linalg.norm(vector, axis=1)
        close = np.where(distance < self.minimum)[0]
        return close, vector[close], distance[close]

    def _scale(self, close):
        return np.sqrt(np.broadcast_to(self.weight, self.minimum.shape)[close])

    def errors(self, positions):
        """Returns the weighted residuals of the pairs that are too close."""
        close, _, distance = self._too_close(positions)
        return self._scale(close) * (distance - self.minimum[close])

    def rows(self, positions, basis):
        """Returns the gradients of ``errors`` along the columns of ``basis``."""
        close, vector, distance = self._too_close(positions)
        gradient = (self._scale(close) / np.where(distance > 0, distance, 1.0))[:, None] * vector
        return _project(self.pairs[close], np.stack([gradient, -gradient], axis=1), basis)


NO_CONTACTS = Contacts(np.zeros((0, 2), int), np.zeros(0))


def symmetric_basis(operations, perms, orbit, free_orbits):
    """Returns S: orthonormal columns (3n, m) spanning the totally symmetric
    displacements of the atoms in ``free_orbits``;
    flattened rows (atom, xyz).
    Moving along them keeps every operation of the group:
    the first atom of an orbit moves on its symmetry element, and its images follow."""
    operations = np.asarray(operations)
    columns = [np.zeros((3 * len(orbit), 0))]
    for k in free_orbits:
        first = np.where(orbit == k)[0][0]
        images, reached_by = np.unique(perms[:, first], return_index=True)
        site = np.mean(operations[perms[:, first] == first], axis=0)    # projector
        values, vectors = np.linalg.eigh((site + site.T) / 2)
        block = np.zeros((len(orbit), 3, 3))
        block[images] = operations[reached_by] / np.sqrt(len(images))
        columns.append(block.reshape(-1, 3) @ vectors[:, values > 0.5])
    return np.hstack(columns)


def one_per_orbit(targets, contacts, perms, orbit):
    """Returns the targets and contacts with one of each set of equivalent ones,
    weighted by how many there are: the same least-squares problem,
    if the geometry is exactly symmetric.  Exact targets stay as they are."""
    n = perms.shape[1]
    kinds = {}
    for t in targets:
        if not t.exact:
            kinds.setdefault((type(t), len(t.atoms)), []).append(t)
    kept = [t for t in targets if t.exact]
    for ts in kinds.values():
        images = perms[:, np.array([t.atoms for t in ts])]          # (operation, target, atom)
        digits = n ** np.arange(images.shape[2])
        code = np.minimum(images @ digits, images @ digits[::-1]).min(0)    # a-b-c is c-b-a
        first, count = {}, {}
        for t, c in zip(ts, code.tolist()):
            key = (c, t.value, t.weight)        # rules may give equivalent bonds two orders
            first.setdefault(key, t)
            count[key] = count.get(key, 0) + 1
        kept += [replace(t, weight=t.weight * count[key]) for key, t in first.items()]
    # every contact has an image that starts at the first atom of an orbit
    apart, minimum = np.zeros((n, n), bool), np.zeros((n, n))
    i, j = contacts.pairs.T
    apart[i, j] = apart[j, i] = True
    minimum[i, j] = minimum[j, i] = contacts.minimum
    pairs, least, weights = [], [], []
    for k in range(orbit.max() + 1):
        members = np.where(orbit == k)[0]
        first = members[0]
        # the mean over the group is the share of the pairs equivalent to (first, j);
        # each pair is met from both ends
        share = np.mean(apart[perms[:, [first]], perms], axis=0)
        others = np.where(share > 0)[0]
        pairs.append(np.stack([np.full(len(others), first), others], axis=1))
        least.append(minimum[perms[:, [first]], perms].max(0)[others])
        weights.append(contacts.weight * share[others] * len(members) / 2)
    return kept, Contacts(np.concatenate(pairs), np.concatenate(least), np.concatenate(weights))


@dataclass
class Solution:
    positions: np.ndarray
    converged: bool


def _step(jacobian, r, n_exact):
    """Returns the Gauss-Newton step:
    the minimum-norm step that meets the exact targets
    (the first ``n_exact`` rows, linearised),
    plus the least-squares step for the others in the null space of the exact ones."""
    if not n_exact:
        return np.linalg.lstsq(jacobian, -r, rcond=1e-10)[0]
    a, b = jacobian[:n_exact], jacobian[n_exact:]
    first = np.linalg.lstsq(a, -r[:n_exact], rcond=1e-10)[0]
    _, sv, vt = np.linalg.svd(a)
    rank = int((sv > 1e-10 * max(sv.max(initial=0), 1)).sum())
    null = vt[rank:].T
    if b.shape[0] == 0 or null.shape[1] == 0:
        return first
    rest = np.linalg.lstsq(b @ null, -(r[n_exact:] + b @ first), rcond=1e-10)[0]
    return first + null @ rest


def solve(positions, basis, targets, contacts=NO_CONTACTS, settled=1e-10,
          tol=1e-12, max_steps=100, gain=0.0, longest=np.inf):
    """Meets the targets and contacts in weighted least squares,
    moving only along the columns of ``basis``.
    Gauss-Newton with minimum-norm steps
    (so the geometry moves as little as needed) and step halving when the error grows.
    Exact targets are met first;
    the others are fitted in the room they leave.
    Stops when a step moves no coordinate by more than ``settled`` (Å)
    or lowers the error by less than the fraction ``gain``;
    no step moves a coordinate by more than ``longest`` (Å),
    as the gradients hold only for short ones."""
    x = np.asarray(positions, float).copy()
    shape = x.shape

    exact = Residuals([t for t in targets if t.exact])
    others = Residuals([t for t in targets if not t.exact])
    parts = (exact, others, contacts)

    def errors(y):
        return np.concatenate([part.errors(y) for part in parts])

    n_exact = len(exact.errors(x))
    exact_weight = 1e8      # in the step halving exact targets outweigh the others

    def cost(r):
        return exact_weight * (r[:n_exact] @ r[:n_exact]) + r[n_exact:] @ r[n_exact:]

    r = errors(x)
    for _ in range(max_steps):
        if np.abs(r).max(initial=0) < tol or basis.shape[1] == 0:
            break
        jacobian = np.vstack([part.rows(x, basis) for part in parts])
        if np.abs(jacobian).max() < 1e-12:
            break
        step = _step(jacobian, r, n_exact)
        move = (basis @ step).reshape(shape)
        before = cost(r)
        full = min(1.0, longest / max(np.abs(move).max(), 1e-12))
        scale = full
        while scale > 1e-4 * full:
            y = x + scale * move
            ry = errors(y)
            if cost(ry) < before:
                x, r = y, ry
                break
            scale /= 2
        else:
            break
        if scale * np.abs(move).max() < settled or cost(r) > (1 - gain) * before:
            break
    return Solution(x, converged=np.abs(r).max(initial=0) < 1e-6)
