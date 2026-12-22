"""Internal coordinates and geometry targets solved under symmetry.

One mechanism for setting a measured value and for Relax:
a list of targets (internal coordinate, value, weight) is met in least squares
while the geometry moves only along totally symmetric displacements, x = x0 + S c.
Such a displacement of a symmetric geometry is symmetric itself,
so every step keeps the group exactly.

Internally angles are radians;
``to_display`` and ``from_display`` convert to Å and degrees.
Gradients are the rows of Wilson's B matrix.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import displacement as disp

KINDS = {2: 'distance', 3: 'angle', 4: 'dihedral'}
LINEAR = 1e-6           # sin θ below this: the angle has no defined bending direction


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

    def value(self, positions):
        p = [np.asarray(positions[i], float) for i in self.atoms]
        if self.kind == 'distance':
            return float(np.linalg.norm(p[0] - p[1]))
        if self.kind == 'angle':
            u, v = p[0] - p[1], p[2] - p[1]
            return float(np.arctan2(np.linalg.norm(np.cross(u, v)), np.dot(u, v)))
        b1, b2, b3 = p[1] - p[0], p[2] - p[1], p[3] - p[2]
        m, n = np.cross(b1, b2), np.cross(b2, b3)
        return float(np.arctan2(np.linalg.norm(b2) * np.dot(b1, n), np.dot(m, n)))

    def gradient(self, positions):
        """Returns the gradient d value / d positions, shape (n atoms, 3);
        zero where undefined (an angle of 0 or 180°, a dihedral with three atoms on a line)."""
        positions = np.asarray(positions, float)
        grad = np.zeros_like(positions)
        p = [positions[i] for i in self.atoms]
        if self.kind == 'distance':
            u = p[0] - p[1]
            r = np.linalg.norm(u)
            if r > 0:
                grad[self.atoms[0]], grad[self.atoms[1]] = u / r, -u / r
            return grad
        if self.kind == 'angle':
            u, v = p[0] - p[1], p[2] - p[1]
            r1, r2 = np.linalg.norm(u), np.linalg.norm(v)
            e1, e2 = u / r1, v / r2
            cos = np.dot(e1, e2)
            sin = np.linalg.norm(np.cross(e1, e2))
            if sin < LINEAR:
                return grad
            ga = (cos * e1 - e2) / (r1 * sin)
            gc = (cos * e2 - e1) / (r2 * sin)
            a, b, c = self.atoms
            grad[a], grad[c], grad[b] = ga, gc, -ga - gc
            return grad
        b1, b2, b3 = p[1] - p[0], p[2] - p[1], p[3] - p[2]
        m, n = np.cross(b1, b2), np.cross(b2, b3)
        mm, nn, bb = np.dot(m, m), np.dot(n, n), np.dot(b2, b2)
        if mm < LINEAR ** 2 * bb or nn < LINEAR ** 2 * bb:
            return grad
        length = np.sqrt(bb)
        g0 = -length / mm * m
        g3 = length / nn * n
        f1, f3 = np.dot(b1, b2) / bb, np.dot(b3, b2) / bb
        a, b, c, d = self.atoms
        grad[a], grad[d] = g0, g3
        grad[b] = f3 * g3 - (1 + f1) * g0       # Blondel and Karplus (1996)
        grad[c] = f1 * g0 - (1 + f3) * g3
        return grad

    def difference(self, value, target):
        """Returns value - target;
        dihedrals wrapped into (-π, π]."""
        delta = value - target
        if self.periodic:
            delta = -((-delta + np.pi) % (2 * np.pi) - np.pi)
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

    def error(self, positions):
        """Returns the weighted residual."""
        d = self.coordinate.difference(self.coordinate.value(positions), self.value)
        return np.sqrt(self.weight) * d

    def row(self, positions):
        """Returns the weighted gradient of the residual, flattened."""
        return np.sqrt(self.weight) * self.coordinate.gradient(positions).ravel()


@dataclass(frozen=True)
class Straight:
    """a-b-c on a line: the unit vectors from b to a and c cancel.
    Their sum has the length 2 cos(θ/2), close to π - θ in radians,
    and is smooth at its goal,
    where the angle itself has a kink that stalls the solver."""
    atoms: tuple[int, int, int]
    weight: float = 1.0
    exact = False

    def _arms(self, positions):
        a, b, c = positions[list(self.atoms)]
        return [(v / r, r) for v in (a - b, c - b) for r in [max(np.linalg.norm(v), 1e-9)]]

    def error(self, positions):
        """Returns the weighted residual, a vector."""
        (e1, _), (e2, _) = self._arms(positions)
        return np.sqrt(self.weight) * (e1 + e2)

    def row(self, positions):
        """Returns the weighted gradients of its three components, (3, 3n)."""
        a, b, c = self.atoms
        d1, d2 = ((np.eye(3) - np.outer(e, e)) / r for e, r in self._arms(positions))
        rows = np.zeros((3, *positions.shape))
        rows[:, a], rows[:, c], rows[:, b] = d1, d2, -d1 - d2
        return np.sqrt(self.weight) * rows.reshape(3, positions.size)


@dataclass(frozen=True)
class Contacts:
    """Pairs of atoms pushed apart to at least ``minimum`` Å;
    farther apart they do nothing.
    Most of the many pairs are, so only the others get a row."""
    pairs: np.ndarray       # (m, 2) atom indices
    minimum: np.ndarray     # (m,) Å
    weight: float = 1.0

    def _too_close(self, positions):
        i, j = self.pairs.T
        vector = positions[i] - positions[j]
        distance = np.linalg.norm(vector, axis=1)
        close = np.where(distance < self.minimum)[0]
        return close, vector[close], distance[close]

    def errors(self, positions):
        """Returns the weighted residuals of the pairs that are too close."""
        close, _, distance = self._too_close(positions)
        return np.sqrt(self.weight) * (distance - self.minimum[close])

    def rows(self, positions):
        """Returns the weighted gradients of ``errors``, flattened per pair."""
        close, vector, distance = self._too_close(positions)
        gradient = (np.sqrt(self.weight) * vector
                    / np.where(distance > 0, distance, 1.0)[:, None])
        rows = np.zeros((len(close), *positions.shape))
        k = np.arange(len(close))
        rows[k, self.pairs[close, 0]] = gradient
        rows[k, self.pairs[close, 1]] = -gradient
        return rows.reshape(len(close), positions.size)


NO_CONTACTS = Contacts(np.zeros((0, 2), int), np.zeros(0))


def symmetric_basis(group, operations, perms, orbit, free_orbits):
    """Returns S: orthonormal columns (3n, m) spanning the totally symmetric
    displacements of the atoms in ``free_orbits``;
    flattened rows (atom, xyz).
    Moving along them keeps every operation of the group."""
    n = len(orbit)
    label = disp.totally_symmetric(group)
    columns = []
    for k in free_orbits:
        members = np.where(orbit == k)[0]
        block = disp.basis(group, operations, perms, members, label)
        full = np.zeros((3 * n, block.shape[1]))
        rows = (3 * members[:, None] + np.arange(3)).ravel()
        full[rows] = block
        columns.append(full)
    return np.hstack(columns) if columns else np.zeros((3 * n, 0))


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

    def errors(y):
        return np.concatenate([*(np.atleast_1d(t.error(y)) for t in targets),
                               contacts.errors(y)])

    targets = sorted(targets, key=lambda t: not t.exact)
    n_exact = sum(t.exact for t in targets)
    exact_weight = 1e8      # in the step halving exact targets outweigh the others

    def cost(r):
        return exact_weight * (r[:n_exact] @ r[:n_exact]) + r[n_exact:] @ r[n_exact:]

    r = errors(x)
    for _ in range(max_steps):
        if np.abs(r).max(initial=0) < tol or basis.shape[1] == 0:
            break
        jacobian = np.vstack([*(t.row(x) for t in targets), contacts.rows(x)]) @ basis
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
