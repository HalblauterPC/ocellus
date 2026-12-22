"""Internal coordinates and geometry targets solved under symmetry.

One mechanism for setting a measured value once and, later, for a
symmetry-constrained force field: a list of targets (internal coordinate,
value, weight) is met in least squares while the geometry moves only along
totally symmetric displacements, x = x0 + S c.  Such a displacement of a
symmetric geometry is symmetric itself, so every step keeps the group exactly.

Internally angles are radians; ``to_display`` and ``from_display`` convert to
Å and degrees.  Gradients are the rows of Wilson's B matrix.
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
        """d value / d positions, shape (n atoms, 3); zero where undefined
        (an angle of 0 or 180°, a dihedral with three atoms on a line)."""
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
        """value - target; dihedrals wrapped into (-π, π]."""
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
    at_least: bool = False  # one-sided: only a value below ``value`` counts (a repulsion)
    exact: bool = False     # met first; the others move only where it leaves room

    def error(self, positions):
        """Weighted residual."""
        d = self.coordinate.difference(self.coordinate.value(positions), self.value)
        return np.sqrt(self.weight) * (min(d, 0.0) if self.at_least else d)

    def row(self, positions):
        """Weighted gradient of the residual, flattened (zero while inactive)."""
        if self.at_least and self.coordinate.value(positions) >= self.value:
            return np.zeros(np.size(positions))
        return np.sqrt(self.weight) * self.coordinate.gradient(positions).ravel()


def symmetric_basis(group, operations, perms, orbit, free_orbits):
    """S: orthonormal columns (3n, m) spanning the totally symmetric
    displacements of the atoms in ``free_orbits``; flattened rows (atom, xyz).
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
    residuals: list         # value - target per target (Å or radians)
    converged: bool


def _step(jacobian, r, exact):
    """Gauss-Newton step: the minimum-norm step that meets the exact targets
    (linearised), plus the least-squares step for the others in the null space
    of the exact ones."""
    if not exact.any():
        return np.linalg.lstsq(jacobian, -r, rcond=1e-10)[0]
    a, b = jacobian[exact], jacobian[~exact]
    first = np.linalg.lstsq(a, -r[exact], rcond=1e-10)[0]
    _, sv, vt = np.linalg.svd(a)
    rank = int((sv > 1e-10 * max(sv.max(initial=0), 1)).sum())
    null = vt[rank:].T
    if b.shape[0] == 0 or null.shape[1] == 0:
        return first
    rest = np.linalg.lstsq(b @ null, -(r[~exact] + b @ first), rcond=1e-10)[0]
    return first + null @ rest


def solve(positions, basis, targets, tol=1e-12, max_steps=100):
    """Meet the targets in weighted least squares, moving only along the
    columns of ``basis``.  Gauss-Newton with minimum-norm steps (so the
    geometry moves as little as needed) and step halving when the error grows.
    Exact targets are met first; the others are fitted in the room they leave."""
    x = np.asarray(positions, float).copy()
    shape = x.shape

    def errors(y):
        return np.array([t.error(y) for t in targets])

    exact = np.array([t.exact for t in targets], bool)
    big = 1e8                       # exact targets dominate the step halving

    def cost(r):
        return big * (r[exact] @ r[exact]) + r[~exact] @ r[~exact]

    r = errors(x)
    for _ in range(max_steps):
        if np.abs(r).max(initial=0) < tol or basis.shape[1] == 0:
            break
        jacobian = np.array([t.row(x) for t in targets]) @ basis
        if np.abs(jacobian).max() < 1e-12:
            break
        step = _step(jacobian, r, exact)
        if np.linalg.norm(basis @ step) < 1e-10:        # converged (a compromise)
            break
        before = cost(r)
        scale = 1.0
        while scale > 1e-4:
            y = x + scale * (basis @ step).reshape(shape)
            ry = errors(y)
            if cost(ry) < before:
                x, r = y, ry
                break
            scale /= 2
        else:
            break
    residuals = [t.error(x) / np.sqrt(t.weight) for t in targets]
    converged = all(abs(t.error(x)) < 1e-6 for t in targets)
    return Solution(x, residuals, converged)
