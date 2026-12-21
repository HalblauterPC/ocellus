"""Atomic displacements of a symmetric geometry, sorted by irreps.

A displacement d (one 3-vector per atom) transforms under an operation g with
atom permutation p (g x_i = x_p(i)) as (T(g) d)_p(i) = g d_i.  The irreps of
this representation, restricted to one orbit, are what the orbit's atoms can
do: each totally symmetric component is a coordinate that keeps the group, the
others lower it (Qray plan question 8).
"""
from __future__ import annotations

import numpy as np

from . import pointgroups as pg


def characters(operations, perms, members):
    """Characters of the displacement representation of the atoms ``members``
    (one orbit or a union of orbits): χ(g) = tr(g) · (number of fixed atoms)."""
    members = np.asarray(members)
    return np.array([np.trace(g) * np.sum(p[members] == members)
                     for g, p in zip(operations, perms)], float)


def irrep_labels(group, operations, perms, members):
    """Labels of the irreps the displacements of ``members`` contain, in table order."""
    chi = characters(operations, perms, members)
    return [irrep.label for irrep in pg.character_table(group)
            if np.dot(chi, irrep.characters) > 0.5]


def decompose(group, operations, perms, members):
    """The displacement representation of ``members`` as text, e.g. 'A1 + E'."""
    return pg.decompose(group, characters(operations, perms, members))


def totally_symmetric(group):
    return pg.character_table(group)[0].label


def representation(operations, perms, members):
    """T(g) restricted to ``members``: one (3m, 3m) matrix per operation."""
    members = list(members)
    where = {atom: k for k, atom in enumerate(members)}
    m = len(members)
    matrices = []
    for g, p in zip(operations, perms):
        t = np.zeros((3 * m, 3 * m))
        for k, atom in enumerate(members):
            j = where[p[atom]]
            t[3 * j:3 * j + 3, 3 * k:3 * k + 3] = g
        matrices.append(t)
    return matrices


def basis(group, operations, perms, members, label):
    """Orthonormal columns spanning the displacements of ``members`` in irrep
    ``label``: (3m, r), rows in the order of ``members``.

    The projector is Σ_g χ(g) T(g), scaled to be idempotent; the scaling also
    covers the merged complex pairs, whose real character is a sum of two."""
    irrep = next(i for i in pg.character_table(group) if i.label == label)
    matrices = representation(operations, perms, members)
    projector = sum(c * t for c, t in zip(irrep.characters, matrices))
    trace = np.trace(projector)
    if trace < 1e-9:
        return np.zeros((3 * len(members), 0))
    projector *= trace / np.trace(projector @ projector)
    values, vectors = np.linalg.eigh((projector + projector.T) / 2)
    return vectors[:, values > 0.5]


def site_projector(operations, perms, atom):
    """Projector onto the directions the atom's site group leaves fixed (its
    plane, axis or point): the mean of the stabiliser's matrices."""
    return np.mean([g for g, p in zip(operations, perms) if p[atom] == atom], axis=0)


def follow(basis_columns, row, target):
    """The displacement in span(basis_columns) whose atom ``row`` comes closest to
    ``target`` (least squares, smallest norm): the whole orbit moves along."""
    block = basis_columns[3 * row:3 * row + 3]
    if block.shape[1] == 0:
        return np.zeros(basis_columns.shape[0])
    coefficients = np.linalg.lstsq(block, target, rcond=1e-8)[0]
    return basis_columns @ coefficients


def common_operations(operations, perms, displacement, tol=1e-6):
    """Indices of the operations that map the displacement onto itself: the
    group the reference and the displaced geometry share, with the same
    atom correspondence."""
    d = np.asarray(displacement, float)
    return [k for k, (g, p) in enumerate(zip(operations, perms))
            if np.abs(d @ g.T - d[p]).max() < tol]
