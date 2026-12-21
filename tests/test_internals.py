"""Internal coordinates and targets solved under symmetry.

Oracles: hand geometry, the plain-vector textbook formulas, central finite
differences, and the symmetry itself (equivalent atoms must stay equivalent)."""
import numpy as np
import pytest

from ocellus import presets
from ocellus.analysis import analyze
from ocellus.internals import Internal, Target, solve, symmetric_basis


def test_values_by_hand():
    x = np.array([[3.0, 0, 0], [0, 0, 0], [0, 4.0, 0], [0, 4.0, 2.0]])
    assert Internal((0, 2)).value(x) == pytest.approx(5.0)
    assert np.degrees(Internal((0, 1, 2)).value(x)) == pytest.approx(90.0)
    for phi in (-150.0, -60.0, 0.0, 35.0, 120.0, 180.0):
        t = np.radians(phi)     # a on x, b at 0, c on z, d turned by φ about z
        y = np.array([[1.0, 0, 0], [0, 0, 0], [0, 0, 1.0], [np.cos(t), np.sin(t), 1.0]])
        assert abs(Internal((0, 1, 2, 3)).difference(Internal((0, 1, 2, 3)).value(y), t)) < 1e-12


def plain_dihedral(a, b, c, d):
    """The textbook formula with the normals' cross product (another route)."""
    b1, b2, b3 = b - a, c - b, d - c
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    return np.arctan2(np.dot(np.cross(n1, n2), b2 / np.linalg.norm(b2)), np.dot(n1, n2))


def test_dihedral_against_plain_formula():
    rng = np.random.default_rng(7)
    for _ in range(20):
        x = rng.normal(size=(4, 3))
        assert Internal((0, 1, 2, 3)).value(x) == pytest.approx(plain_dihedral(*x), abs=1e-12)


@pytest.mark.parametrize('atoms', [(0, 3), (2, 0, 4), (1, 4, 0, 2)])
def test_gradients_against_finite_differences(atoms):
    rng = np.random.default_rng(11)
    q = Internal(atoms)
    for _ in range(5):
        x = rng.normal(size=(5, 3)) * 1.5
        numeric = np.zeros_like(x)
        h = 1e-6
        for i in range(5):
            for k in range(3):
                plus, minus = x.copy(), x.copy()
                plus[i, k] += h
                minus[i, k] -= h
                numeric[i, k] = q.difference(q.value(plus), q.value(minus)) / (2 * h)
        assert np.abs(q.gradient(x) - numeric).max() < 1e-6


def basis_for(atoms, free_atom, tol=1e-4):
    result = analyze(atoms, tol)
    return result, symmetric_basis(result.description_group, result.operations, result.perms,
                                   result.orbit, [result.orbit[free_atom]])


def positions(atoms):
    return np.array([a.position for a in atoms])


def test_water_angle_keeps_c2v():
    atoms = presets.water()
    result, basis = basis_for(atoms, 1)
    angle = Internal((1, 0, 2))
    solution = solve(positions(atoms), basis, [Target(angle, np.radians(120.0))])
    assert solution.converged
    x = solution.positions
    assert np.degrees(angle.value(x)) == pytest.approx(120.0, abs=1e-8)
    assert np.allclose(x[0], positions(atoms)[0])               # O is not free
    oh1, oh2 = Internal((0, 1)).value(x), Internal((0, 2)).value(x)
    assert oh1 == pytest.approx(oh2, abs=1e-10)                 # the H pair stays equivalent
    moved = [a.moved_to(p) for a, p in zip(atoms, x)]
    assert analyze(moved, 1e-6).description_group == 'C2v'


def test_methane_distance_moves_all_four_h():
    atoms = presets.methane()
    _, basis = basis_for(atoms, 2)
    solution = solve(positions(atoms), basis, [Target(Internal((0, 3)), 1.2)])
    assert solution.converged
    for h in range(1, 5):                                       # Td: all C-H equal
        assert Internal((0, h)).value(solution.positions) == pytest.approx(1.2, abs=1e-9)
    moved = [a.moved_to(p) for a, p in zip(atoms, solution.positions)]
    assert analyze(moved, 1e-6).description_group == 'Td'


def test_symmetry_forbids_a_torsion():
    """Ethane D3d: the torsion is A1u, not totally symmetric, so it cannot change."""
    atoms = presets.ethane()
    _, basis = basis_for(atoms, 2)
    torsion = Internal((2, 0, 1, 3))
    start = torsion.value(positions(atoms))
    solution = solve(positions(atoms), basis, [Target(torsion, start + 0.3)])
    assert not solution.converged
    assert torsion.value(solution.positions) == pytest.approx(start, abs=1e-9)


def test_several_targets_together():
    """Water: both the angle and the O-H length at once (two A1 coordinates)."""
    atoms = presets.water()
    _, basis = basis_for(atoms, 1)
    targets = [Target(Internal((1, 0, 2)), np.radians(104.5)), Target(Internal((0, 1)), 0.9572)]
    solution = solve(positions(atoms), basis, targets)
    assert solution.converged
    x = solution.positions
    assert np.degrees(Internal((1, 0, 2)).value(x)) == pytest.approx(104.5, abs=1e-8)
    assert Internal((0, 2)).value(x) == pytest.approx(0.9572, abs=1e-9)
