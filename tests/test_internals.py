"""Internal coordinates and targets solved under symmetry.

Oracles: hand geometry, the plain-vector textbook formulas, central finite
differences, and the symmetry itself (equivalent atoms must stay equivalent)."""
import numpy as np
import pytest

from ocellus import chemistry, presets
from ocellus import displacement as disp
from ocellus import pointgroups as pg
from ocellus.analysis import analyze
from ocellus.elements import Atom
from ocellus.internals import (
    Contacts,
    Internal,
    Residuals,
    Straight,
    Target,
    one_per_orbit,
    solve,
    symmetric_basis,
)
from ocellus.molecule import Molecule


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
    return result, symmetric_basis(result.operations, result.perms, result.orbit,
                                   [result.orbit[free_atom]])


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


# --------------------------------------------------- Molecule: lock and constraints
def test_unlocked_only_the_last_atom_moves():
    m = Molecule()
    m.set_atoms(presets.water())
    before = m.positions
    assert m.set_measurement([0, 2], 1.2) is None
    moved = np.linalg.norm(m.positions - before, axis=1) > 1e-12
    assert list(moved) == [False, False, True]
    assert Internal((0, 2)).value(m.positions) == pytest.approx(1.2, abs=1e-9)
    assert m.analysis().description_group == 'Cs'


def test_locked_takes_the_closest_reachable_value():
    """NH3 locked in C3v: H-N-H opens at most to 120° (planar)."""
    m = Molecule()
    m.set_atoms(presets.ammonia())
    assert m.lock(True)
    note = m.set_measurement([1, 0, 2], 130.0)
    assert note is not None and 'closest' in note
    assert np.degrees(Internal((1, 0, 2)).value(m.positions)) == pytest.approx(120.0, abs=0.01)
    assert m.locked_group == 'C3v'


def test_constraints_are_kept_renumbered_and_undone():
    m = Molecule()
    m.set_atoms(presets.ammonia())
    assert m.add_constraint([0, 3]) and m.add_constraint([1, 0, 3])
    assert not m.add_constraint([0])
    m.add_constraint([3, 0])                       # the same distance: not twice
    assert m.constraints == [(0, 3), (1, 0, 3)]
    m.delete([1])                                  # H1 goes: the angle goes, N-H renumbered
    assert m.constraints == [(0, 2)]
    nh = np.linalg.norm([0.9377, 0, -0.2711 - 0.1162])      # N at z = 0.1162
    assert m.valid_constraints()[0][2] == pytest.approx(nh)
    m.undo()
    assert m.constraints == [(0, 3), (1, 0, 3)]


# ------------------------------------------------- relax, groups and fixed atoms
def stretched_methane(factor=1.15):
    m = Molecule()
    m.set_atoms(presets.methane())
    for a in m.atoms[1:]:
        a.position = a.position * factor
    m.changed()
    return m


def test_relax_sets_bonds_to_the_covalent_radii_and_keeps_td():
    """Cordero: C 0.76 + H 0.31 = 1.07 Å; the H-C-H angles stay tetrahedral."""
    m = stretched_methane()
    assert m.relax() == pytest.approx(1.09 * 1.15 - 1.07, abs=1e-6)     # H moves radially
    for h in range(1, 5):
        assert Internal((0, h)).value(m.positions) == pytest.approx(1.07, abs=1e-6)
    assert m.analysis().description_group == 'Td'


def test_relax_leaves_fixed_atoms_and_groups():
    m = stretched_methane()
    m.fix_atoms([1])                       # one H fixed: relax moves orbits, all four H stay
    before = m.positions
    assert m.relax() == 0.0 and np.allclose(m.positions, before)
    m.fix_atoms([2], on=False)             # unfixing any member frees the orbit
    assert m.fixed == []
    m = Molecule()
    m.set_atoms(presets.water())
    m.group_atoms([0, 1])                  # O-H1 kept as it is, O-H2 goes to 0.97 Å
    m.relax()
    assert Internal((0, 1)).value(m.positions) == pytest.approx(0.9572, abs=1e-3)


def test_groups_select_and_renumber():
    m = Molecule()
    m.set_atoms(presets.ammonia())
    assert m.group_atoms([1, 2]) and m.with_groups([2]) == [2, 1]
    assert not m.group_atoms([3])
    m.group_atoms([2, 3])                  # 2 leaves its old group, which dies
    assert m.groups == [(2, 3)]
    m.delete([1])
    assert m.groups == [(1, 2)]
    assert m.ungroup([2]) and m.groups == []


def test_fixed_atoms_do_not_move():
    m = Molecule()
    m.set_atoms(presets.water())
    m.fix_atoms([2])
    before = m.positions
    m.move_atom(2, before[2] + 0.5)
    grabbed = m.grab([1, 2])
    assert sorted(m.move_grabbed(grabbed, np.array([0.3, 0, 0]))) == [1, 2]
    assert np.allclose(m.positions[2], before[2]) and not np.allclose(m.positions[1], before[1])
    assert 'fixed' in m.set_measurement([0, 2], 1.2)


# Constraints, groups and fixed atoms belong to atoms, not to list positions.
def test_locking_keeps_marks_on_their_atoms():
    """Locking sorts benzene's C H C H ... by orbit into C6 H6."""
    m = Molecule()
    m.set_atoms(presets.benzene())
    m.fix_atoms([1])
    m.add_constraint((0, 1))
    m.group_atoms([2, 3])
    assert m.lock(True)
    assert [m.atoms[i].label for i in m.fixed] == ['H']
    (_, coordinate, value), = m.valid_constraints()
    assert [m.atoms[i].label for i in coordinate.atoms] == ['C', 'H']
    assert value == pytest.approx(1.084, abs=1e-3)
    assert sorted(m.atoms[i].label for i in m.groups[0]) == ['C', 'H']


def _c3v_molecule():
    m = Molecule()
    m.set_atoms([Atom('O', None, [0, 0, 1.0]), Atom('H', None, [0, 0, -1.5]),
                 Atom('C', None, [2, 0, -2])], locked_group='C3v')
    return m


def test_a_growing_orbit_keeps_marks_on_their_atoms():
    m = _c3v_molecule()                         # O H C C C
    m.fix_atoms([2])
    m.add_constraint((1, 4))
    distance = m.valid_constraints()[0][2]
    m.move_atom(0, [1.5, 0, 1.0])               # O leaves the axis: O O O H C C C
    assert len(m.atoms) == 7
    assert [m.atoms[i].label for i in m.fixed] == ['C']
    (_, coordinate, value), = m.valid_constraints()
    assert [m.atoms[i].label for i in coordinate.atoms] == ['H', 'C']
    assert value == pytest.approx(distance)


def test_a_drag_across_an_axis_keeps_the_constraint():
    """On the axis the three O are one atom; the drag goes on to the other side."""
    m = _c3v_molecule()
    m.move_atom(0, [1.5, 0, 1.0])
    m.add_constraint((0, 1))
    grabbed = m.grab([0])
    m.move_grabbed(grabbed, [-1.5, 0, 0], live=True)
    assert len(m.atoms) == 5
    m.move_grabbed(grabbed, [-3.0, 0, 0])
    assert len(m.atoms) == 7
    (_, coordinate, value), = m.valid_constraints()
    assert [m.atoms[i].label for i in coordinate.atoms] == ['O', 'O']
    assert value == pytest.approx(1.5 * np.sqrt(3))


def test_a_fixed_atom_stays_while_another_orbit_grows():
    m = _c3v_molecule()
    m.fix_atoms([2])
    before = m.atoms[2].position.copy()
    grabbed = m.grab([0, 2])
    for x in (0.8, 1.5):
        moved = m.move_grabbed(grabbed, [x, 0, 0], live=True)
    assert sorted(m.atoms[i].label for i in moved) == ['C', 'O']
    fixed, = m.fixed
    assert np.allclose(m.atoms[fixed].position, before)


def test_forcing_a_group_drops_constraints_of_atoms_that_go():
    m = _c3v_molecule()
    m.add_constraint((0, 1))                    # O-H on the axis: both stay
    m.force_group('C1')                         # the unique atoms only
    (_, coordinate, value), = m.valid_constraints()
    assert [m.atoms[i].label for i in coordinate.atoms] == ['O', 'H']
    assert value == pytest.approx(2.5)
    m = _c3v_molecule()
    m.add_constraint((3, 4))                    # two images of C: gone in C1
    m.force_group('C1')
    assert m.constraints == []


def test_contacts_push_only_what_is_too_close():
    """Three atoms on a line at 0, 1 and 4 Å, at least 2 Å apart: the first two
    share the missing 1 Å equally; the third is far enough and stays."""
    x = np.array([[0, 0, 0], [1.0, 0, 0], [4.0, 0, 0]])
    contacts = Contacts(np.array([[0, 1], [0, 2], [1, 2]]), np.full(3, 2.0))
    assert contacts.errors(x) == pytest.approx([-1.0])
    y = solve(x, np.eye(9), [], contacts).positions
    assert np.allclose(y, [[-0.5, 0, 0], [1.5, 0, 0], [4.0, 0, 0]])


def test_contact_gradients_by_finite_differences():
    x = np.random.default_rng(2).normal(size=(5, 3))
    pairs = np.array([(i, j) for i in range(5) for j in range(i + 1, 5)])
    contacts = Contacts(pairs, np.full(10, 20.0), weight=0.7)       # all too close
    h = 1e-6
    numeric = np.array([(contacts.errors(x + step) - contacts.errors(x - step)) / (2 * h)
                        for step in h * np.eye(15).reshape(15, 5, 3)]).T
    assert np.allclose(contacts.rows(x, np.eye(15)), numeric, atol=1e-7)


def test_straight_target_gradient_and_goal():
    """The gradient against central differences; zero error on a line."""
    x = np.random.default_rng(4).normal(size=(4, 3))
    target = Residuals([Straight((0, 2, 3), 0.3)])
    numeric = np.zeros((3, 12))
    for k in range(12):
        step = np.zeros(12)
        step[k] = 1e-6
        numeric[:, k] = (target.errors(x + step.reshape(4, 3))
                         - target.errors(x - step.reshape(4, 3))) / 2e-6
    assert np.allclose(target.rows(x, np.eye(12)), numeric, atol=1e-7)
    assert np.allclose(target.errors(np.outer([0, 5, 1, 3], [1, 2, 2])), 0)


def test_a_set_value_moves_the_whole_group():
    """C-C to 1.7 Å with the CH3 of the second C grouped: it stays rigid and the
    other half stays put.  Within the group nothing can be set."""
    m = Molecule()
    m.set_atoms(presets.ethane())
    group = [i for i in range(8) if m.atoms[i].position[2] < 0]
    m.group_atoms(group)
    before = m.positions
    assert m.set_measurement((0, 1), 1.7) is None
    x = m.positions
    assert Internal((0, 1)).value(x) == pytest.approx(1.7)
    for a in group:
        for b in group:
            assert np.linalg.norm(x[a] - x[b]) == pytest.approx(
                np.linalg.norm(before[a] - before[b]), abs=1e-6)
    others = [i for i in range(8) if i not in group]
    assert np.allclose(x[others], before[others])
    assert 'ungroup' in m.set_measurement(group[:2], 1.2)


def sketch(group, seed):
    """A locked molecule: C and H in general positions and C on the first symmetry element."""
    rng = np.random.default_rng(seed)
    m = Molecule()
    m.set_atoms([], locked_group=group)
    m.add_atom(Atom('C', position=m.snap_to_element(rng.normal(size=3) * 1.5)))
    for element in 'CH':
        m.add_atom(Atom(element, position=rng.normal(size=3) + [1.0, 1.5, 2.0]))
    return m


@pytest.mark.parametrize('group', ['C1', 'Cs', 'C3', 'D2h', 'D3d', 'S4', 'Td', 'Oh', 'Ih'])
def test_one_target_per_orbit_is_the_same_problem(group):
    """The error and its gradient along symmetric displacements, summed over all atoms."""
    m = sketch(group, 5)
    result, x = m.analysis(), m.positions
    targets, contacts, _ = chemistry.relax_targets([a.element for a in m.atoms], x)
    basis = symmetric_basis(result.operations, result.perms, result.orbit,
                            range(result.orbit.max() + 1))
    few, few_contacts = one_per_orbit(targets, contacts, result.perms, result.orbit)
    if len(result.operations) > 1:
        assert len(few) < len(targets)
    totals = []
    for ts, cs in ((targets, contacts), (few, few_contacts)):
        parts = (Residuals(ts), cs)
        r = np.concatenate([p.errors(x) for p in parts])
        j = np.vstack([p.rows(x, basis) for p in parts])
        totals.append((r @ r, j.T @ r, j.T @ j))
    for full, reduced in zip(*totals):
        assert np.allclose(full, reduced, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize('group', ['C1', 'Cs', 'C3', 'D2h', 'D3d', 'S4', 'Td', 'Oh', 'Ih'])
def test_locked_permutations_and_basis(group):
    """The permutations from the multiplication table against those from the positions;
    the symmetric displacements against the projector onto the first irrep."""
    m = sketch(group, 6)
    result, x = m.analysis(), m.positions
    for h, g in enumerate(pg.standard_operations(group)):
        assert np.allclose(x @ g.T, x[result.perms[h]], atol=1e-6)
    everything = range(len(m.atoms))
    ours = symmetric_basis(result.operations, result.perms, result.orbit,
                           range(result.orbit.max() + 1))
    if len(m.atoms) <= 150:
        projector = disp.basis(group, result.operations, result.perms, everything,
                               disp.totally_symmetric(group))
        assert np.allclose(ours @ ours.T, projector @ projector.T, atol=1e-8)
    assert np.allclose(ours.T @ ours, np.eye(ours.shape[1]), atol=1e-10)
