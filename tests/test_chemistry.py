"""Relax's rules of thumb.  Expected values by hand: Cordero's radii (C 0.76,
H 0.31, O 0.66), Pauling's d(n) = d(1) - 0.71 log10 n, the tetrahedral angle
arccos(-1/3), and symmetry averaging Kekulé bonds."""

import numpy as np
import pytest

from ocellus import chemistry, presets
from ocellus import pointgroups as pg
from ocellus.elements import Atom, covalent_radius
from ocellus.internals import Internal, Target, solve
from ocellus.molecule import Molecule

DOUBLE = 0.71 * np.log10(2)
TETRAHEDRAL = np.degrees(np.arccos(-1 / 3))


def relaxed(atoms):
    m = Molecule()
    m.set_atoms(atoms)
    m.relax()
    return m


def angles_at(m, b):
    x = m.positions
    ns = [j for i, j in chemistry.bonds([a.element for a in m.atoms], x) if i == b]
    ns += [i for i, j in chemistry.bonds([a.element for a in m.atoms], x) if j == b]
    return [np.degrees(Internal((a, b, c)).value(x)) for k, a in enumerate(ns) for c in ns[k + 1:]]


def test_bonds_follow_valence_not_distance():
    """Two H 0.5 Å apart next to a C are two C-H bonds, not an H2."""
    x = [[0, 0, 0], [1.0, 0.1, 0], [0.8, 0.5, 0.1], [-0.2, 1.0, 0.2], [0.1, -0.2, 1.05]]
    assert chemistry.bonds(['C', 'H', 'H', 'H', 'H'], x) == [(0, 1), (0, 2), (0, 3), (0, 4)]
    assert chemistry.bonds(['H', 'H'], [[0, 0, 0], [0.8, 0, 0]]) == [(0, 1)]


def test_far_atom_joins_its_nearest_partner():
    x = [[0, 0, 0], [3.0, 0, 0], [-1.1, 0, 0]]
    assert chemistry.bonds(['O', 'H', 'H'], x, join_lone=True) == [(0, 1), (0, 2)]
    assert chemistry.bonds(['O', 'H', 'H'], x) == [(0, 2)]          # the view: no long sticks


def test_benzene_has_no_meta_bonds_and_one_double_bond_per_carbon():
    m = Molecule()
    m.set_atoms(presets.benzene())
    elements = [a.element for a in m.atoms]
    pairs = chemistry.bonds(elements, m.positions)
    assert len(pairs) == 12
    orders = chemistry.bond_orders(elements, pairs)
    doubles = [p for p, o in orders.items() if o == 2]
    assert len(doubles) == 3 and len({i for p in doubles for i in p}) == 6


@pytest.mark.parametrize('elements, order', [(['C', 'O'], 2),        # O takes two bonds
                                             (['O', 'O'], 2), (['N', 'N'], 3),
                                             (['C', 'C'], 3)])
def test_bond_orders_of_diatomics(elements, order):
    assert chemistry.bond_orders(elements, [(0, 1)]) == {(0, 1): order}     # at most triple


def test_metal_bonds_leave_the_ligand_alone():
    """In ferrocene a Cp carbon is trigonal (2 C + H), the Fe-C bond aside."""
    m = Molecule()
    m.set_atoms(presets.ferrocene())
    elements = [a.element for a in m.atoms]
    pairs = chemistry.bonds(elements, m.positions)
    assert sum('Fe' in (elements[i], elements[j]) for i, j in pairs) == 10
    orders = chemistry.bond_orders(elements, pairs)
    assert all(o == 1 for (i, j), o in orders.items() if 'Fe' in (elements[i], elements[j]))
    assert any(o == 2 for o in orders.values())


def test_relax_distorted_methane_to_td():
    rng = np.random.default_rng(4)
    atoms = presets.methane()
    for a in atoms[1:]:
        a.position = a.position * rng.uniform(0.8, 1.3) + rng.normal(0, 0.25, 3)
    m = relaxed(atoms)
    x = m.positions
    assert [Internal((0, h)).value(x) for h in range(1, 5)] == pytest.approx([1.07] * 4, abs=1e-6)
    assert angles_at(m, 0) == pytest.approx([TETRAHEDRAL] * 6, abs=1e-4)
    assert m.analysis().description_group == 'Td'


def test_relax_bent_co2_and_sloppy_ethylene():
    m = relaxed([Atom('O', None, [-1.1, 0, 0.3]), Atom('C'), Atom('O', None, [1.1, 0, 0.3])])
    assert angles_at(m, 1) == pytest.approx([180.0], abs=1e-4)
    assert Internal((0, 1)).value(m.positions) == pytest.approx(1.42 - DOUBLE, abs=1e-6)
    m = relaxed([Atom('C', None, [0, 0, 0.67]), Atom('C', None, [0, 0, -0.67]),
                 Atom('H', None, [0.8, 0.3, 1.4]), Atom('H', None, [-0.95, 0, 1.1]),
                 Atom('H', None, [0.9, 0, -1.2]), Atom('H', None, [-0.9, 0.1, -1.25])])
    assert Internal((0, 1)).value(m.positions) == pytest.approx(1.52 - DOUBLE, abs=1e-6)
    assert m.analysis().description_group == 'D2h'                # flat


def test_symmetry_averages_kekule_bonds_in_benzene():
    m = relaxed(presets.benzene())
    x = m.positions
    cc = [Internal((i, j)).value(x) for i, j in chemistry.bonds([a.element for a in m.atoms], x)
          if m.atoms[i].element == m.atoms[j].element == 'C']
    assert cc == pytest.approx([1.52 - DOUBLE / 2] * 6, abs=1e-6)


@pytest.mark.parametrize('name', list(presets.PRESETS))
def test_second_relax_moves_nothing(name):
    """A second Relax changes nothing."""
    m = Molecule()
    m.set_atoms(presets.PRESETS[name]())
    m.relax()
    before = m.positions
    assert m.relax() == 0.0 and np.array_equal(m.positions, before)


def test_exact_targets_win_over_soft_ones():
    """A fixed distance of 1.0 Å against a soft wish for 2.0 Å on the same pair,
    plus a free second pair: the exact one holds, the soft one gives way."""
    x = np.array([[0, 0, 0], [1.5, 0, 0], [0, 1.5, 0]], float)
    a, b = Internal((0, 1)), Internal((0, 2))
    targets = [Target(a, 1.0, exact=True), Target(a, 2.0), Target(b, 2.0)]
    y = solve(x, np.eye(9), targets).positions
    assert a.value(y) == pytest.approx(1.0, abs=1e-9)
    assert b.value(y) == pytest.approx(2.0, abs=1e-9)


# ------------------------------------------------ ions, complexes, weak bonds
def elements_and_positions(atoms):
    return [a.element for a in atoms], np.array([a.position for a in atoms])


def methylammonium():
    """CH3-NH3+, staggered: N at the origin, C at 1.51 Å on z."""
    atoms = [Atom('N'), Atom('C', None, [0, 0, 1.51])]
    for k in range(3):
        t = 2 * np.pi * k / 3
        atoms += [Atom('H', None, [0.96 * np.cos(t), 0.96 * np.sin(t), -0.36]),
                  Atom('H', None, [-1.03 * np.cos(t), -1.03 * np.sin(t), 1.87])]
    return atoms


def octahedral_hydrate(metal, distance):
    atoms = [Atom(metal)]
    for v in np.vstack([np.eye(3), -np.eye(3)]):
        side = 0.76 * np.roll(np.abs(v), 1)
        atoms += [Atom('O', None, distance * v)]
        atoms += [Atom('H', None, (distance + 0.59) * v + s * side) for s in (1, -1)]
    return atoms


def test_onium_ions_keep_their_extra_bond():
    """N has 3 bonds and O 2 by valence, one more by the lone pair: CH3NH3+ has
    7 bonds, and H3O+ 3, also when no two O-H distances are equal."""
    assert len(chemistry.bonds(*elements_and_positions(methylammonium()))) == 7
    x = [[0, 0, 0], [0.95, 0, -0.2], [-0.5, 0.86, -0.2], [-0.5, -0.89, -0.2]]
    assert chemistry.bonds(['O', 'H', 'H', 'H'], x) == [(0, 1), (0, 2), (0, 3)]
    m = Molecule()
    m.set_atoms([Atom(e, None, p) for e, p in zip('OHHH', x)])
    m.set_tolerance(0.001)              # C1: no symmetry averages the lengths
    m.relax()
    assert [Internal((0, h)).value(m.positions) for h in (1, 2, 3)] == \
        pytest.approx([0.97] * 3, abs=0.01)                             # 0.66 + 0.31


def test_carbon_takes_no_fifth_bond():
    e, x = elements_and_positions(presets.methane())
    assert len(chemistry.bonds([*e, 'H'], np.vstack([x, [0, 0, 1.2]]))) == 4


def test_iodine_atoms_on_one_carbon_are_not_bonded():
    """I-I in CI4 is 2.14·√(8/3) = 3.49 Å, 1.26 times twice the radius 1.39."""
    corners = np.array([(1, 1, 1), (-1, -1, 1), (-1, 1, -1), (1, -1, -1)]) / np.sqrt(3)
    x = np.vstack([np.zeros(3), 2.14 * corners])
    assert chemistry.bonds(['C', 'I', 'I', 'I', 'I'], x) == [(0, 1), (0, 2), (0, 3), (0, 4)]


def test_water_binds_iron_and_touches_sodium():
    """12 O-H bonds; six dative Fe-O bonds, or six contacts to the one-bond Na."""
    e, x = elements_and_positions(octahedral_hydrate('Fe', 2.1))
    pairs = chemistry.bonds(e, x)
    assert len(pairs) == 18 and chemistry.weak_bonds(e, x, pairs) == []
    e, x = elements_and_positions(octahedral_hydrate('Na', 2.4))
    pairs = chemistry.bonds(e, x)
    assert len(pairs) == 12
    assert chemistry.weak_bonds(e, x, pairs) == [(0, 1 + 3 * k) for k in range(6)]


def test_hydrogen_bond_of_the_water_dimer():
    """H...O is 2.91 - 0.96 = 1.95 Å, on the O-O line; gone at 2.6 Å (the limit
    is 0.9·(1.20 + 1.52) = 2.45 Å) and when the donor turns its H away."""
    e, x = elements_and_positions(presets.water_dimer())
    pairs = chemistry.bonds(e, x)
    assert pairs == [(0, 1), (0, 2), (3, 4), (3, 5)]
    assert chemistry.weak_bonds(e, x, pairs) == [(1, 3)]
    far = x + np.outer([0, 0, 0, 1, 1, 1], [0, 0, 0.65])
    assert chemistry.weak_bonds(e, far, pairs) == []
    turned = x.copy()
    turned[1] = [-0.96, 0, 0]
    assert chemistry.weak_bonds(e, turned, chemistry.bonds(e, turned)) == []


def test_no_hydrogen_bond_from_carbon_or_within_ammonium():
    x = [[0, 0, 0], [0, 0, 1.09], [0, 0, 3.0]]
    assert chemistry.weak_bonds(['C', 'H', 'O'], x, [(0, 1)]) == []
    e, x = elements_and_positions(methylammonium())
    assert chemistry.weak_bonds(e, x, chemistry.bonds(e, x)) == []


@pytest.mark.parametrize('noise', [0.0, 0.004])
def test_zundel_proton_is_shared(noise):
    """Two half bonds, 0.97 + 0.71 log10 2 = 1.184 Å each: O-O 2.37 Å."""
    atoms = presets.zundel()
    rng = np.random.default_rng(3)
    for a in atoms:
        a.position = a.position + noise * rng.normal(size=3)
    m = relaxed(atoms)
    assert m.weak_bonds() == [(0, 1), (0, 4)] and len(m.bonds()) == 6
    assert Internal((0, 1)).value(m.positions) == pytest.approx(0.97 + DOUBLE, abs=0.01)
    assert Internal((1, 4)).value(m.positions) == pytest.approx(2 * (0.97 + DOUBLE), abs=0.02)


def test_proton_nearer_to_one_water_has_a_bond_and_a_hydrogen_bond():
    atoms = presets.zundel()
    atoms[0].position = np.array([0.15, 0, 0])              # 1.045 Å and 1.345 Å
    e, x = elements_and_positions(atoms)
    pairs = chemistry.bonds(e, x)
    assert (0, 1) in pairs and (0, 4) not in pairs
    assert chemistry.weak_bonds(e, x, pairs) == [(0, 4)]


def test_diborane_bridges():
    """B-H-B: half bonds of 0.84 + 0.31 + 0.71 log10 2 = 1.364 Å; not weak bonds.
    (B-B, 1.76 Å, is within the radii and counts as a bond too.)"""
    atoms = [Atom('B', None, [s * 0.88, 0, 0]) for s in (1, -1)]
    atoms += [Atom('H', None, [0, 0, s * 0.98]) for s in (1, -1)]
    atoms += [Atom('H', None, [s * 1.45, t * 1.03, 0]) for s in (1, -1) for t in (1, -1)]
    e, x = elements_and_positions(atoms)
    pairs = chemistry.bonds(e, x)
    assert {(0, 2), (0, 3), (1, 2), (1, 3)} <= set(pairs)
    assert chemistry.weak_bonds(e, x, pairs) == []
    orders = chemistry.bond_orders(e, pairs)
    assert orders[(0, 2)] == 0.5 and orders[(0, 4)] == 1


def test_ghosts_have_no_bonds():
    m = Molecule()
    m.set_atoms([Atom('O', None, [0, 0, 0], ghost=True), *presets.water_dimer()[1:]])
    assert m.bonds() == [(3, 4), (3, 5)] and m.weak_bonds() == []


# -------------------------------------------------- hydrogen bonds under Relax
H_BOND = 0.97 + 0.71 * np.log10(20)         # Pauling's rule for bond order 0.05: 1.894 Å


@pytest.mark.parametrize('shift, angle, axis', [
    ([0, 0, 0], 0, (0, 1, 0)), ([0, 0, 1.0], 0, (0, 1, 0)), ([0, 0, -0.5], 0, (0, 1, 0)),
    ([1.5, 0, 0], 0, (0, 1, 0)), ([0, 1.0, 0.3], 0, (0, 1, 0)),
    ([0, 0, 0.5], 180, (0, 1, 0)), ([0.5, 0.8, 0.4], 130, (1, 2, 3))])
def test_relax_restores_a_moved_water_dimer(shift, angle, axis):
    """However the second water was moved and turned: one hydrogen bond, straight
    at H, tetrahedral at the acceptor with its two own H."""
    atoms = presets.water_dimer()
    turn, centre = pg.rotation(axis, np.radians(angle)), atoms[3].position.copy()
    for a in atoms[3:]:
        a.position = turn @ (a.position - centre) + centre + shift
    m = relaxed(atoms)
    (pair,), x = m.weak_bonds(), m.positions
    h, a = pair if m.atoms[pair[0]].element == 'H' else pair[::-1]
    donor, = m.neighbours(h)
    assert Internal((h, a)).value(x) == pytest.approx(H_BOND, abs=0.01)
    assert Internal((donor, a)).value(x) == pytest.approx(0.97 + H_BOND, abs=0.01)
    own = m.neighbours(a)
    angles = [Internal((p, a, q)).value(x) for p, q in ((h, own[0]), (h, own[1]), own)]
    assert np.degrees(angles) == pytest.approx([TETRAHEDRAL] * 3, abs=1)
    assert m.relax() == 0


def test_carbonyl_accepts_at_120_degrees():
    """H2C=O...H-OH: two lone pairs in the plane, so C=O...H is 120°."""
    atoms = [Atom('C'), Atom('O', None, [0, 0, 1.21]), Atom('H', None, [0.94, 0, -0.54]),
             Atom('H', None, [-0.94, 0, -0.54]), Atom('H', None, [1.4, 0, 2.6]),
             Atom('O', None, [2.0, 0, 3.35]), Atom('H', None, [2.9, 0, 3.0])]
    m = relaxed(atoms)
    assert m.weak_bonds() == [(1, 4)]
    angle = Internal((0, 1, 4)).value(m.positions)
    assert np.degrees(angle) == pytest.approx(120, abs=1)


def test_no_hydrogen_bond_within_a_small_ring_or_from_far():
    """The O-H of glycol would close a ring of five; 5 Å is out of reach."""
    e = ['O', 'C', 'C', 'O', 'H']
    x = np.array([[0, 0, 0], [1.4, 0, 0], [2.0, 1.4, 0], [1.0, 2.3, 0], [0.2, 0.95, 0]], float)
    neighbours = {0: [1, 4], 1: [0, 2], 2: [1, 3], 3: [2], 4: [0]}
    assert chemistry.hydrogen_bonds(e, x, neighbours, 1.3, 90)
    assert chemistry._partners_to_relax(e, x, neighbours) == []
    atoms = presets.water_dimer()
    for a in atoms[3:]:
        a.position = a.position + [0, 0, 3.05]
    assert relaxed(atoms).weak_bonds() == []


def test_a_disordered_water_cluster_keeps_its_molecules():
    """Eight waters turned at random: hydrogen bonds that contradict each other
    must not stretch the O-H bonds (0.97 Å)."""
    rng, atoms = np.random.default_rng(1), []
    for corner in np.ndindex(2, 2, 2):
        turn = pg.rotation(rng.normal(size=3), rng.uniform(0, 3))
        o = 3.0 * np.array(corner) + rng.normal(0, 0.1, 3)
        atoms += [Atom('O', None, o)]
        atoms += [Atom('H', None, o + turn @ [s * 0.76, 0.59, 0]) for s in (1, -1)]
    m = relaxed(atoms)
    assert m.bonds() == [(3 * k, 3 * k + h) for k in range(8) for h in (1, 2)]
    lengths = [Internal(p).value(m.positions) for p in m.bonds()]
    assert lengths == pytest.approx([0.97] * 16, abs=0.06) and len(m.weak_bonds()) >= 6


@pytest.mark.parametrize('group', ['C1', 'Cs', 'C3v', 'D2h', 'S4', 'Td', 'Ih'])
def test_near_pairs_against_plain_loops(group):
    """All atoms, and one per orbit with the images from the group, against a double loop;
    a ghost orbit takes no part."""
    rng = np.random.default_rng(8)
    m = Molecule()
    m.set_atoms([], locked_group=group)
    for label in ('C', 'H*', 'O', 'H'):
        m.add_atom(Atom.from_label(label, rng.normal(size=3) + [0.6, 0.9, 1.2]))
    m.add_atom(Atom('H', position=m.atoms[0].position + [0.3, 0.5, 0.9]))      # bonded
    real = [a for a in m.atoms if not a.ghost]
    e, x = [a.element for a in real], np.array([a.position for a in real])
    expected = {}
    for i in range(len(e)):
        for j in range(i + 1, len(e)):
            ratio = np.linalg.norm(x[i] - x[j]) / (covalent_radius(e[i]) + covalent_radius(e[j]))
            if ratio < 1.3:
                expected[i, j] = pytest.approx(ratio, abs=1e-9)
    assert expected
    assert chemistry.near_pairs(e, x) == expected
    perms = np.array([[np.linalg.norm(x - g @ y, axis=1).argmin() for y in x]
                      for g in pg.standard_operations(group)])
    assert chemistry.near_pairs(e, x, perms) == expected
    unlocked = Molecule()
    unlocked.set_atoms(m.atoms)
    assert m.bonds() == unlocked.bonds() and m.weak_bonds() == unlocked.weak_bonds()
