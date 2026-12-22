"""Relax's rules of thumb.  Expected values by hand: Cordero's radii (C 0.76,
H 0.31, O 0.66), Pauling's d(n) = d(1) - 0.71 log10 n, the tetrahedral angle
arccos(-1/3), and symmetry averaging Kekulé bonds."""

import numpy as np
import pytest

from ocellus import chemistry, presets
from ocellus.elements import Atom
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
    assert chemistry.bonds(['O', 'H', 'H'], x) == [(0, 1), (0, 2)]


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
    """Paul (2026-12-22): repeated Relax made the numbers creep."""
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
