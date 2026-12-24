"""Groups, sites and orbit irreps of the examples, and locked editing."""
import numpy as np
import pytest

from ocellus import pointgroups as pg
from ocellus import presets
from ocellus import symmetry as sym
from ocellus.analysis import analyze, standard_coordinates
from ocellus.elements import Atom
from ocellus.io import read_qray, write_qray
from ocellus.molecule import Molecule


def in_random_frame(atoms, seed=3):
    """Detection must not depend on the input frame: rotate and shift."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return [a.moved_to(q @ a.position + [1.3, -0.4, 2.2]) for a in atoms]


def run(atoms, tol=0.05, chosen_group=None):
    atoms = in_random_frame(atoms)
    return atoms, analyze(atoms, tol=tol, chosen_group=chosen_group)


@pytest.mark.parametrize('make,electronic,description', [
    (presets.water, 'C2v', 'C2v'),
    (presets.ammonia, 'C3v', 'C3v'),
    (presets.methane, 'Td', 'Td'),
    (presets.ch3d, 'Td', 'C3v'),
    (presets.ethane, 'D3d', 'D3d'),
    (presets.benzene, 'D6h', 'D6h'),
    (presets.sf6, 'Oh', 'Oh'),
    (presets.co2, 'D∞h', 'D2h'),
])
def test_groups(make, electronic, description):
    _, result = run(make())
    assert result.electronic_group == electronic
    assert result.description_group == description
    assert result.valid


def test_ch3d_sites_and_irreps():
    atoms, result = run(presets.ch3d())
    assert result.site_group[:3] == ['C3v', 'C3v', 'Cs']
    # displacements (Cotton): C and D on the axis A1 + E each, the H3 orbit 2A1 + A2 + 3E
    assert result.orbit_irreps[:3] == ['A1 + E', 'A1 + E', '2A1 + A2 + 3E']
    assert len(result.unique) == 3
    coords = standard_coordinates([a.position for a in atoms], result)
    h_rep = next(i for i in result.unique if result.orbit[i] == result.orbit[2])
    # the H representative lies in the xz plane (σv = xz), x > 0; D is on z
    assert abs(coords[h_rep][1]) < 1e-6 and coords[h_rep][0] > 0
    assert abs(coords[1][2]) > 1.0


def test_subgroup_choice():
    _, result = run(presets.benzene(), chosen_group='D2h')
    assert result.description_group == 'D2h'
    assert 'C2v' in result.group_choices and 'C6v' in result.group_choices
    sizes = sorted(np.sum(result.orbit == k) for k in set(result.orbit))
    assert sizes == [2, 2, 4, 4]


def test_water_irreps():
    _, result = run(presets.water())
    # O: x, y, z = A1 + B1 + B2; the H pair: 2A1 + A2 + 2B2 + B1 (molecule in yz) or with
    # B1 and B2 swapped (molecule in xz)
    assert result.orbit_irreps[0] == 'A1 + B1 + B2'
    assert result.orbit_irreps[1] in ('2A1 + A2 + B1 + 2B2', '2A1 + A2 + 2B1 + B2')


CH3D = """geometry {
  group C3v
  C      0        0   0
  H(2)   0        0   1.09
  H      1.0277   0  -0.3633
}
"""


def test_locked_editing_moves_whole_orbits():
    geo = read_qray(CH3D)
    m = Molecule()
    m.set_atoms(geo.atoms, locked_group=geo.group)
    assert len(m.atoms) == 5
    result = m.analysis()
    assert result.electronic_group == 'Td' and result.description_group == 'C3v'
    text = write_qray(*m.unique_atom_block())
    assert 'H(2)' in text and '1.0277' in text and 'group C3v' in text
    m.move_atom(3, m.atoms[3].position * 1.1)      # one H image moves all three
    assert len(m.atoms) == 5
    d = next(k for k, a in enumerate(m.atoms) if a.isotope == 2)
    m.move_atom(d, m.atoms[d].position + [0.05, 0, 0])    # D snaps back onto the axis
    assert len(m.atoms) == 5
    m.move_atom(d, m.atoms[d].position + [0.6, 0, 0])     # D leaves the axis: three D
    assert len(m.atoms) == 7
    m.lock(False)
    free = Molecule()
    free.set_atoms(m.atoms)
    assert free.analysis().description_group == 'C3v'


# Finite subgroups of the infinite groups, by hand (n ≤ 8): a lone atom has
# every group; D∞h has all axial groups (Cn, Cnv, Cnh, Dn, Dnh, Dnd, S2n), Ci,
# Cs, C1 but no cubic one; C∞v only Cn, Cnv, Cs, C1.
AXIAL = {f'{f}{n}{s}' for n in range(2, 9) for f, s in
         (('C', ''), ('C', 'v'), ('C', 'h'), ('D', ''), ('D', 'h'), ('D', 'd'))}
D_INF_H = AXIAL | {'S4', 'S6', 'S8', 'Ci', 'Cs', 'C1'}
C_INF_V = {f'C{n}{s}' for n in range(2, 9) for s in ('', 'v')} | {'Cs', 'C1'}


@pytest.mark.parametrize('atoms,highest,default,choices', [
    ([('C', 0.0)], 'Kh', 'D2h', set(pg.group_names())),
    ([('O', -1.16), ('C', 0.0), ('O', 1.16)], 'D∞h', 'D2h', D_INF_H),
    ([('H', -0.64), ('Cl', 0.64)], 'C∞v', 'C2v', C_INF_V),
])
def test_infinite_group_choices(atoms, highest, default, choices):
    """A lone atom or a linear molecule may be described in any finite subgroup."""
    atoms, result = run([Atom(e, position=[0, 0, z]) for e, z in atoms])
    assert result.highest_description_group == highest
    assert result.description_group == default
    assert set(result.group_choices) == choices
    for name in ('D6h', 'C4v', 'Cs', 'Td'):
        if name in choices:
            chosen = analyze(atoms, tol=0.05, chosen_group=name)
            assert chosen.description_group == name and chosen.valid


def test_lone_atom_takes_non_abelian_groups():
    """One atom at the centre can be described in any group."""
    m = Molecule()
    m.add_atom(Atom('C', position=[0.0, 0.0, 0.0]))
    for name in ('Td', 'Oh', 'Ih', 'C3v'):
        assert m.choose_group(name) == 0.0
        assert m.analysis().description_group == name
    m.force_group('Td')
    assert m.choose_group('C3v') == 0.0 and m.locked_group == 'C3v'


def test_undo_redo():
    m = Molecule()
    m.set_atoms(presets.water())
    m.delete([1])
    assert len(m.atoms) == 2
    m.undo()
    assert len(m.atoms) == 3
    m.redo()
    assert len(m.atoms) == 2


def test_free_mode_export():
    m = Molecule()
    m.set_atoms(in_random_frame(presets.ch3d()))
    text = write_qray(*m.unique_atom_block(), digits=4)
    assert 'group C3v' in text and '1.0277' in text and '-0.3633' in text


# Site choices.  Orbit sizes by hand: |G| / |site group|.
def test_site_choices_of_ammonia_h():
    from ocellus import symmetry as sym
    choices = sym.site_choices('C3v', np.array([0.9377, 0, -0.3873]))
    assert [(c.element, c.site_group, c.count) for c in choices] == [
        ('C3', 'C3v', 1), ('σv', 'Cs', 3), ('general', 'C1', 6)]
    assert [c.current for c in choices] == [False, True, False]
    # Γ (Cotton): on the axis A1 + E; on σv 2A1 + A2 + 3E; general 3 × regular
    assert [c.irreps for c in choices] == ['A1 + E', '2A1 + A2 + 3E', '3A1 + 3A2 + 6E']


def test_site_choices_in_oh_from_the_c4_axis():
    from ocellus import symmetry as sym
    ops = pg.standard_operations('Oh')
    choices = sym.site_choices('Oh', np.array([0, 0, 1.5]))
    assert sorted(c.count for c in choices) == [1, 6, 8, 12, 24, 24, 48]
    for c in choices:
        stabiliser = [g for g in ops if np.linalg.norm(g @ c.position - c.position) < 1e-6]
        assert len(stabiliser) * c.count == 48
        assert pg.name_group(np.array(stabiliser)) == c.site_group
        images = np.array([g @ c.position for g in ops])
        d = np.linalg.norm(images - c.position, axis=1)
        assert d[d > 1e-6].min(initial=9) > 0.5            # the 0.5 Å snap keeps it there


def test_set_site_grows_and_merges_the_orbit():
    m = Molecule()
    m.set_atoms(presets.ammonia())
    assert m.lock(True)
    h = next(i for i, a in enumerate(m.atoms) if a.element == 'H')
    general = next(c for c in m.site_choices(h) if c.element == 'general')
    i = m.set_site(h, general)
    assert len(m.atoms) == 1 + 6
    axis = next(c for c in m.site_choices(i) if c.element == 'C3')
    m.set_site(i, axis)
    assert len(m.atoms) == 2
    m.undo()
    m.undo()
    assert len(m.atoms) == 4


# ------------------------------------------------------------ free parameters
def names_and_values(name, x):
    return [(n, round(float(v @ np.asarray(x, float)), 6))
            for n, v in sym.free_parameters(name, x)]


def test_free_parameters_by_site():
    """By hand: centre none; C3v axis z; σv(xz) x and z; Td's C3 axis r = |x|;
    a D5d σd plane not on a coordinate plane: r = sqrt(x² + y²) and z; C1 x y z."""
    assert sym.free_parameters('Td', [0, 0, 0]) == []
    assert names_and_values('C3v', [0, 0, 0.12]) == [('z', 0.12)]
    assert names_and_values('C3v', [0.94, 0, 0.39]) == [('x', 0.94), ('z', 0.39)]
    h = 0.629 * np.ones(3)
    assert names_and_values('Td', h) == [('r', round(float(np.linalg.norm(h)), 6))]
    c = [1.15 * np.cos(np.pi / 10), 1.15 * np.sin(np.pi / 10), 1.7]     # on a σd of D5d
    assert names_and_values('D5d', c) == [('r', 1.15), ('z', 1.7)]
    assert names_and_values('C1', [1, 2, 3]) == [('x', 1), ('y', 2), ('z', 3)]


def test_free_parameters_are_orthonormal_and_fixed_by_the_site():
    for name, x in (('Oh', [1.0, 1.0, 0.0]), ('Ih', [0.3, 0.0, 1.1]), ('D5d', [1.0, 0.4, 1.7])):
        vectors = np.array([v for _, v in sym.free_parameters(name, x)])
        assert np.allclose(vectors @ vectors.T, np.eye(len(vectors)))
        site = [g for g in pg.standard_operations(name) if np.allclose(g @ x, x)]
        assert all(np.allclose(g @ v, v) for g in site for v in vectors)


def test_setting_a_free_parameter_moves_the_orbit():
    m = Molecule()
    m.set_atoms(presets.methane())
    m.lock(True)
    h = next(i for i, a in enumerate(m.atoms) if a.element == 'H')
    m.set_free_parameter(h, 'r', 1.2)
    x = m.positions
    assert [np.linalg.norm(x[i] - x[0]) for i in range(1, 5)] == pytest.approx([1.2] * 4)
    assert m.analysis().description_group == 'Td'
    m = Molecule()
    m.set_atoms(presets.ammonia())
    m.lock(True)
    h = next(i for i, a in enumerate(m.atoms) if a.element == 'H')
    z = m.atoms[h].position[2]
    h = m.set_free_parameter(h, 'x', 1.0)
    assert dict((n, v) for n, _, v in m.free_parameters(h)) == pytest.approx({'x': 1.0, 'z': z})
    assert len(m.atoms) == 4 and m.analysis().description_group == 'C3v'
    with pytest.raises(ValueError):
        m.set_free_parameter(h, 'y', 0.5)


@pytest.mark.parametrize('group', ['Oh', 'Ih'])
def test_electronic_group_of_a_locked_cubic_group(group):
    """Locked, only higher groups are searched; unlocked, the full search finds the same."""
    general = [Atom('C', position=[0.7, 1.4, 3.1]), Atom('H', position=[1.1, 2.3, 4.2])]
    order = len(pg.standard_operations(group))
    molecule = Molecule()
    molecule.set_atoms(general, locked_group=group)
    assert len(molecule.atoms) == 2 * order
    assert molecule.analysis().electronic_group == group
    assert run(molecule.atoms)[1].electronic_group == group
    # a lone atom in the centre has every operation
    molecule.set_atoms([Atom('Fe', position=[0, 0, 0])], locked_group=group)
    assert molecule.analysis().electronic_group == 'Kh'


@pytest.mark.parametrize('make, highest, locked', [
    (presets.benzene, 'D6h', 'D2h'), (presets.benzene, 'D6h', 'C2v'),
    (presets.sf6, 'Oh', 'D4h'), (presets.sf6, 'Oh', 'D3d'), (presets.methane, 'Td', 'C3v'),
    (presets.ethane, 'D3d', 'Cs'), (presets.ch3d, 'Td', 'C3v')])
def test_electronic_group_higher_than_the_locked_one(make, highest, locked):
    """A molecule locked into a subgroup keeps its true electronic group."""
    molecule = Molecule()
    molecule.set_atoms(make())
    molecule.choose_group(locked)
    molecule.lock(True)
    assert molecule.locked_group == locked
    assert molecule.analysis().electronic_group == highest


def test_nearest_atoms_against_plain_loops():
    """Any rotation of atoms with crowded and empty distances from the centre: where an
    equal atom is within six tolerances of the image, the search finds the nearest."""
    rng = np.random.default_rng(12)
    x = np.vstack([rng.normal(size=(60, 3)), 9 * pg.unit(rng.normal(size=3))[None]])
    labels = list(rng.choice(['C', 'H'], 60)) + ['O']
    matcher = sym.AtomMatcher(x, labels, 0.1)
    matrices = np.array([np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(20)]
                        + [np.eye(3)])
    index, distance = matcher.nearest(slice(None), matrices)
    found = 0
    for g, near, apart in zip(matrices, index, distance):
        for i in range(len(x)):
            d, j = min((np.linalg.norm(g @ x[i] - x[j]), j) for j in range(len(x))
                       if labels[j] == labels[i])
            assert labels[near[i]] == labels[i]
            assert apart[i] == pytest.approx(np.linalg.norm(g @ x[i] - x[near[i]]))
            if d < 0.6:
                assert near[i] == j
                found += 1
    assert found > 200


# -------------------------------------------------------------- asymmetric units
@pytest.mark.parametrize('locked', [False, True])
@pytest.mark.parametrize('preset, group, count', [
    ('Water (C2v)', None, 2), ('Methane (Td)', None, 4), ('Methane (Td)', 'C1', 1),
    ('Benzene (D6h)', None, 6), ('Benzene (D6h)', 'Ci', 2), ('SF6 (Oh)', None, 6)])
def test_next_unit_shows_every_unit_once(preset, group, count, locked):
    """Counts by hand: with one orbit of n atoms off the centre there are n units;
    benzene's H follow their C."""
    from ocellus.molecule import Molecule
    m = Molecule()
    m.set_atoms(presets.PRESETS[preset]())
    if group:
        m.choose_group(group)
    m.lock(locked)
    before, frame = m.positions, m.analysis().frame
    labels = [a.label for a in m.atoms]
    start, seen = m.analysis().unique, []
    for k in range(count):
        number, total = m.next_unit()
        result = m.analysis()
        seen.append(frozenset(result.unique))
        assert (number, total) == ((k + 1) % count + 1, count)
        assert sorted(result.orbit[result.unique]) == list(range(result.orbit.max() + 1))
        assert np.array_equal(m.positions, before) and np.allclose(result.frame, frame)
        # the exported block generates the same molecule
        name, block = m.unique_atom_block()
        read = Molecule()
        read.set_atoms([Atom.from_label(label, x) for label, x in block], locked_group=name)
        assert sorted(a.label for a in read.atoms) == sorted(labels)
        distances = [np.sort(np.linalg.norm(x[:, None] - x[None], axis=2).ravel())
                     for x in (read.positions, before)]
        assert np.allclose(*distances, atol=0.02)
    assert len(set(seen)) == count
    assert set().union(*seen) == set(range(len(m.atoms)))
    assert m.analysis().unique == start


def test_locked_block_keeps_the_unique_atoms_as_given():
    """The atoms shown as unique are those of the block, also with negative coordinates."""
    from ocellus.molecule import Molecule
    m = Molecule()
    given = [Atom('O', None, [0, 0, 0]), Atom('H', None, [-0.757, 0, -0.587])]
    m.set_atoms(given, locked_group='C2v')
    shown = [m.atoms[u].position for u in m.analysis().unique]
    assert np.allclose(shown, [a.position for a in given])
    m.next_unit()
    assert np.allclose(m.unique_atom_block()[1][1][1], [0.757, 0, -0.587])
