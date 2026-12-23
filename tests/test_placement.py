"""Where the draw tool puts bonded atoms.  Oracles: ideal angles and positions by hand,
and the irreps of each orbit from the character tables (``disp.decompose``)."""
import numpy as np
import pytest

from ocellus import displacement as disp
from ocellus import placement
from ocellus import pointgroups as pg
from ocellus import symmetry as sym
from ocellus.elements import Atom, covalent_radius
from ocellus.molecule import Molecule
from ocellus.presets import benzene, methane, water

RIGHT, UP = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])


def locked(group, *atoms):
    m = Molecule()
    m.set_atoms([Atom(e, None, x) for e, x in atoms], locked_group=group)
    return m


def gamma(group, position):
    """Γ of the displacements of the orbit of ``position``."""
    ops = pg.standard_operations(group)
    orbit = [q for _, q, _, _ in sym.expand([(None, position)], ops)]
    perms = sym.permutations(orbit, ['X'] * len(orbit), ops, 1e-6)
    return disp.decompose(group, ops, perms, range(len(orbit)))


def directions_at(molecule, i, element='H', everywhere=False):
    _, site = molecule._bonding_site(i)
    bond = covalent_radius(site.element) + covalent_radius(element)
    return placement.directions(site, bond, UP, everywhere)


def offered(ways, wanted, degrees=0.1):
    return np.max(ways @ pg.unit(wanted)) > np.cos(np.radians(degrees))


def towards(wanted):
    return lambda d: -(d @ pg.unit(wanted))


def test_third_and_fourth_corner_of_a_tetrahedron():
    c, *h = methane()
    m = Molecule()
    m.set_atoms([c, *h[:2]])
    ways = directions_at(m, 0)
    assert all(offered(ways, missing.position) for missing in h[2:])
    assert not any(offered(ways, there.position, 59) for there in h[:2])


def test_periplanar_and_gauche():
    """H-C-C with the C-C bond along z: anti, syn and gauche hydrogens on the second C."""
    m = Molecule()
    m.set_atoms([Atom('C', None, [0, 0, 0]), Atom('C', None, [0, 0, 1.53]),
                 Atom('H', None, [1.03, 0, -0.36])])
    ways = directions_at(m, 1)
    s, c = np.sqrt(8) / 3, 1 / 3
    for degrees in (0, 60, 120, 180, 240, 300):
        t = np.radians(degrees)
        assert offered(ways, [s * np.cos(t), s * np.sin(t), c])
    assert offered(ways, [0, 0, 1])                                 # linear
    assert offered(ways, [-np.sqrt(3) / 2, 0, 0.5])                 # trigonal, anti


def test_fan_of_a_threefold_axis():
    """360°/3/4 = 30° steps around the C3 axis, from a mirror plane on."""
    ways = directions_at(locked('C3v', ('N', [0, 0, 0])), 0)
    for k in range(12):
        t = np.radians(30 * k)
        assert offered(ways, [np.cos(t), np.sin(t), 0])
    assert offered(ways, UP) and offered(ways, -UP)


def test_axes_of_a_cubic_centre():
    ways = directions_at(locked('Oh', ('S', [0, 0, 0])), 0, 'F')
    for axis in ([1, 0, 0], [0, 0, -1], [1, 1, 1], [-1, 1, -1], [1, 1, 0], [0, -1, 1]):
        assert offered(ways, axis)
    assert len(ways) == 6 + 8 + 12


@pytest.mark.parametrize('group, position', [
    ('C2v', [0, 0, 1.0]), ('C2v', [0, 1.0, 0.4]), ('C2v', [0.9, 1.0, 0.4]),
    ('D6h', [1.4, 0, 0]), ('D6h', [0, 0, 1.3]), ('D6h', [1.4, 0, 1.2]),
    ('Td', [0.8, 0.8, 0.8]), ('Td', [0, 0, 1.5]), ('Oh', [1.5, 0, 0]), ('Oh', [1.2, 1.2, 0]),
    ('C4v', [1.2, 0, 0.3]), ('C4v', [1.0, 1.0, 0.3]), ('D3d', [0, 0, 0.77]),
])
def test_ctrl_same_irreps_alt_other_irreps(group, position):
    m = locked(group, ('C', position))
    i = 0
    before, r = gamma(group, m.unique_atoms[0].position), np.linalg.norm(m.positions[i])
    beyond = m.position_beyond(i, 'H', RIGHT, UP)
    bond = covalent_radius('C') + covalent_radius('H')
    assert np.linalg.norm(beyond) == pytest.approx(r + bond)
    assert np.allclose(np.cross(beyond, m.positions[i]), 0, atol=1e-9)
    assert gamma(group, m._snap(beyond)) == before
    for wanted in np.vstack([np.eye(3), -np.eye(3), [[1, 2, 3]]]):
        other = m.bonded_position(i, 'H', towards(wanted), RIGHT, UP, other_site=True)
        assert other is not None
        assert np.linalg.norm(other - m.positions[i]) == pytest.approx(bond)
        assert gamma(group, m._snap(other)) != before


def test_ctrl_goes_beyond_the_atoms_in_the_way():
    m = Molecule()
    m.set_atoms(benzene())
    new = m.position_beyond(0, 'H', RIGHT, UP)
    centre = m.positions.mean(0)
    radial = np.linalg.norm(m.positions - centre, axis=1)
    assert np.linalg.norm(new - centre) == pytest.approx(
        radial[1] + 2 * covalent_radius('H'), abs=1e-3)
    assert np.linalg.norm(m.positions - new, axis=1).min() > 0.5


def test_no_place_with_the_same_irreps_as_the_centre():
    assert locked('Td', ('C', [0, 0, 0])).position_beyond(0, 'H', RIGHT, UP) is None
    on_axis = locked('C3v', ('N', [0, 0, 0])).position_beyond(0, 'H', RIGHT, UP)
    assert np.allclose(on_axis[:2], 0) and abs(on_axis[2]) > 0.5


def test_no_other_irreps_without_symmetry():
    m = locked('C1', ('C', [0.3, 0.2, 0.1]))
    assert m.bonded_position(0, 'H', None, RIGHT, UP, other_site=True) is None
    assert m.bonded_position(0, 'H', None, RIGHT, UP) is not None


def test_free_molecule_uses_the_detected_group():
    """Alt on an H of water: off the molecular plane or onto the axis;
    ctrl: in the plane, along the line from the centre."""
    m = Molecule()
    m.set_atoms(water())
    new = m.position_beyond(1, 'H', RIGHT, UP)
    assert new[0] == pytest.approx(0, abs=1e-9)
    other = m.bonded_position(1, 'H', towards(RIGHT), RIGHT, UP, other_site=True)
    assert abs(other[0]) > 0.1 or abs(other[1]) < 1e-6


def test_small_groups_get_points_in_between():
    """Between two staggered hydrogens (60° apart around the bond) there is another one;
    the ideal ones stay, and the middle of the ball still picks an ideal one."""
    m = Molecule()
    m.set_atoms([Atom('C', None, [0, 0, 0]), Atom('C', None, [0, 0, 1.53]),
                 Atom('H', None, [1.03, 0, -0.36])])
    _, site = m._bonding_site(1)
    ideal = placement.directions(site, 1.07, UP, between=False)
    ways = placement.directions(site, 1.07, UP)
    assert np.allclose(ways[:len(ideal)], ideal)
    s, c = np.sqrt(8) / 3, 1 / 3
    a, b = [s / 2, s * np.sqrt(3) / 2, c], [-s / 2, s * np.sqrt(3) / 2, c]
    assert offered(ways, np.add(a, b)) and not offered(ideal, np.add(a, b))
    chosen = m.bonded_position(1, 'H', None, RIGHT, UP) - m.positions[1]
    assert offered(ideal, chosen)
    assert max(ways @ site.neighbours[0]) < 0.52            # still clear of the bond


def test_missing_corners_of_a_tetrahedron_get_points_in_between():
    """CH2: the arc between the two missing corners is 109.47°: 3 points, 27.4° apart."""
    c, *h = methane()
    m = Molecule()
    m.set_atoms([c, *h[:2]])
    ways = directions_at(m, 0)
    p, q = (pg.unit(x.position) for x in h[2:])
    gap = np.arccos(p @ q)
    for t in (0.25, 0.5, 0.75):
        assert offered(ways, np.sin((1 - t) * gap) * p + np.sin(t * gap) * q, 8)
