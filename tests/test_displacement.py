"""Build mode (forcing groups, snapping) and displacement mode.

Oracles: kernels of the irreps derived by hand from the character tables, and
the group the detection finds against the operations that leave the
displacement invariant (linear algebra, no detection)."""
import itertools

import numpy as np
import pytest

from ocellus import displacement as disp
from ocellus import pointgroups as pg
from ocellus import presets
from ocellus.elements import Atom
from ocellus.molecule import Molecule


def molecule(atoms, lock=False):
    m = Molecule()
    m.set_atoms(atoms)
    if lock:
        assert m.lock(True)
    return m


def orbit_of(m, element):
    result = m.reference_analysis()
    i = next(i for i, a in enumerate(m.atoms) if a.element == element)
    return int(result.orbit[i]), i


# --------------------------------------------------------------- build mode
def noisy_methane(noise, seed=3):
    rng = np.random.default_rng(seed)
    atoms = presets.methane()
    for a in atoms:
        a.position = a.position + rng.normal(0, noise, 3)
    return atoms


@pytest.mark.parametrize('noise,tol', [(0.005, 0.02), (0.005, 0.2), (0.01, 0.05),
                                       (0.015, 0.1), (0.03, 0.15)])
def test_noisy_methane_is_td_from_a_tolerance_on(noise, tol):
    """Found 2026-12-22: noisy input was never Td and crashed at loose
    tolerances (the operations did not close).  Exact operations now come
    from the atom permutations; the group is Td once tol covers the noise."""
    m = molecule(noisy_methane(noise))
    m.set_tolerance(tol)
    assert m.analysis().description_group == 'Td'
    assert m.lock(True) and m.locked_group == 'Td' and len(m.atoms) == 5
    d = np.linalg.norm(m.positions[1:] - m.positions[0], axis=1)
    assert np.ptp(d) < 1e-9                     # locked: four equal C-H


def test_noisy_detection_never_crashes():
    for noise in (0.005, 0.01, 0.03, 0.08):
        for tol in (0.002, 0.02, 0.05, 0.1, 0.2, 0.4):
            m = molecule(noisy_methane(noise, seed=5))
            m.set_tolerance(tol)
            assert m.analysis().description_group in pg.group_names()


# Forcing reads the unique atoms in the new group (as Qray reads a block with
# another group line).  Orbit sizes by hand: |G| / |site group|.
def test_force_reads_the_unique_atoms_in_the_new_group():
    """Water's block in Oh: O at the origin (site Oh: 48/48 = 1).  H at
    (0, 0.7572, 0.5865) is 0.12 Å from the plane y = z, its image 0.24 Å away,
    so it snaps to (0, 0.672, 0.672): on a C2 axis, site C2v, 48/4 = 12."""
    m = molecule(presets.water())
    moved = m.choose_group('Oh')
    assert moved == pytest.approx((0.7572 - 0.5865) / np.sqrt(2), abs=1e-4)
    assert m.locked_group == 'Oh' and len(m.unique_atoms) == 2
    assert [a.element for a in m.atoms].count('O') == 1 and len(m.atoms) == 13


def test_cuboctahedron_from_oh_to_ih():
    """Paul (2026-12-21): H12 in Oh to Ih froze.  The unique H (1, 1, 0) is
    within 0.5 Å of the image across an Ih C5 axis, so it snaps onto it: an
    icosahedron (12 H at one radius, each with 5 nearest neighbours)."""
    corners = {tuple(a * b for a, b in zip(p, s)) for p in itertools.permutations((1, 1, 0))
               for s in itertools.product((1, -1), repeat=3)}
    m = molecule([Atom('H', None, np.array(c, float)) for c in sorted(corners)], lock=True)
    assert m.locked_group == 'Oh' and len(m.unique_atoms) == 1
    m.choose_group('Ih')
    assert m.locked_group == 'Ih' and len(m.atoms) == 12
    x = m.positions
    assert np.ptp(np.linalg.norm(x, axis=1)) < 1e-9
    d = np.linalg.norm(x[:, None] - x[None], axis=2)
    nearest = np.sort(d, axis=1)[:, 1]
    assert all(np.sum(np.abs(row - n) < 1e-9) == 5 for row, n in zip(d, nearest))
    m.undo()
    assert m.locked_group == 'Oh' and len(m.atoms) == 12


def test_higher_group_drops_unique_atoms_that_became_images():
    """Methane described in C2v has two H orbits; in Td they are one."""
    m = molecule(presets.methane())
    m.choose_group('C2v')
    m.lock(True)
    assert len(m.unique_atoms) == 3
    m.choose_group('Td')
    assert len(m.unique_atoms) == 2 and len(m.atoms) == 5


def test_empty_molecule_takes_any_group():
    m = molecule([])
    assert m.choose_group('Oh') == 0.0 and m.locked_group == 'Oh'
    m.add_atom(Atom('H', None, [0.3, 0.7, 1.9]))           # general point: 48 images
    assert len(m.atoms) == 48
    m.delete(range(len(m.atoms)))
    on_axis = m.snap_to_element([0.05, -0.04, 1.5])         # nearest: the C4 axis z
    assert np.allclose(on_axis, [0, 0, 1.5])
    m.add_atom(Atom('H', None, on_axis))
    assert len(m.atoms) == 6
    m.delete(range(len(m.atoms)))
    on_c3 = m.snap_to_element([1.02, 0.98, 1.0])            # nearest: a C3 axis
    m.add_atom(Atom('H', None, on_c3))
    assert len(m.atoms) == 8


def test_preview_is_the_orbit():
    m = molecule([])
    m.choose_group('C3v')
    assert len(m.preview([1.0, 0.3, 0.2])) == 6       # general point
    assert len(m.preview([1.0, 0.0, 0.2])) == 3       # on σv = xz


def test_ctrl_move_keeps_the_atom_on_its_plane():
    m = molecule(presets.ch3d(), lock=True)
    h = next(i for i, a in enumerate(m.atoms) if a.label == 'H')
    before = len(m.atoms)
    i = m.move_atom(h, m.atoms[h].position + [0.2, 0.3, 0.1], on_element=True)
    assert len(m.atoms) == before                         # still on its σv
    moved = m.move_atom(i, m.atoms[i].position + [0.0, 0.4, 0.0])
    assert len(m.atoms) == before + 3 and moved is not None   # off the plane: 6 H


# --------------------------------------------------------- displacement mode
@pytest.mark.parametrize('preset, element, irrep, expected', [
    # kernels (Cotton): C2v: B2 keeps the molecular plane; Td: ker E = D2.  Irreps that
    # are rotations of the whole molecule (water A2, B1; methane T1) are left out: they
    # give a rotated copy of the reference.
    ('water', 'H', 'A1', 'C2v'), ('water', 'H', 'B2', 'Cs'),
    ('methane', 'H', 'A1', 'Td'), ('methane', 'H', 'E', 'D2')])
def test_irrep_displacements_lower_to_the_kernel(preset, element, irrep, expected):
    m = molecule(getattr(presets, preset)(), lock=True)
    assert m.enter_displacement() and m.irrep_lock
    k, i = orbit_of(m, element)
    m.set_irrep(k, irrep)
    rng = np.random.default_rng(1)
    for _ in range(3):
        m.move_atom(i, m.atoms[i].position + rng.normal(0, 0.1, 3))
    assert np.abs(m.displacement).max() > 1e-3
    assert m.analysis().description_group == expected
    assert len(m.atoms) == len(getattr(presets, preset)())


def test_methane_carbon_along_t2():
    """C alone can only move in T2.  Along a C3 axis the group drops to C3v,
    along a C2 axis to C2v (the axis and the two σd containing it)."""
    m = molecule(presets.methane(), lock=True)
    m.enter_displacement()
    k, c = orbit_of(m, 'C')
    assert m.orbit_irrep_labels(k) == ['T2'] and m.chosen_irrep(k) is None
    m.move_atom(c, [0.2, 0.1, 0.0])                      # no A1: the lock holds it
    assert np.allclose(m.displacement, 0)
    m.set_irrep(k, 'T2')
    h = m.atoms[1].position
    m.move_atom(c, 0.1 * pg.unit(h))
    assert m.analysis().description_group == 'C3v'
    c2 = pg.unit(m.atoms[1].position + m.atoms[2].position)
    m.move_atom(c, 0.1 * c2)
    assert m.analysis().description_group == 'C2v'


def rigid_motions(positions):
    """Orthonormal columns: translations and infinitesimal rotations."""
    x = positions - positions.mean(0)
    columns = [np.tile(e, len(x)) for e in np.eye(3)]
    columns += [np.cross(e, x).ravel() for e in np.eye(3)]
    q, r = np.linalg.qr(np.array(columns).T)
    return q[:, np.abs(np.diag(r)) > 1e-8]


@pytest.mark.parametrize('preset', ['water', 'ammonia', 'methane', 'benzene', 'sf6'])
def test_random_irrep_displacement_matches_its_stabiliser(preset):
    """For an internal displacement (rigid motions projected out), the group
    detection finds exactly the operations that leave it invariant."""
    m = molecule(getattr(presets, preset)())
    m.enter_displacement()
    result = m.reference_analysis()
    reference = m.positions.copy()
    rigid = rigid_motions(reference)
    rng = np.random.default_rng(7)
    checked = 0
    for k in set(result.orbit.tolist()):
        members = m.orbit_members(k)
        for label in m.orbit_irrep_labels(k):
            basis = m._orbit_basis(k, label)
            d = np.zeros_like(reference)
            d[members] = (basis @ rng.normal(size=basis.shape[1])).reshape(-1, 3)
            d = (d.ravel() - rigid @ (rigid.T @ d.ravel())).reshape(-1, 3)
            if np.abs(d).max() < 1e-6:
                continue
            d *= 0.05 / np.abs(d).max()
            for atom, x in zip(m.atoms, reference + d):
                atom.position = x
            m.changed()
            invariant = disp.common_operations(result.operations, result.perms, d)
            assert len(m.analysis().operations) == len(invariant), (preset, k, label)
            checked += 1
    assert checked


@pytest.mark.parametrize('preset', ['water', 'ammonia', 'methane', 'ch3d', 'benzene', 'sf6'])
def test_irrep_subspaces_add_up(preset):
    """Basis ranks (eigenvalues of the projectors) against the multiplicities
    (character inner products): Σ = 3 per atom."""
    m = molecule(getattr(presets, preset)())
    m.enter_displacement()
    result = m.reference_analysis()
    table = {i.label: i for i in pg.character_table(result.description_group)}
    for k in set(result.orbit.tolist()):
        members = m.orbit_members(k)
        chi = disp.characters(result.operations, result.perms, members)
        total = 0
        for label in m.orbit_irrep_labels(k):
            irrep = table[label]
            rank = m._orbit_basis(k, label).shape[1]
            multiplicity = np.dot(chi, irrep.characters) / np.dot(irrep.characters,
                                                                  irrep.characters)
            assert rank == round(multiplicity * irrep.dimension)
            total += rank
        assert total == 3 * len(members)


def test_free_moves_lower_step_by_step_and_leaving_restores():
    m = molecule(presets.ammonia())
    m.enter_displacement()
    m.lock(False)
    reference = m.positions.copy()
    h = 1
    assert m.analysis().description_group == 'C3v'
    n = m.positions[0]
    m.move_atom(h, m.atoms[h].position + 0.1 * pg.unit(m.atoms[h].position - n))
    assert m.analysis().description_group == 'Cs'          # stretch one N-H
    m.move_atom(2, m.atoms[2].position + [0.05, 0.07, -0.02])
    assert m.analysis().description_group == 'C1'
    assert m.add_atom(Atom('H')) is None and len(m.atoms) == 4
    m.leave_displacement()
    assert np.allclose(m.positions, reference)


def test_scan_files_in_the_common_group():
    m = molecule(presets.water(), lock=True)
    m.enter_displacement()
    k, h = orbit_of(m, 'H')
    in_plane = [label for label in ('B1', 'B2')
                if (lambda b: np.abs(b).max() > 0)(m._orbit_basis(k, label))]
    # the antisymmetric in-plane stretch keeps only the molecular plane
    m.set_irrep(k, 'B2')
    m.move_atom(h, m.atoms[h].position + [0.0, 0.1, 0.1])
    group, labels, reference, d = m.scan_files()
    assert in_plane and group == m.analysis().description_group
    assert labels[0] in ('O', 'H') and sorted(labels) == ['H', 'H', 'O']
    if group == 'Cs':       # standard Cs plane: xy, so the molecule has z = 0
        assert np.allclose(reference[:, 2], 0) and np.allclose(d[:, 2], 0)
    # the reference geometry plus the displacement is the displaced geometry
    assert np.allclose(np.sort(np.linalg.norm(reference + d - (reference + d).mean(0), axis=1)),
                       np.sort(np.linalg.norm(m.positions - m.positions.mean(0), axis=1)))


def test_undo_across_displacement_mode():
    m = molecule(presets.water(), lock=True)
    start = m.positions.copy()
    m.enter_displacement()
    m.move_atom(1, m.atoms[1].position + [0.0, 0.0, 0.1])
    moved = m.positions.copy()
    m.leave_displacement()
    m.undo()
    assert m.displacing and np.allclose(m.positions, moved)
    m.undo()        # moves push no undo step themselves (the canvas does, per drag)
    assert not m.displacing and np.allclose(m.positions, start)
    m.redo()
    assert m.displacing
    m.set_atoms(presets.methane())          # a new molecule ends displacement mode
    assert not m.displacing


# ------------------------------------------------------------ group moves
def distances(x):
    return np.linalg.norm(x[:, None] - x[None], axis=2)


def test_group_move_is_rigid_in_free_mode():
    m = molecule(presets.ethane())
    chosen = [0, 2, 3, 4]                     # one CH3 group
    before = distances(m.positions[chosen])
    m.move_grabbed(m.grab(chosen), [0.3, -0.2, 0.5])
    assert np.allclose(distances(m.positions[chosen]), before)
    assert np.allclose(m.positions[1], presets.ethane()[1].position)   # the rest stays


def test_group_move_locked_moves_each_orbit_once():
    m = molecule(presets.ch3d(), lock=True)
    c = next(i for i, a in enumerate(m.atoms) if a.label == 'C')
    d = next(i for i, a in enumerate(m.atoms) if a.label == 'H(2)')
    before = np.linalg.norm(m.atoms[c].position - m.atoms[d].position)
    new = m.move_grabbed(m.grab([c, d]), [0.0, 0.0, 0.25])     # along the C3 axis
    assert len(m.atoms) == 5
    assert np.isclose(np.linalg.norm(m.atoms[new[0]].position - m.atoms[new[1]].position), before)
    assert m.analysis().description_group == 'C3v'


def test_centre_snaps_within_a_sphere():
    """Paul (2026-12-21): setting an atom to the centre was almost impossible."""
    m = molecule([])
    m.choose_group('Td')
    m.add_atom(Atom('C', None, [0.2, 0.15, -0.25]))          # 0.36 Å from the centre
    assert len(m.atoms) == 1 and np.allclose(m.atoms[0].position, 0)
    assert np.allclose(m.snap_to_element([0.25, -0.2, 0.1]), 0)
    m = molecule([])
    m.choose_group('C3v')                                     # no fixed point: the axis
    m.add_atom(Atom('N', None, [0.2, -0.1, 0.3]))
    assert len(m.atoms) == 1 and np.allclose(m.atoms[0].position, [0, 0, 0.3])


def test_images_closer_than_half_an_angstrom_merge():
    """Paul (2026-12-22): no clusters of images around an axis.  0.2 Å off the
    C3 axis the images are 0.2·√3 = 0.35 Å apart: the atom snaps onto the axis."""
    m = molecule([])
    m.choose_group('C3v')
    m.add_atom(Atom('H', None, [0.2, 0.0, 1.0]))
    assert len(m.atoms) == 1 and np.allclose(m.atoms[0].position, [0, 0, 1.0])
    # 0.4 Å off the axis at 90°: the σv at 60° and 120° are 0.2 Å away (images
    # 0.4 Å); onto the nearer one, then the other's image is 0.6 Å away: 3 atoms
    m.add_atom(Atom('H', None, [0.0, 0.4, 2.0]))
    assert len(m.atoms) == 4
    assert np.linalg.norm(m.atoms[1].position[:2]) == pytest.approx(0.4 * np.cos(np.pi / 6))


def test_free_mode_merges_close_atoms():
    """Paul (2026-12-22): merging atoms in free mode was too hard."""
    m = molecule(presets.water())
    n = len(m.atoms)
    assert m.add_atom(Atom('H', None, m.atoms[1].position + [0.3, 0, 0])) == 1   # merged
    assert len(m.atoms) == n
    m.add_atom(Atom('H', None, [0.0, 0.0, 3.0]))                                # far: new
    assert len(m.atoms) == n + 1
    m.atoms[3].position = m.atoms[2].position + [0.2, 0.1, 0]                   # dragged
    assert m.merge_moved([3]) == [2] and len(m.atoms) == n
    m.undo()
    assert len(m.atoms) == n + 1


def test_locked_mode_merges_a_new_orbit_onto_an_existing_one():
    m = molecule(presets.ammonia(), lock=True)
    h = m.atoms[2].position
    assert m.add_atom(Atom('H', None, h + [0.1, 0.1, 0.1])) is not None
    assert len(m.atoms) == 4
