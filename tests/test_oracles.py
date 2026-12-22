"""Checks against independent sources (working rules: independent oracles).

- PySCF's symmetry detection for the electronic group, and for the description
  group with every isotope replaced by an element of its own (PySCF ignores masses).
- origami's standard orientation (D66): its generators, transcribed from
  ``origami/lib/src/symmetry/point_groups.cc`` (``known_generators``).
- Export round trips: the exported unique atoms, expanded again, must reproduce
  the original molecule (labelled distances).
"""
from math import cos, pi, sin, sqrt

import numpy as np
import pytest

from ocellus import pointgroups as pg
from ocellus import presets
from ocellus.analysis import analyze
from ocellus.elements import Atom
from ocellus.io import read_qray, write_qray
from ocellus.molecule import Molecule

PHI = (1 + sqrt(5)) / 2


# ------------------------------------------------------------- test molecules
def ring(element, n, radius, z=0.0, phase=0.0):
    return [Atom(element, None, [radius * cos(2 * pi * k / n + phase),
                                 radius * sin(2 * pi * k / n + phase), z]) for k in range(n)]


def atoms(*rows):
    return [Atom(e, None, p) for e, p in rows]


def h8_cube():
    return [Atom('H', None, [x, y, z]) for x in (-0.7, 0.7) for y in (-0.7, 0.7)
            for z in (-0.7, 0.7)]


def b12_icosahedron():
    corners = []
    for a in (-1, 1):
        for b in (-PHI, PHI):
            corners += [(0, a, b), (a, b, 0), (b, 0, a)]
    return [Atom('B', None, 0.9 * np.array(c)) for c in corners]


def ethylene():
    return atoms(('C', [0, 0, 0.667]), ('C', [0, 0, -0.667]), ('H', [0, 0.923, 1.237]),
                 ('H', [0, -0.923, 1.237]), ('H', [0, 0.923, -1.237]), ('H', [0, -0.923, -1.237]))


def allene():
    return atoms(('C', [0, 0, 0]), ('C', [0, 0, 1.31]), ('C', [0, 0, -1.31]),
                 ('H', [0.93, 0, 1.87]), ('H', [-0.93, 0, 1.87]),
                 ('H', [0, 0.93, -1.87]), ('H', [0, -0.93, -1.87]))


def cyclopropane():
    return ring('C', 3, 0.87) + ring('H', 3, 1.47, 0.9) + ring('H', 3, 1.47, -0.9)


def hydrogen_peroxide():
    return atoms(('O', [0.73, 0, 0]), ('O', [-0.73, 0, 0]),
                 ('H', [0.9, 0.95, 0.1]), ('H', [-0.9, -0.95, 0.1]))


def chfclbr():
    return atoms(('C', [0, 0, 0]), ('H', [0.63, 0.63, 0.63]), ('F', [-0.8, -0.8, 0.8]),
                 ('Cl', [-1.0, 1.0, -1.0]), ('Br', [1.1, -1.1, -1.1]))


def trans_diazene():
    return atoms(('N', [0.62, 0, 0]), ('N', [-0.62, 0, 0]),
                 ('H', [1.0, 0.95, 0]), ('H', [-1.0, -0.95, 0]))


def s8_crown():
    return ring('S', 4, 1.7, 0.5) + ring('S', 4, 1.7, -0.5, pi / 4)


def ferrocene_staggered():
    return ([Atom('Fe')] + ring('C', 5, 1.2, 1.66) + ring('H', 5, 2.28, 1.66)
            + ring('C', 5, 1.2, -1.66, pi / 5) + ring('H', 5, 2.28, -1.66, pi / 5))


def relabelled(molecule, index, isotope=None, ghost=False):
    molecule[index].isotope, molecule[index].ghost = isotope, ghost
    return molecule


MOLECULES = {
    'water': presets.water, 'ammonia': presets.ammonia, 'methane': presets.methane,
    'ethane': presets.ethane, 'benzene': presets.benzene, 'SF6': presets.sf6,
    'CO2': presets.co2, 'H8 cube': h8_cube, 'B12': b12_icosahedron,
    'ethylene': ethylene, 'allene': allene, 'cyclopropane': cyclopropane,
    'H2O2': hydrogen_peroxide, 'CHFClBr': chfclbr, 'diazene': trans_diazene,
    'S8': s8_crown, 'ferrocene': ferrocene_staggered,
}
LABELLED = {   # presets.ch3d is Td only to 4e-5 Å, so CH3D comes from exact methane
    'CH3D': lambda: relabelled(presets.methane(), 1, isotope=2),
    'HDO': lambda: relabelled(presets.water(), 1, isotope=2),
    'CH2D2': lambda: relabelled(relabelled(presets.methane(), 1, 2), 2, 2),
    'C6H5D': lambda: relabelled(presets.benzene(), 1, isotope=2),
    'CH4 with a ghost H': lambda: relabelled(presets.methane(), 1, ghost=True),
    'H8 with H(3)': lambda: relabelled(h8_cube(), 0, isotope=3),
}


def in_random_frame(molecule, seed=3):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return [a.moved_to(q @ a.position + [1.3, -0.4, 2.2]) for a in molecule]


def analysed(molecule):
    m = Molecule()
    m.set_atoms(molecule)
    return m


# ---------------------------------------------------------------------- PySCF
PYSCF_NAMES = {'Dooh': 'D∞h', 'Coov': 'C∞v'}


def pyscf_group(molecule, distinguish_isotopes):
    """PySCF's full point group.  Isotopes become an unused element of their own."""
    gto = pytest.importorskip('pyscf.gto')
    stand_ins = iter(['He', 'Ne', 'Ar', 'Kr'])
    substitute = {}
    lines = []
    for a in molecule:
        element = a.element
        if distinguish_isotopes and a.isotope:
            element = substitute.setdefault(a.label, next(stand_ins))
        if a.ghost:
            element = 'ghost-' + element
        x, y, z = a.position
        lines.append(f'{element} {x:.10f} {y:.10f} {z:.10f}')
    mol = gto.M(atom='; '.join(lines), basis='sto-3g', symmetry=True, spin=None, verbose=0)
    return PYSCF_NAMES.get(mol.topgroup, mol.topgroup)


@pytest.mark.parametrize('name', MOLECULES)
def test_electronic_group_matches_pyscf(name):
    molecule = in_random_frame(MOLECULES[name]())
    assert analysed(molecule).analysis().electronic_group == pyscf_group(molecule, False)


@pytest.mark.parametrize('name', LABELLED)
def test_description_group_matches_pyscf(name):
    molecule = in_random_frame(LABELLED[name]())
    result = analysed(molecule).analysis()
    assert result.electronic_group == pyscf_group(molecule, False)
    assert result.highest_description_group == pyscf_group(molecule, True)


# --------------------------------------------------------------------- origami
def origami_generators(name):
    """Transcription of origami's known_generators (point_groups.cc, D66)."""
    ez, ex, ey = (0, 0, 1), (1, 0, 0), (0, 1, 0)
    inversion, sigma_h, sigma_xz = -np.eye(3), pg.reflection(ez), pg.reflection(ey)
    c2x, c3_111 = pg.rotation(ex, pi), pg.rotation((1, 1, 1), 2 * pi / 3)
    c5 = pg.rotation((0, 1, PHI), 2 * pi / 5)

    def rz(n):
        return pg.rotation(ez, 2 * pi / n)
    fixed = {'C1': [], 'Cs': [sigma_h], 'Ci': [inversion], 'T': [pg.rotation(ez, pi), c3_111],
             'Td': [c3_111, sigma_h @ rz(4)], 'Th': [pg.rotation(ez, pi), c3_111, inversion],
             'O': [rz(4), c3_111], 'Oh': [rz(4), c3_111, inversion],
             'I': [c5, c3_111], 'Ih': [c5, c3_111, inversion]}
    if name in fixed:
        return fixed[name]
    family, n, suffix = name[0], int(name[1:].rstrip('vhd')), name.lstrip('CDS0123456789')
    if family == 'C':
        return [rz(n)] + {'': [], 'v': [sigma_xz], 'h': [sigma_h]}[suffix]
    if family == 'D':
        return {'': [rz(n), c2x], 'h': [rz(n), c2x, sigma_h],
                'd': [sigma_h @ pg.rotation(ez, pi / n), c2x]}[suffix]
    return [sigma_h @ rz(n)]                       # S2n


@pytest.mark.parametrize('name', pg.group_names())
def test_standard_frame_matches_origami(name):
    ours = pg.standard_operations(name)
    theirs = pg.close_group(origami_generators(name), tol=1e-6)
    assert len(ours) == len(theirs)
    assert all(pg.index_of(theirs, g, 1e-6) >= 0 for g in ours)


# ----------------------------------------------------------------- round trips
def fingerprint(molecule):
    """Independent of rotation and order: sorted labelled distances."""
    out = sorted((a.label, 0.0) for a in molecule)
    for i, a in enumerate(molecule):
        for b in molecule[i + 1:]:
            pair = tuple(sorted((a.label, b.label)))
            out.append((pair, round(float(np.linalg.norm(a.position - b.position)), 5)))
    return sorted(out, key=str)


@pytest.mark.parametrize('name', list(MOLECULES) + list(LABELLED))
def test_export_reproduces_the_molecule(name):
    original = {**MOLECULES, **LABELLED}[name]()
    group, block = analysed(in_random_frame(original)).unique_atom_block()
    geo = read_qray(write_qray(group, block, digits=10))
    again = Molecule()
    again.set_atoms(geo.atoms, locked_group=geo.group)
    assert fingerprint(again.atoms) == fingerprint(original)


# ------------------------------------------------- detection by construction
def molecule_in(group, n_unique, rng):
    """Random unique atoms in general positions, expanded by the group's operations,
    then rotated: the images are at least 0.9 Å apart."""
    ops = pg.standard_operations(group)
    size = (n_unique * len(ops) * 9.0) ** (1 / 3)
    out = np.zeros((0, 3))
    labels = []
    while len(labels) < n_unique * len(ops):
        images = ops @ rng.uniform(-size / 2, size / 2, 3)
        everything = np.vstack([out, images])
        apart = np.linalg.norm(everything[:, None] - images, axis=2)
        if (apart < 0.9).sum() > len(images):       # more than each with itself
            continue
        out = everything
        labels += [('C', 'H', 'N')[len(labels) // len(ops) % 3]] * len(ops)
    turn = pg.rotation(rng.normal(size=3), 1.1)
    return [Atom(e, None, turn @ x) for e, x in zip(labels, out)]


@pytest.mark.parametrize('group', pg.group_names())
def test_detects_the_group_a_molecule_was_built_in(group):
    rng = np.random.default_rng(5)
    built = molecule_in(group, 6 if len(pg.standard_operations(group)) < 40 else 3, rng)
    for noise in (0.0, 0.005):
        noisy = [a.moved_to(a.position + rng.normal(0, noise, 3)) for a in built]
        assert analyze(noisy, 0.1).description_group == group


def test_the_tolerance_is_the_miss_of_the_best_exact_operation():
    """Water with one O-H bond stretched: a search over 3 million C2 axes gives a
    smallest worst miss of 0.054 Å at 1.05 Å and 0.141 Å at 1.2 Å."""
    for length, group in ((1.05, 'C2v'), (1.2, 'Cs')):
        water = presets.water()
        o, h = water[0].position, water[2].position
        water[2].position = o + length * pg.unit(h - o)
        assert analyze(water, 0.1).description_group == group
