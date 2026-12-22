"""The Qray format and xyz files."""
import numpy as np
import pytest

from ocellus import presets
from ocellus.elements import Atom, format_label, parse_label
from ocellus.io import InputError, read_qray, read_xyz, write_qray, write_xyz, write_zmatrix
from ocellus.molecule import Molecule


@pytest.mark.parametrize('text,expected', [
    ('C', ('C', None, False)),
    ('cl', ('Cl', None, False)),
    ('H(2)', ('H', 2, False)),
    ('D', ('H', 2, False)),
    ('T', ('H', 3, False)),
    ('H*', ('H', None, True)),
    ('O(18)', ('O', 18, False)),
])
def test_labels(text, expected):
    assert parse_label(text) == expected


@pytest.mark.parametrize('text', ['C1', 'H12', 'Xx', 'D(2)', 'H(2)*', 'H**', ''])
def test_bad_labels(text):
    with pytest.raises(ValueError):
        parse_label(text)


def test_label_round_trip():
    for text in ('C', 'H(2)', 'H*', 'O(18)'):
        assert format_label(*parse_label(text)) == text


WATER_FORMS = [
    'geometry {\n  group C2v\n  O 0 0 0\n  H 0 0.757 0.587\n}\n',
    'geometry ( group C2v, O 0 0 0, H 0 0.757 0.587 )',
    'GEOMETRY {group c2v, O 0 0 0\n\n  ,, H 0 0.757 0.587  # comment, with a comma\n}',
    '# water\nmethod scf\ngeometry\n{\n  Group C2V\n  O 0 0 0\n  H 0 0.757 0.587\n}\nbasis cc-pvdz',
]


@pytest.mark.parametrize('text', WATER_FORMS)
def test_bracket_forms(text):
    geo = read_qray(text)
    assert geo.group == 'C2v'
    assert [a.label for a in geo.atoms] == ['O', 'H']
    assert np.allclose(geo.atoms[1].position, [0, 0.757, 0.587])


def assert_error(text, line, *words):
    with pytest.raises(InputError) as info:
        read_qray(text)
    assert info.value.line == line
    for w in words:
        assert w in str(info.value), str(info.value)


def test_errors_point_to_the_line():
    assert_error('geometry {\n  group C2v\n  O 0 0 0\n  Hx 0 0.757 0.587\n}', 4, 'Hx')
    assert_error('geometry {\n  gruop C2v\n  O 0 0 0\n}', 2, "did you mean 'group'")
    assert_error('geometry {\n  group C2q\n  O 0 0 0\n}', 2, 'C2q')
    assert_error('geometry {\n  group C2v\n  O 0 0 0\n', 1, 'not closed')
    assert_error('geometry {\n  group C2v\n  O 0 0 0\nend\n}', 4, "'end'")
    assert_error('geometry {\n  group C2v\n}', 1, 'no atoms')


def test_near_miss_names_atom_operation_and_distance():
    # H 0.01 Å off the σ(yz) plane of C2v: its two images are 0.02 Å apart
    assert_error('geometry {\n  group C2v\n  O 0 0 0\n  H 0.01 0.757 0.587\n}', 4,
                 'H:', 'σ ⊥ x', '0.020 Å')
    # two unique atoms whose images coincide
    assert_error('geometry {\n  group C2v\n  H 0 0.757 0.587\n  H 0 -0.75 0.587\n}', 3,
                 'line 4', '0.007 Å')


def test_coinciding_images_merge_onto_the_element():
    geo = read_qray('geometry {\n  group C3v\n  C 0.0004 0 0\n}')
    m = Molecule()
    m.set_atoms(geo.atoms, locked_group=geo.group)
    assert len(m.atoms) == 1 and np.allclose(m.atoms[0].position, 0)


def test_write_read_round_trip():
    asym = [('C', [0, 0, 0]), ('H(2)', [0, 0, 1.09]), ('H*', [1.0277, 0, -0.3633])]
    text = write_qray('C3v', asym, title='CH2D ghost', electronic_group='C3v')
    assert text.startswith('# CH2D ghost\ngeometry {\n') and text.endswith('}\n')
    assert 'end' not in text
    geo = read_qray(text)
    assert geo.group == 'C3v' and geo.electronic_group == 'C3v'
    assert [a.label for a in geo.atoms] == ['C', 'H(2)', 'H*']


def test_file_import(tmp_path):
    (tmp_path / 'w.xyz').write_text('3\n\nO 0 0 0\nH 0 0.757 0.587\nD 0 -0.757 0.587\n')
    geo = read_qray('geometry { file w.xyz }', base_dir=tmp_path)
    assert geo.group is None and len(geo.atoms) == 3 and geo.atoms[2].isotope == 2
    with pytest.raises(InputError, match='leave out group'):
        read_qray('geometry { group C2v, file w.xyz }', base_dir=tmp_path)


def test_xyz_carries_full_labels():
    atoms = [Atom('O'), Atom('H', 2, [0, 0.757, 0.587]),
             Atom('H', None, [0, -0.757, 0.587], ghost=True)]
    text = write_xyz(atoms, 'HDO with a ghost')
    assert text.splitlines()[3].split()[0] == 'H(2)'
    assert text.splitlines()[4].split()[0] == 'H*'
    back = read_xyz(text)
    assert [a.label for a in back] == ['O', 'H(2)', 'H*']


def test_xyz_errors():
    with pytest.raises(InputError, match='line 1'):
        read_xyz('three\n\nH 0 0 0\n')
    with pytest.raises(InputError, match='line 4'):
        read_xyz('2\n\nH 0 0 0\nH 0 0\n')


def test_xyz_with_blank_lines():
    text = "\n3\n\nO 0 0 0\n\nH 0 0.76 0.59\nH 0 -0.76 0.59\n\n\n"
    atoms = read_xyz(text)
    assert [a.label for a in atoms] == ['O', 'H', 'H']
    assert atoms[2].position[1] == -0.76


def test_xyz_without_comment_line():
    atoms = read_xyz("2\nH 0 0 0\nH 0 0 0.74\n")
    assert [a.label for a in atoms] == ['H', 'H']


@pytest.mark.parametrize('symbol,z,row,column', [
    ('Cs', 55, 6, 1), ('La', 57, 6, 3), ('Lu', 71, 6, 3), ('Hf', 72, 6, 4), ('Pt', 78, 6, 10),
    ('Au', 79, 6, 11), ('Hg', 80, 6, 12), ('Pb', 82, 6, 14), ('Rn', 86, 6, 18),
    ('Ra', 88, 7, 2), ('U', 92, 7, 3), ('Cm', 96, 7, 3)])
def test_heavy_elements(symbol, z, row, column):
    """Z, row and column from the
    periodic table; f block in group 3."""
    from ocellus.elements import SYMBOLS, parse_label, period_and_group
    assert SYMBOLS.index(symbol) + 1 == z
    assert period_and_group(symbol) == (row, column)
    assert parse_label(f'{symbol}*') == (symbol, None, True)


def test_xyz_rejects_impossible_numbers():
    for bad in ('nan', 'inf'):
        with pytest.raises(InputError, match='line 4'):
            read_xyz(f'2\n\nH 0 0 0\nH 0 0 {bad}\n')
    with pytest.raises(InputError, match='line 1'):
        read_xyz('-1\n\nH 0 0 0\nH 0 0 0.74\n')


# ------------------------------------------------------------------ Z-matrix
LINEAR = [Atom(e, None, [0, 0, z]) for e, z in
          (('H', -1.66), ('C', -0.60), ('C', 0.60), ('H', 1.66), ('F', 4.0))]
CHIRAL = [Atom(e, None, x) for e, x in (
    ('C', [0, 0, 0]), ('H', [0.63, 0.63, 0.63]), ('F', [-0.79, -0.79, 0.79]),
    ('Cl', [-1.02, 1.02, -1.02]), ('Br', [1.12, -1.12, -1.12]))]


@pytest.mark.parametrize('atoms', [f() for f in presets.PRESETS.values()] + [LINEAR, CHIRAL])
def test_pyscf_rebuilds_the_molecule_from_its_z_matrix(atoms):
    """Same distances, and the same handedness (signed volumes of four atoms)."""
    gto = pytest.importorskip('pyscf.gto')
    m = Molecule()
    m.set_atoms(atoms)
    built = gto.mole.from_zmatrix(write_zmatrix(m.atoms, m.bonds()))
    built = [(e, x) for e, x in built if not e.upper().startswith(('X', 'GHOST'))]
    assert [e for e, _ in built] == [a.element for a in atoms]
    x, y = m.positions, np.array([p for _, p in built])
    assert np.allclose(np.linalg.norm(x[:, None] - x, axis=2),
                       np.linalg.norm(y[:, None] - y, axis=2), atol=1e-4)
    for k in range(len(x) - 3):
        volumes = [np.linalg.det(p[k + 1:k + 4] - p[k]) for p in (x, y)]
        assert volumes[0] == pytest.approx(volumes[1], abs=1e-3)


def test_z_matrix_has_no_straight_angles_and_no_ghosts():
    for line in write_zmatrix(LINEAR).splitlines():
        assert len(line.split()) < 5 or 0 < float(line.split()[4]) < 179
    with pytest.raises(ValueError, match='ghost'):
        write_zmatrix([Atom('H', ghost=True)])
