"""Character tables against textbook values (F. A. Cotton, Chemical Applications
of Group Theory, appendix) in origami's standard orientation (σv = xz, C2' = x),
and the orthogonality relations for every group."""
import numpy as np
import pytest

from ocellus import pointgroups as pg

TEXTBOOK = {
    'C3v': (['E', '2C3', '3σv'],
            {'A1': [1, 1, 1], 'A2': [1, 1, -1], 'E': [2, -1, 0]}),
    'C4v': (['E', '2C4', 'C2', '2σv', '2σd'],
            {'A1': [1, 1, 1, 1, 1], 'A2': [1, 1, 1, -1, -1], 'B1': [1, -1, 1, 1, -1],
             'B2': [1, -1, 1, -1, 1], 'E': [2, 0, -2, 0, 0]}),
    'D2h': (['E', 'C2(z)', 'C2(y)', 'C2(x)', 'i', 'σ(xy)', 'σ(xz)', 'σ(yz)'],
            {'Ag': [1] * 8, 'B1g': [1, 1, -1, -1, 1, 1, -1, -1],
             'B2g': [1, -1, 1, -1, 1, -1, 1, -1], 'B3g': [1, -1, -1, 1, 1, -1, -1, 1],
             'Au': [1, 1, 1, 1, -1, -1, -1, -1], 'B1u': [1, 1, -1, -1, -1, -1, 1, 1],
             'B2u': [1, -1, 1, -1, -1, 1, -1, 1], 'B3u': [1, -1, -1, 1, -1, 1, 1, -1]}),
    'Td': (['E', '8C3', '3C2', '6S4', '6σd'],
           {'A1': [1, 1, 1, 1, 1], 'A2': [1, 1, 1, -1, -1], 'E': [2, -1, 2, 0, 0],
            'T1': [3, 0, -1, 1, -1], 'T2': [3, 0, -1, -1, 1]}),
}
FUNCTIONS = {   # Cotton's linear functions and rotations
    'C3v': {'A1': 'z', 'A2': 'Rz', 'E': '(x, y), (Rx, Ry)'},
    'D2h': {'B1g': 'Rz', 'B2g': 'Ry', 'B3g': 'Rx', 'B1u': 'z', 'B2u': 'y', 'B3u': 'x'},
    'Td': {'T1': '(Rx, Ry, Rz)', 'T2': '(x, y, z)'},
}


@pytest.mark.parametrize('name', TEXTBOOK)
def test_textbook_tables(name):
    headers, rows = pg.character_table_rows(name)
    expected_headers, expected_rows = TEXTBOOK[name]
    assert headers == expected_headers
    assert {label for label, _, _ in rows} == set(expected_rows)
    for label, chars, _ in rows:
        assert np.allclose(chars, expected_rows[label], atol=1e-9), label
    for label, _, functions in rows:
        assert functions == FUNCTIONS.get(name, {}).get(label, functions)


@pytest.mark.parametrize('name', pg.group_names())
def test_orthogonality(name):
    """<χi, χj> = δij |G| (twice that for a merged complex pair), and the
    dimensions add up: Σ d² = |G| over the complex irreps."""
    irreps = pg.character_table(name)
    chars = np.array([ir.characters for ir in irreps])
    order = chars.shape[1]
    gram = chars @ chars.T / order
    norms = np.diag(gram)
    assert np.allclose(gram - np.diag(norms), 0, atol=1e-8)
    assert set(np.round(norms, 8)) <= {1.0, 2.0}
    assert sum(ir.dimension ** 2 if n < 1.5 else 2 * (ir.dimension // 2) ** 2
               for ir, n in zip(irreps, norms)) == order


@pytest.mark.parametrize('name', pg.group_names())
def test_every_class_has_a_distinct_header(name):
    headers, _ = pg.character_table_rows(name)
    assert len(headers) == len(set(headers)) == len(pg.conjugacy_classes(name))
