"""File formats: xyz, Qray's ``geometry`` block and Z-matrices (export only).

The Qray format:
- atom labels: ``C``, isotopes ``H(2)`` (also ``D``, ``T``), ghost atoms ``H*``
- blocks: ``geometry { ... }`` or ``geometry ( ... )``;
  a newline counts as a comma, empty items mean nothing, ``#`` starts a comment, no ``end``
- keywords are case-insensitive;
  errors point to the line
- coordinates in Å
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import pointgroups as pg
from . import symmetry as sym
from .elements import Atom
from .internals import Internal

BRACKETS = {'{': '}', '(': ')'}
GEOMETRY_KEYS = ('group', 'electronic_group', 'file')


class InputError(ValueError):
    """An error in an input file, with the line it refers to (1-based)."""

    def __init__(self, message, line=None):
        super().__init__(f'line {line}: {message}' if line else message)
        self.line = line


def format_number(x, digits=6):
    """Returns the shortest decimal form with at most ``digits`` decimals ('0' for ±0)."""
    s = f'{x:.{digits}f}'.rstrip('0').rstrip('.')
    return '0' if s in ('-0', '') else s


def read_file(path):
    """Returns the text of a file:
    UTF-8, with or without a byte order mark;
    bytes of older encodings (in comments) are replaced."""
    return Path(path).read_text(encoding='utf-8-sig', errors='replace')


# ----------------------------------------------------------------------- xyz
def write_xyz(atoms, comment=''):
    """Returns the xyz text of ``atoms`` (a list of Atom).
    The element column carries the full label."""
    lines = [str(len(atoms)), comment]
    for a in atoms:
        x, y, z = a.position
        lines.append(f'{a.label:<6s} {x:14.8f} {y:14.8f} {z:14.8f}')
    return '\n'.join(lines) + '\n'


def read_xyz(text):
    """Returns a list of Atom.
    Blank lines before the count and between the atoms are skipped;
    the line after the count is the comment (it may be empty,
    or missing if the atoms start at once);
    anything after the announced atoms (more frames) is ignored."""
    lines = text.splitlines()
    first = next((k for k, line in enumerate(lines) if line.strip()), 0)
    try:
        n = int(lines[first].split()[0])
    except (IndexError, ValueError):
        raise InputError('the first line of an xyz file is the atom count', first + 1) from None
    if n < 0:
        raise InputError('the atom count is negative', first + 1)
    atom_lines = [k for k in range(first + 2, len(lines)) if lines[k].strip()][:n]
    if len(atom_lines) < n and first + 1 < len(lines) and _looks_like_atom(lines[first + 1]):
        atom_lines = [first + 1] + atom_lines       # no comment line: the atoms start at once
    if len(atom_lines) < n:
        raise InputError(f'{n} atoms announced, but the file has {len(atom_lines)} atom lines')
    return [_atom(lines[k].split(), k + 1) for k in atom_lines]


def _looks_like_atom(line):
    try:
        _atom(line.split(), 0)
        return True
    except InputError:
        return False


def _atom(words, line):
    """Parses one atom line: label x y z."""
    if len(words) < 4:
        raise InputError(f'expected an atom line "label x y z", got {" ".join(words)!r}', line)
    try:
        position = [float(w) for w in words[1:4]]
        if not np.isfinite(position).all():
            raise ValueError(f'coordinates must be finite, got {" ".join(words[1:4])!r}')
        return Atom.from_label(words[0], position)
    except ValueError as error:
        raise InputError(str(error), line) from None


# ------------------------------------------------------------------ Z-matrix
MIN_ANGLE, MAX_ANGLE = 5.0, 175.0       # degrees: a direction defined by two others


def write_zmatrix(atoms, bonds=()):
    """Returns the atoms, in their order, as the lines of a Gaussian Z-matrix:
    element, then bond, angle and dihedral partner with their values (Å, degrees).

    ORCA reads the file with ``* gzmtfile 0 1 name.gzmt``;
    for Gaussian the lines go below the charge and multiplicity.
    Where atoms are in line a dummy atom X goes before them,
    as Gaussian allows no angle of 180°.
    Isotopes are left out."""
    if any(a.ghost for a in atoms):
        raise ValueError('Gaussian and ORCA write ghost atoms differently; delete them first')
    neighbours = [set() for _ in atoms]
    for i, j in bonds:
        neighbours[i].add(j)
        neighbours[j].add(i)
    placed, source, lines = [], [], []      # positions; atom index or None for X

    def place(name, position, index=None):
        partners = _zmatrix_partners(position, placed, [
            k for k, i in enumerate(source) if index is not None and i in neighbours[index]])
        if partners is None:
            nearest = min(placed, key=lambda p: np.linalg.norm(p - position))
            place('X', nearest + pg.perpendicular(position - nearest))
            place(name, position, index)
            return
        fields = [name]
        points = [position, *(placed[k] for k in partners)]
        for n, k in enumerate(partners, 2):
            q = Internal(tuple(range(n)))
            fields.append(f'{k + 1:d} {q.to_display(q.value(np.array(points))):.6f}')
        lines.append(' '.join(fields))
        placed.append(np.asarray(position, float))
        source.append(index)

    for i, atom in enumerate(atoms):
        place(atom.element, atom.position, i)
    return '\n'.join(lines) + '\n'


def _zmatrix_partners(position, placed, bonded):
    """Returns up to three placed points that fix ``position`` by a distance, an angle and a
    dihedral, bonded and near ones first;
    or None if all are in line with it."""
    def by_distance(points, centre):
        return sorted(points, key=lambda k: np.linalg.norm(placed[k] - centre))

    def bent(a, b, c):
        cosine = pg.unit(a - b) @ pg.unit(c - b)
        return MIN_ANGLE < np.degrees(np.arccos(np.clip(cosine, -1, 1))) < MAX_ANGLE

    every = range(len(placed))
    first = by_distance(bonded, position)
    first += [k for k in by_distance(every, position) if k not in first]
    if len(placed) < 2:
        return first
    for b in first:
        for a in by_distance(every, placed[b]):
            if a == b or not bent(position, placed[b], placed[a]):
                continue
            if len(placed) == 2:
                return [b, a]
            for d in by_distance(every, placed[a]):
                if d not in (a, b) and bent(placed[b], placed[a], placed[d]):
                    return [b, a, d]
    return None


# ---------------------------------------------------------------------- Qray
@dataclass
class QrayGeometry:
    group: str | None = None               # given group (the description group)
    electronic_group: str | None = None    # forced lower electronic group
    atoms: list = field(default_factory=list)   # Atom; the unique ones if group is given


def write_qray(group, asym, digits=6, title=None, electronic_group=None):
    """Returns the Qray geometry block;
    asym: [(label, position)] of the unique atoms in the group's standard frame."""
    rows = [(lab, [format_number(c, digits) for c in p]) for lab, p in asym]
    w_label = max([len(r[0]) for r in rows] + [2]) + 1
    w_coord = [max([len(r[1][k]) for r in rows] + [1]) for k in range(3)]
    out = [f'# {title}'] if title else []
    out += ['geometry {', f'  group {group}']
    if electronic_group:
        out.append(f'  electronic_group {electronic_group}')
    for lab, c in rows:
        coords = '  '.join(c[k].rjust(w_coord[k]) for k in range(3))
        out.append(f'  {lab.ljust(w_label)}  {coords}'.rstrip())
    out.append('}')
    return '\n'.join(out) + '\n'


def read_qray(text, base_dir=None):
    """Reads the first ``geometry`` block.

    With ``group`` the atom lines are the unique atoms and are checked for near misses;
    without it they are all atoms (inline or from ``file``).
    """
    items, open_line = _geometry_items(text)
    geo = QrayGeometry()
    atom_lines = []
    for words, line in items:
        key = words[0].lower()
        if key in ('group', 'electronic_group'):
            if len(words) != 2:
                raise InputError(f'{key} takes one point-group name', line)
            setattr(geo, key, _group_name(words[1], line))
        elif key == 'file':
            if len(words) != 2:
                raise InputError('file takes one path', line)
            path = Path(base_dir or '.') / words[1]
            try:
                geo.atoms += read_xyz(read_file(path))
            except OSError as ex:
                raise InputError(f'cannot read {path}: {ex.strerror}', line) from None
            atom_lines += [line] * (len(geo.atoms) - len(atom_lines))
        elif len(words) == 4:
            geo.atoms.append(_atom(words, line))
            atom_lines.append(line)
        else:
            hint = difflib.get_close_matches(key, GEOMETRY_KEYS, n=1)
            raise InputError(f'unknown keyword {words[0]!r}'
                             + (f', did you mean {hint[0]!r}?' if hint else
                                ' (keywords: ' + ', '.join(GEOMETRY_KEYS) + ')'), line)
    if not geo.atoms:
        raise InputError('the geometry block has no atoms', open_line)
    if geo.group and 'file' in [w[0].lower() for w, _ in items]:
        raise InputError('a file holds all atoms: leave out group (ocellus detects it)', open_line)
    if geo.group:
        _check_near_misses(geo, atom_lines)
    return geo


def _group_name(word, line):
    name = word[0].upper() + word[1:].lower()
    if name not in pg.group_names():
        hint = difflib.get_close_matches(name, pg.group_names(), n=1)
        raise InputError(f'unknown point group {word!r}'
                         + (f', did you mean {hint[0]}?' if hint else ''), line)
    return name


def _geometry_items(text):
    """Returns the items of the first geometry block: [(words, line)], and the block's line."""
    lines = [raw.split('#')[0] for raw in text.splitlines()]
    flat = '\n'.join(lines)
    m = re.search(r'\bgeometry\b\s*([{(])', flat, re.I)
    if not m:
        raise InputError('no "geometry {" block found')
    open_line = flat.count('\n', 0, m.start()) + 1
    closer = BRACKETS[m.group(1)]
    end = flat.find(closer, m.end())
    if end < 0:
        raise InputError(f'the geometry block is not closed with {closer!r}', open_line)
    items, line = [], flat.count('\n', 0, m.end()) + 1
    for part in re.split(r'(\n|,)', flat[m.end():end]):
        if part == '\n':
            line += 1
        elif part != ',' and part.split():
            items.append((part.split(), line))
    return items, open_line


def _check_near_misses(geo, atom_lines):
    """Checks that distinct generated atoms must not nearly coincide."""
    ops = pg.standard_operations(geo.group)
    expanded = sym.expand([(None, a.position) for a in geo.atoms], ops)
    for i, j, d in sym.close_pairs([q for _, q, _, _ in expanded]):
        _, _, ki, gi = expanded[i]
        _, _, kj, gj = expanded[j]
        label = geo.atoms[ki].label
        if ki == kj:
            op = pg.describe_operation(ops[gj] @ ops[gi].T)
            msg = (f'{label}: two of its images ({op}) lie {d:.3f} Å apart; an atom on a '
                   f'symmetry element must lie on it within {sym.MERGE_TOL} Å')
        else:
            msg = (f'{label} and the atom on line {atom_lines[kj]} generate images '
                   f'{d:.3f} Å apart')
        raise InputError(msg, atom_lines[ki])


BOHR = 0.529177210544       # Å (CODATA 2022)


def scan_block(at_file, kind, direction_file, displacement, steps=10):
    """Returns a Qray scan block from the reference to the drawn displacement:
    λ is the sum of the atomic displacement lengths in bohr."""
    length = float(np.linalg.norm(displacement, axis=1).sum()) / BOHR
    return (f'scan {{\n'
            f'  at       file {at_file}\n'
            f'  {kind:<8} file {direction_file}\n'
            f'  steps    {steps} from 0.0 to {length:.6g}'
            f'      # λ = Σ|dᵢ| in bohr; the drawn displacement is λ = {length:.6g}\n'
            f'}}\n')
