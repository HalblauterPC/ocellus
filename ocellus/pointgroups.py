"""Point groups as sets of 3×3 orthogonal matrices.

Operations act on column vectors: x' = R x.
Every group has one standard orientation, with the symmetry elements along x, y, z where possible:

- principal axis along z;
  Cnv: one σv is the xz plane;
  Dn, Dnh, Dnd: one C2' along x;
  Cs: the mirror is the xy plane;
- T, Td, Th, O, Oh: C2 (or C4) axes along x, y, z and a C3 along (1, 1, 1);
- I, Ih: C2 axes along x, y, z and a C5 along (0, 1, φ).

Irreducible representations are real here: a pair of complex-conjugate irreps
is merged into one real E.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from math import acos, cos, pi, sin, sqrt

import numpy as np

PHI = (1 + sqrt(5)) / 2
CUBIC = ('T', 'Td', 'Th', 'O', 'Oh', 'I', 'Ih')     # with the icosahedral groups
MAXIMAL = ('Oh', 'Ih')      # subgroups of no other finite point group
MAX_AXIS_ORDER = 8          # highest n of Cn, Sn searched and offered
INVERSION = -np.eye(3)
X_AXIS, Y_AXIS, Z_AXIS = np.eye(3)
SUPERSCRIPTS = str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹')


# ------------------------------------------------------------------ operations
def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def perpendicular(v):
    """Returns a unit vector perpendicular to v."""
    return unit(np.cross(v, X_AXIS if abs(v[0]) < 0.9 * np.linalg.norm(v) else Y_AXIS))


def powers(matrix):
    """Returns E, g, g², ... of an operation of finite order."""
    out, g = [np.eye(3)], matrix
    while not np.allclose(g, np.eye(3), atol=1e-6) and len(out) < 2 * MAX_AXIS_ORDER:
        out.append(g)
        g = g @ matrix
    return out


def rotation(axis, angle):
    """Returns the rotation by ``angle`` about ``axis`` (right-handed, Rodrigues)."""
    a = unit(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + sin(angle) * k + (1 - cos(angle)) * (k @ k)


def reflection(normal):
    n = unit(normal)
    return np.eye(3) - 2 * np.outer(n, n)


def proper_rotation(axis, n):
    """Returns C_n, the rotation by 2π/n."""
    return rotation(axis, 2 * pi / n)


def improper_rotation(axis, n):
    """Returns S_n, the rotation by 2π/n
    followed by the reflection through the perpendicular plane."""
    return reflection(axis) @ rotation(axis, 2 * pi / n)


def sign_normalized(v):
    """Returns the unit vector whose first non-zero component is positive (axes have no sign)."""
    v = unit(v)
    for c in v:
        if abs(c) > 1e-6:
            return v if c > 0 else -v
    return v


@dataclass
class OperationType:
    kind: str                       # 'E', 'C', 'i', 's' (mirror) or 'S'
    order: int = 1                  # n of C_n^k or S_n^k
    axis: np.ndarray | None = None  # rotation axis or mirror normal, sign-normalised
    power: int = 1                  # k of C_n^k or S_n^k, about the sign-normalised axis


def _rotation_axis_angle(rot):
    """Returns the axis (sign-normalised) and angle in [0, 2π) of a proper rotation."""
    cos_angle = np.clip((np.trace(rot) - 1) / 2, -1, 1)
    antisymmetric = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])
    if np.linalg.norm(antisymmetric) > 1e-6:
        axis = sign_normalized(antisymmetric)
    else:                                # angle 0 or π: the axis is a column of R + 1
        m = rot + np.eye(3)
        axis = sign_normalized(m[:, np.argmax(np.linalg.norm(m, axis=0))]) \
            if np.linalg.norm(m) > 1e-6 else Z_AXIS
    sin_angle = np.dot(antisymmetric, axis) / 2
    return axis, np.arctan2(sin_angle, cos_angle) % (2 * pi)


def _as_fraction(angle, max_denominator=4 * MAX_AXIS_ORDER):
    """Returns (n, k) with angle = 2πk/n, smallest n."""
    for n in range(1, max_denominator + 1):
        k = round(angle * n / (2 * pi))
        if abs(angle - 2 * pi * k / n) < 1e-3:
            return n, k % n
    raise ValueError(f'rotation angle {angle} is not a fraction of 2π')


def classify_operation(matrix) -> OperationType:
    """Returns the OperationType: E, C_n^k, i, σ or S_n^k.
    An improper operation R = -Q (Q proper, angle α)
    is a reflection times a rotation by α + π about the same axis."""
    r = np.asarray(matrix)
    proper = np.linalg.det(r) > 0
    axis, angle = _rotation_axis_angle(r if proper else -r)
    if not proper:
        angle = (angle + pi) % (2 * pi)
    n, k = _as_fraction(angle)
    if proper:
        return OperationType('E') if k == 0 else OperationType('C', n, axis, k)
    if k == 0:
        return OperationType('s', 1, axis)
    if (n, k) == (2, 1):
        return OperationType('i', 2)
    if n % 2 and k % 2 == 0:             # S_n^k with odd n: odd k is the improper one
        k += n
    return OperationType('S', n, axis, k)


def describe_operation(matrix):
    """Returns a readable name, e.g. 'C3 about z', 'C3² about z', 'σ ⊥ (1, -1, 0)', 'i'."""
    op = classify_operation(matrix)
    if op.kind in ('E', 'i'):
        return op.kind
    names = {(1, 0, 0): 'x', (0, 1, 0): 'y', (0, 0, 1): 'z'}
    rounded = tuple(round(float(c), 3) + 0.0 for c in op.axis)
    axis = names.get(rounded, '(' + ', '.join(f'{c:g}' for c in rounded) + ')')
    if op.kind == 's':
        return f'σ ⊥ {axis}'
    return f'{_symbol(op)} about {axis}'


def _symbol(op):
    """Returns the symbol 'C3', 'C3²', 'S6⁵' (without the axis)."""
    power = str(op.power).translate(SUPERSCRIPTS) if op.power > 1 else ''
    return f'{op.kind}{op.order}{power}'


def index_of(operations, matrix, tol):
    """Returns the index of ``matrix`` in ``operations`` (max-norm within tol), or -1."""
    if len(operations) == 0:
        return -1
    deviation = np.abs(np.asarray(operations) - matrix).max(axis=(1, 2))
    k = int(np.argmin(deviation))
    return k if deviation[k] < tol else -1


def close_group(generators, tol=1e-3, limit=240):
    """Returns all products of the generators, or None if there are more than ``limit``."""
    ops = [np.eye(3)]
    for g in generators:
        if index_of(ops, g, tol) < 0:
            ops.append(np.asarray(g, float))
    i = 0
    while i < len(ops):
        known = np.array(ops)
        products = ops[i] @ known
        deviation = np.abs(products[:, None] - known).max(axis=(2, 3)).min(1)
        new = []
        for product in products[deviation >= tol]:
            if index_of(new, product, tol) < 0:
                new.append(product)
        ops.extend(new)
        if len(ops) > limit:
            return None
        i += 1
    return np.array(ops)


# ---------------------------------------------------- groups in standard frame
AXIAL_GROUP_RE = re.compile(r'^([CDS])(\d+)([vhd]?)$')


def standard_generators(name):
    """Returns the generators of the group ``name``
    in the standard orientation (module docstring)."""
    if name == 'C1':
        return []
    if name == 'Cs':
        return [reflection(Z_AXIS)]
    if name == 'Ci':
        return [INVERSION]
    if name in ('T', 'Td', 'Th'):
        gens = [proper_rotation(Z_AXIS, 2), proper_rotation(X_AXIS, 2),
                proper_rotation((1, 1, 1), 3)]
        return gens + {'T': [], 'Td': [improper_rotation(Z_AXIS, 4)], 'Th': [INVERSION]}[name]
    if name in ('O', 'Oh'):
        gens = [proper_rotation(Z_AXIS, 4), proper_rotation((1, 1, 1), 3)]
        return gens + ([INVERSION] if name == 'Oh' else [])
    if name in ('I', 'Ih'):
        gens = [proper_rotation(Z_AXIS, 2), proper_rotation(X_AXIS, 2),
                proper_rotation((1, 1, 1), 3), proper_rotation((0, 1, PHI), 5)]
        return gens + ([INVERSION] if name == 'Ih' else [])
    match = AXIAL_GROUP_RE.match(name)
    if not match:
        raise ValueError(f'unknown point group {name}')
    family, n, suffix = match.group(1), int(match.group(2)), match.group(3)
    if family == 'S':
        return [improper_rotation(Z_AXIS, n)]
    extra = {('C', ''): [], ('C', 'v'): [reflection(Y_AXIS)],        # σv = xz
             ('C', 'h'): [reflection(Z_AXIS)],
             ('D', ''): [proper_rotation(X_AXIS, 2)],                # C2' along x
             ('D', 'h'): [proper_rotation(X_AXIS, 2), reflection(Z_AXIS)],
             ('D', 'd'): [proper_rotation(X_AXIS, 2), improper_rotation(Z_AXIS, 2 * n)]}
    return [proper_rotation(Z_AXIS, n)] + extra[family, suffix]


@cache
def standard_operations(name):
    ops = close_group(standard_generators(name), tol=1e-6)
    ops.setflags(write=False)
    return ops


@cache
def group_names():
    """Returns every group ocellus knows, largest first."""
    names = ['C1', 'Cs', 'Ci', 'S4', 'S6', 'S8', 'T', 'Td', 'Th', 'O', 'Oh', 'I', 'Ih']
    for n in range(2, MAX_AXIS_ORDER + 1):
        names += [f'C{n}', f'C{n}v', f'C{n}h', f'D{n}', f'D{n}h', f'D{n}d']
    return tuple(sorted(names, key=lambda s: (-len(standard_operations(s)), s)))


@cache
def group_families():
    """Returns the groups by family, for menus: {family: [names, by n]}."""
    families = {'C1, Cs, Ci': ['C1', 'Cs', 'Ci'], 'Cn': [], 'Cnv': [], 'Cnh': [], 'Dn': [],
                'Dnh': [], 'Dnd': [], 'S2n': [], 'cubic, icosahedral': []}
    for name in sorted(group_names(), key=lambda g: (len(standard_operations(g)), g)):
        match = AXIAL_GROUP_RE.match(name)
        if name in families['C1, Cs, Ci']:
            continue
        if not match:
            families['cubic, icosahedral'].append(name)
        else:
            letter, _, suffix = match.groups()
            families['S2n' if letter == 'S' else f'{letter}n{suffix}'].append(name)
    return families


# ----------------------------------------------------- naming a set of operations
@dataclass
class Axis:
    direction: np.ndarray
    rotation_order: int = 1     # highest n of a Cn about it
    improper_order: int = 1     # highest n of an Sn about it


@dataclass
class SymmetryElements:
    axes: list
    plane_normals: list
    has_inversion: bool


def symmetry_elements(operations):
    """Returns the distinct axes, mirror planes and the inversion centre of a group."""
    axes, normals, has_inversion = [], [], False
    for r in operations:
        op = classify_operation(r)
        if op.kind == 'i':
            has_inversion = True
        elif op.kind == 's':
            if not any(abs(np.dot(op.axis, n)) > 0.995 for n in normals):
                normals.append(op.axis)
        elif op.kind in ('C', 'S'):
            axis = next((a for a in axes if abs(np.dot(a.direction, op.axis)) > 0.995), None)
            if axis is None:
                axis = Axis(op.axis)
                axes.append(axis)
            if op.kind == 'C':
                axis.rotation_order = max(axis.rotation_order, op.order)
            else:
                axis.improper_order = max(axis.improper_order, op.order)
    return SymmetryElements(axes, normals, has_inversion)


def name_group(operations):
    """Returns the Schoenflies name of a closed set of operations."""
    elements = symmetry_elements(operations)
    rotations = [a for a in elements.axes if a.rotation_order > 1]
    if sum(a.rotation_order >= 3 for a in rotations) > 1:       # cubic or icosahedral
        orders = {a.rotation_order for a in rotations}
        if 5 in orders:
            return 'Ih' if elements.has_inversion else 'I'
        if 4 in orders:
            return 'Oh' if elements.has_inversion else 'O'
        if elements.has_inversion:
            return 'Th'
        return 'Td' if elements.plane_normals else 'T'
    if rotations:
        n = max(a.rotation_order for a in rotations)
        principal = max((a for a in rotations if a.rotation_order == n),
                        key=lambda a: a.improper_order)
        z = principal.direction
        perpendicular_c2 = any(abs(np.dot(a.direction, z)) < 0.05 for a in rotations)
        sigma_h = any(abs(np.dot(p, z)) > 0.95 for p in elements.plane_normals)
        sigma_v = any(abs(np.dot(p, z)) < 0.05 for p in elements.plane_normals)
        if perpendicular_c2:
            return f'D{n}h' if sigma_h else f'D{n}d' if sigma_v else f'D{n}'
        if sigma_h:
            return f'C{n}h'
        if sigma_v:
            return f'C{n}v'
        return f'S{2 * n}' if principal.improper_order == 2 * n else f'C{n}'
    if elements.plane_normals:
        return 'Cs'
    return 'Ci' if elements.has_inversion else 'C1'


# --------------------------------------------------------- standard frames
def element_directions(operations):
    elements = symmetry_elements(operations)
    return [a.direction for a in elements.axes] + list(elements.plane_normals)


def _contains(operations, matrix, tol=0.08):
    return index_of(operations, matrix, tol) >= 0


def find_frames(operations, name, first=False, max_frames=12):
    """Finds the embeddings of group ``name``'s standard frame into a group of operations.

    Returns rotation matrices F whose rows are the standard x, y, z axes in the
    current coordinates, such that F.T @ M @ F is in ``operations`` for every
    standard operation M.
    Frames differing only in axis signs count once.
    """
    operations = np.asarray(operations)
    generators = standard_generators(name)
    if not generators:
        return [np.eye(3)]
    if name == 'Ci':
        return [np.eye(3)] if _contains(operations, INVERSION) else []
    if len(operations) < len(standard_operations(name)):
        return []
    directions = element_directions(operations)
    frames = []
    about_z = generators[0]         # every group's first generator needs only z
    for z in directions:            # z along an element, x along a perpendicular one
        helper = perpendicular(z)
        frame = np.array([helper, np.cross(z, helper), z])
        if not _contains(operations, frame.T @ about_z @ frame):
            continue
        x_candidates = []
        for d in directions:
            if abs(np.dot(d, z)) < 0.02:
                x_candidates += [d, np.cross(z, d)]
        if not x_candidates:
            x_candidates = [helper]
        for x in x_candidates:
            x = unit(x - np.dot(x, z) * z)
            frame = np.array([x, np.cross(z, x), z])
            if not all(_contains(operations, frame.T @ m @ frame) for m in generators):
                continue
            if any(np.abs(np.abs(frame) - np.abs(f)).max() < 1e-3 for f in frames):
                continue
            frames.append(frame)
            if first or len(frames) >= max_frames:
                return frames
    return frames


@cache
def subgroups(name):
    """Returns the groups of group_names() that fit into group ``name``, largest first."""
    operations = standard_operations(name)
    return tuple(sub for sub in group_names()
                 if len(operations) % len(standard_operations(sub)) == 0
                 and find_frames(operations, sub, first=True))


# -------------------------------------------------------- character tables
@dataclass
class Irrep:
    label: str
    dimension: int
    characters: np.ndarray      # real character of each operation (standard order)


def _multiplication_table(operations):
    """Returns table[a, b]: index of a·b, the operation with the largest overlap tr(gᵀ a b)."""
    n = len(operations)
    products = operations[:, None] @ operations[None]
    return (products.reshape(-1, 9) @ operations.reshape(n, 9).T).argmax(1).reshape(n, n)


@cache
def _group_structure(name):
    """Returns the multiplication table, inverses and conjugacy classes
    of the standard operations."""
    ops = standard_operations(name)
    order = len(ops)
    table = _multiplication_table(ops)
    inverse = np.array([int(np.where(table[a] == 0)[0][0]) for a in range(order)])
    class_of = -np.ones(order, int)
    representatives = []
    for a in range(order):
        if class_of[a] < 0:
            for g in range(order):
                class_of[table[table[g, a], inverse[g]]] = len(representatives)
            representatives.append(a)
    return table, inverse, class_of, representatives


def multiplication_table(name):
    """Returns table[a, b]: index of a·b among the standard operations."""
    return _group_structure(name)[0]


def conjugacy_classes(name):
    """Returns the indices of the standard operations in each class;
    the identity's class first."""
    class_of = _group_structure(name)[2]
    return [list(np.where(class_of == k)[0]) for k in range(class_of.max() + 1)]


@cache
def character_table(name):
    """Returns the real irreps of ``name`` with Mulliken labels, by Burnside's method:
    the characters are the common eigenvectors of the class multiplication matrices."""
    ops = standard_operations(name)
    order = len(ops)
    table, inverse, class_of, representatives = _group_structure(name)
    n_classes = len(representatives)
    class_size = np.bincount(class_of, minlength=n_classes)
    # class multiplication coefficients c[r, s, t]: the simultaneous eigenvectors
    # of the matrices c[r] are the characters (up to normalisation)
    c = np.zeros((n_classes, n_classes, n_classes))
    for t, g in enumerate(representatives):
        for x in range(order):
            c[class_of[x], class_of[table[inverse[x], g]], t] += 1
    mix = np.tensordot(np.random.default_rng(7).normal(size=n_classes), c, axes=(0, 0))
    _, vectors = np.linalg.eig(mix)
    complex_irreps = []
    for i in range(n_classes):
        omega = vectors[:, i] / vectors[class_of[0], i]
        dim = sqrt(order / np.sum(np.abs(omega) ** 2 / class_size))
        complex_irreps.append((round(dim), (dim * omega / class_size)[class_of]))
    # merge complex-conjugate pairs into real two-dimensional representations
    real, used = [], set()
    for i, (dim, chars) in enumerate(complex_irreps):
        if i in used:
            continue
        if np.abs(chars.imag).max() < 1e-6:
            real.append((dim, chars.real))
            continue
        for j in range(i + 1, n_classes):
            if j not in used and np.abs(complex_irreps[j][1] - chars.conj()).max() < 1e-6:
                used.add(j)
                real.append((2 * dim, (chars + complex_irreps[j][1]).real))
                break
    labels = _mulliken_labels(name, ops, real)
    irreps = [Irrep(lab, dim, chars) for lab, (dim, chars) in zip(labels, real)]
    return sorted(irreps, key=_irrep_order)


def _irrep_order(irrep):
    """Returns the textbook order: g before u (' before ''), then A, B, E, T, G, H."""
    label = irrep.label
    return ("''" in label or label.endswith('u'), 'ABETGH'.index(label[0]), label)


def _mulliken_labels(name, ops, irreps):
    """Returns the Mulliken labels of [(dimension, characters)]:
    A or B by the principal operation,
    subscripts 1 and 2 by C2' or σv, g and u by i, ' and '' by σh."""
    def character(chars, matrix):
        return chars[index_of(ops, matrix, 1e-4)]

    if name in CUBIC:
        labels = _cubic_labels(name, character, irreps)
    elif name in ('C1', 'Cs', 'Ci'):
        labels = ['A'] * len(irreps)
    else:
        labels = _axial_labels(name, character, irreps)
    sigma_h = reflection(Z_AXIS)
    if _contains(ops, INVERSION, 1e-4):
        parity = [('g' if character(chars, INVERSION) > 0 else 'u') for _, chars in irreps]
    elif _contains(ops, sigma_h, 1e-4) and name not in CUBIC:
        parity = [("'" if character(chars, sigma_h) > 0 else "''") for _, chars in irreps]
    else:
        parity = [''] * len(irreps)
    return [label + p for label, p in zip(labels, parity)]


def _cubic_labels(name, character, irreps):
    """Returns the A, E, T, G, H labels with the subscripts of A and T:
    by σd in Td, by C4 in O and Oh, by C5 in I and Ih (there only T)."""
    letters = {1: 'A', 2: 'E', 3: 'T', 4: 'G', 5: 'H'}
    labels = []
    for dim, chars in irreps:
        subscript = ''
        if name == 'Td' and dim in (1, 3):
            symmetric = character(chars, reflection((1, -1, 0))) > 0
            subscript = '1' if symmetric == (dim == 1) else '2'
        elif name in ('O', 'Oh') and dim in (1, 3):
            subscript = '1' if character(chars, proper_rotation(Z_AXIS, 4)) > 0 else '2'
        elif name in ('I', 'Ih') and dim == 3:
            subscript = '1' if character(chars, proper_rotation((0, 1, PHI), 5)) > 0 else '2'
        labels.append(letters[dim] + subscript)
    return labels


def _axial_labels(name, character, irreps):
    family, n, suffix = AXIAL_GROUP_RE.match(name).groups()
    n = int(n)
    # the principal operation, of order N, tells A from B and numbers E1, E2, ...
    if family == 'S':
        principal, period = ((proper_rotation(Z_AXIS, n // 2), n // 2) if n % 4 == 2     # has i
                             else (improper_rotation(Z_AXIS, n), n))
    elif family == 'D' and suffix == 'd' and n % 2 == 0:
        principal, period = improper_rotation(Z_AXIS, 2 * n), 2 * n
    else:
        principal, period = proper_rotation(Z_AXIS, n), n
    # the secondary one gives subscripts 1 and 2: C2' (x) or σv (xz)
    secondary = (proper_rotation(X_AXIS, 2) if family == 'D'
                 else reflection(Y_AXIS) if (family, suffix) == ('C', 'v') else None)

    def e_index(chars):          # χ(P) = 2 cos(2πk/N) for E_k
        return round(acos(np.clip(character(chars, principal) / 2, -1, 1)) * period / (2 * pi))

    numbered = len({e_index(chars) for dim, chars in irreps if dim >= 2}) > 1
    labels = []
    for dim, chars in irreps:
        if dim >= 2:
            labels.append('E' + (str(e_index(chars)) if numbered else ''))
        elif family == 'D' and n == 2 and suffix != 'd':     # D2, D2h: B1, B2, B3
            symmetric = [character(chars, proper_rotation(a, 2)) > 0
                         for a in (Z_AXIS, Y_AXIS, X_AXIS)]
            labels.append('A' if all(symmetric) else f'B{symmetric.index(True) + 1}')
        else:
            label = 'A' if character(chars, principal) > 0 else 'B'
            if secondary is not None:
                label += '1' if character(chars, secondary) > 0 else '2'
            labels.append(label)
    return labels


def decompose(name, characters):
    """Returns the irreps in a real representation given by its characters, e.g. 'A1 + E'."""
    parts = []
    for irrep in character_table(name):
        multiplicity = np.dot(characters, irrep.characters) / len(characters)
        if _is_merged_pair(irrep):     # a merged complex pair has norm 2
            multiplicity /= 2
        k = round(multiplicity)
        if k:
            parts.append(f'{k}{irrep.label}' if k > 1 else irrep.label)
    return ' + '.join(parts)


def _is_merged_pair(irrep):
    return abs(np.dot(irrep.characters, irrep.characters) / len(irrep.characters) - 2) < 1e-6


# ------------------------------------------- character-table headers and functions
@cache
def labelled_classes(name):
    """Returns [(header, operation indices)] in textbook order:
    E, rotations (highest order first, C2 before C2′ before C2″),
    i, improper rotations, mirrors (σh, σv, σd)."""
    ops = standard_operations(name)
    rows = []
    for members in conjugacy_classes(name):
        types = [classify_operation(ops[i]) for i in members]
        first = min(types, key=lambda t: t.power)     # C3 rather than C3² in {C3, C3²}
        rows.append((_class_header(name, members, types, first), members, first, types))
    plane_rank, direction_rank = 'hvd', 'zyx'     # axis or mirror normal: z first

    def key(row):
        header, _, op, _ = row
        plane = next((c for c in header[header.find('σ') + 1:] if c in plane_rank), '')
        direction = 'xyz'[int(np.argmax(np.abs(op.axis)))] if '(' in header else ''
        return ({'E': 0, 'C': 1, 'i': 2, 'S': 3, 's': 4}[op.kind], -op.order, op.power,
                header.count('′') + 2 * header.count('″'),
                plane_rank.find(plane), direction_rank.find(direction), header)
    rows.sort(key=key)
    # T, Th: C3 (and S6) about the four body diagonals form two classes; the
    # second one is named by its highest power: 4C3, 4C3², 4S6, 4S6⁵
    seen, out = set(), []
    for header, members, _, types in rows:
        if header in seen:
            size = str(len(members))
            header = size + _symbol(max(types, key=lambda t: t.power))
        seen.add(header)
        out.append((header, members))
    return out


def _class_header(name, members, types, first):
    """Returns the header of one class: 'E', '2C3', '3σv', 'C2′', 'σ(xz)', ..."""
    size = '' if len(members) == 1 else str(len(members))
    if first.kind in ('E', 'i'):
        return size + first.kind
    symbol = _symbol(first)
    if first.kind == 's':
        symbol = 'σ' + _plane_kind(name, [t.axis for t in types])
    elif first.kind == 'C' and first.order == 2:
        symbol += _c2_kind(name, [t.axis for t in types])
    if len(members) == 1 and _needs_direction(name, first):
        symbol = (symbol.rstrip('hvd′″') if first.kind == 's' else symbol.rstrip('′″')) \
            + _direction(first)
    return size + symbol


def _along(v, axis):
    return abs(abs(np.dot(v, axis)) - 1) < 1e-6


def _plane_kind(name, normals):
    """Returns h, v or d for mirror planes (Mulliken's subscripts)."""
    if name in CUBIC:
        if name in ('I', 'Ih'):
            return ''
        return 'h' if any(_along(n, a) for n in normals for a in (X_AXIS, Y_AXIS, Z_AXIS)) else 'd'
    if any(_along(n, Z_AXIS) for n in normals):
        return 'h'
    if name.endswith('d'):
        return 'd'
    return 'v' if any(_along(n, Y_AXIS) for n in normals) else 'd'    # σv = xz


def _c2_kind(name, axes):
    """Returns '' for C2 along the principal axis
    (or coordinate axes in cubic groups), ′ or ″ otherwise."""
    if name in CUBIC:
        on_axes = any(_along(a, e) for a in axes for e in (X_AXIS, Y_AXIS, Z_AXIS))
        return '' if on_axes or name in ('I', 'Ih') else '′'
    if any(_along(a, Z_AXIS) for a in axes):
        return ''
    return '′' if any(_along(a, X_AXIS) for a in axes) else '″'


def _needs_direction(name, op_type):
    """Returns whether several single-operation classes of the same kind
    (C2 or σ, e.g. in C2v, D2h) are told apart by their axis or plane."""
    if op_type.kind not in ('C', 's') or (op_type.kind == 'C' and op_type.order != 2):
        return False
    ops = standard_operations(name)
    single = [classify_operation(ops[c[0]]) for c in conjugacy_classes(name) if len(c) == 1]
    return sum(t.kind == op_type.kind and t.order == op_type.order for t in single) > 1


def _direction(op_type):
    """Returns '(z)' for an axis, '(xy)' for a plane (named by the axes it contains)."""
    names = 'xyz'
    k = int(np.argmax(np.abs(op_type.axis)))
    if op_type.kind == 's':
        return '(' + ''.join(c for i, c in enumerate(names) if i != k) + ')'
    return f'({names[k]})'


def irrep_functions(name, irrep):
    """Returns which of x, y, z and Rx, Ry, Rz transform as ``irrep``, e.g. '(x, y)', 'Rz'.

    By the projection operator P = Σ χ(g) g;
    the standard frame aligns the irrep bases with x, y, z,
    so each function lands in one irrep.
    """
    ops = standard_operations(name)
    vector = sum(c * g for c, g in zip(irrep.characters, ops))
    pseudovector = sum(c * np.linalg.det(g) * g for c, g in zip(irrep.characters, ops))
    parts = []
    for projector, prefix in ((vector, ''), (pseudovector, 'R')):
        hits = [prefix + 'xyz'[k] for k in range(3) if np.linalg.norm(projector[:, k]) > 1e-6]
        if hits:
            parts.append(hits[0] if len(hits) == 1 else '(' + ', '.join(hits) + ')')
    return ', '.join(parts)


def character_table_rows(name):
    """Returns the class headers and the rows per irrep, for display:
    (label, character per class, functions)."""
    classes = labelled_classes(name)
    headers = [header for header, _ in classes]
    rows = [(irrep.label, [float(irrep.characters[members[0]]) for _, members in classes],
             irrep_functions(name, irrep)) for irrep in character_table(name)]
    return headers, rows
