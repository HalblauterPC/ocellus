"""Built-in example molecules (Å), as lists of Atom."""
from math import cos, pi, sin, sqrt

import numpy as np

from .elements import Atom


def _rotate_z(v, angle):
    c, s = cos(angle), sin(angle)
    return [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]]


def water():
    return [Atom('O', None, [0, 0, 0.1173]), Atom('H', None, [0, 0.7572, -0.4692]),
            Atom('H', None, [0, -0.7572, -0.4692])]


def ammonia():
    return [Atom('N', None, [0, 0, 0.1162])] + [
        Atom('H', None, _rotate_z([0.9377, 0, -0.2711], 2 * pi * k / 3)) for k in range(3)]


def methane():
    r = 1.09 / sqrt(3)
    corners = [(1, 1, 1), (-1, -1, 1), (-1, 1, -1), (1, -1, -1)]
    return [Atom('C')] + [Atom('H', None, r * np.array(c)) for c in corners]


def ch3d():
    """The example of Qray's input-examples.md (C3v; Td only to 4e-5 Å)."""
    return [Atom('C'), Atom('H', 2, [0, 0, 1.09])] + [
        Atom('H', None, _rotate_z([1.0277, 0, -0.3633], 2 * pi * k / 3)) for k in range(3)]


def benzene():
    atoms = []
    for k in range(6):
        t = 2 * pi * k / 6
        atoms += [Atom('C', None, [1.397 * cos(t), 1.397 * sin(t), 0]),
                  Atom('H', None, [2.481 * cos(t), 2.481 * sin(t), 0])]
    return atoms


def ethane():
    atoms = [Atom('C', None, [0, 0, 0.7655]), Atom('C', None, [0, 0, -0.7655])]
    for k in range(3):
        t = 2 * pi * k / 3
        atoms += [Atom('H', None, [1.0174 * cos(t), 1.0174 * sin(t), 1.1627]),
                  Atom('H', None, [1.0174 * cos(t + pi / 3), 1.0174 * sin(t + pi / 3), -1.1627])]
    return atoms


def sf6():
    return [Atom('S')] + [Atom('F', None, v) for v in np.vstack([np.eye(3), -np.eye(3)]) * 1.564]


def ferrocene():
    """Staggered ferrocene (D5d)."""
    def ring(element, radius, z, phase):
        return [Atom(element, None, [radius * cos(2 * pi * k / 5 + phase),
                                     radius * sin(2 * pi * k / 5 + phase), z]) for k in range(5)]
    return ([Atom('Fe')] + ring('C', 1.2, 1.66, 0) + ring('H', 2.28, 1.66, 0)
            + ring('C', 1.2, -1.66, pi / 5) + ring('H', 2.28, -1.66, pi / 5))


def co2():
    return [Atom('C'), Atom('O', None, [0, 0, 1.16]), Atom('O', None, [0, 0, -1.16])]


PRESETS = {
    'Water (C2v)': water,
    'Ammonia (C3v)': ammonia,
    'Methane (Td)': methane,
    'CH3D (C3v ⊂ Td)': ch3d,
    'Ethane, staggered (D3d)': ethane,
    'Benzene (D6h)': benzene,
    'SF6 (Oh)': sf6,
    'Ferrocene, staggered (D5d)': ferrocene,
    'CO2 (D∞h)': co2,
}
