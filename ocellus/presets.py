"""Built-in example molecules (Å), as lists of Atom."""
from math import cos, pi, sin, sqrt

import numpy as np

from . import pointgroups as pg
from .elements import Atom


def _c3():
    """Returns the rotations of C3 about z."""
    return pg.powers(pg.proper_rotation(pg.Z_AXIS, 3))


def water():
    return [Atom('O', None, [0, 0, 0.1173]), Atom('H', None, [0, 0.7572, -0.4692]),
            Atom('H', None, [0, -0.7572, -0.4692])]


def ammonia():
    return [Atom('N', None, [0, 0, 0.1162])] + [
        Atom('H', None, r @ [0.9377, 0, -0.2711]) for r in _c3()]


def methane():
    r = 1.09 / sqrt(3)
    corners = [(1, 1, 1), (-1, -1, 1), (-1, 1, -1), (1, -1, -1)]
    return [Atom('C')] + [Atom('H', None, r * np.array(c)) for c in corners]


def ch3d():
    """Returns CH3D: C3v; Td for the electrons (to 4e-5 Å)."""
    return [Atom('C'), Atom('H', 2, [0, 0, 1.09])] + [
        Atom('H', None, r @ [1.0277, 0, -0.3633]) for r in _c3()]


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
    """Returns staggered ferrocene (D5d)."""
    def ring(element, radius, z, phase):
        return [Atom(element, None, [radius * cos(2 * pi * k / 5 + phase),
                                     radius * sin(2 * pi * k / 5 + phase), z]) for k in range(5)]
    return ([Atom('Fe')] + ring('C', 1.2, 1.66, 0) + ring('H', 2.28, 1.66, 0)
            + ring('C', 1.2, -1.66, pi / 5) + ring('H', 2.28, -1.66, pi / 5))


def co2():
    return [Atom('C'), Atom('O', None, [0, 0, 1.16]), Atom('O', None, [0, 0, -1.16])]


def water_dimer():
    """Returns a water dimer (Cs), typical distances:
    O-O 2.91 Å, nearly linear hydrogen bond."""
    r, half = 0.96, 0.5 * 104.5 * pi / 180
    tilt = 55 * pi / 180           # of the acceptor's bisector from the O-O line
    x, y, z = r * cos(half) * sin(tilt), r * sin(half), 2.91 + r * cos(half) * cos(tilt)
    free = 2 * half
    return [Atom('O'), Atom('H', None, [0, 0, r]),
            Atom('H', None, [r * sin(free), 0, r * cos(free)]),
            Atom('O', None, [0, 0, 2.91]),
            Atom('H', None, [-x, y, z]), Atom('H', None, [-x, -y, z])]


def zundel():
    """Returns the H5O2+ ion (C2 about z), typical distances:
    the proton midway, O-O 2.39 Å."""
    r, half, lean = 0.97, 54.5 * pi / 180, 50 * pi / 180    # O-H, half of H-O-H, tilt off x
    side = np.array([0, sqrt(0.5), sqrt(0.5)])
    bisector = cos(lean) * pg.X_AXIS + sin(lean) * side
    across = np.cross(pg.X_AXIS, side)
    oxygen = 1.195 * pg.X_AXIS
    water = [('O', oxygen)] + [
        ('H', oxygen + r * (cos(half) * bisector + s * sin(half) * across)) for s in (1, -1)]
    return [Atom('H')] + [Atom(e, None, c2 @ x) for c2 in
                          pg.powers(pg.proper_rotation(pg.Z_AXIS, 2)) for e, x in water]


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
    'Water dimer (Cs)': water_dimer,
    'Zundel ion H5O2⁺': zundel,
}
