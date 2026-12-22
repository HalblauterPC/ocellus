"""Atoms: element data, atom labels and the ``Atom`` record."""
from __future__ import annotations

import colorsys
import re
from dataclasses import dataclass, field

import numpy as np

SYMBOLS = ('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe '
           'Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In '
           'Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W '
           'Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm').split()

# Covalent radii in Å (Cordero et al. 2008); they decide bonds and ball sizes.
COVALENT_RADIUS = dict(zip(SYMBOLS, [
    0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58, 1.66, 1.41, 1.21,
    1.11, 1.07, 1.05, 1.02, 1.06, 2.03, 1.76, 1.70, 1.60, 1.53, 1.39, 1.39, 1.32,
    1.26, 1.24, 1.32, 1.22, 1.22, 1.20, 1.19, 1.20, 1.20, 1.16, 2.20, 1.95, 1.90,
    1.75, 1.64, 1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44, 1.42, 1.39, 1.39, 1.38,
    1.39, 1.40, 2.44, 2.15, 2.07, 2.04, 2.03, 2.01, 1.99, 1.98, 1.98, 1.96, 1.94, 1.92,
    1.92, 1.89, 1.90, 1.87, 1.87, 1.75, 1.70, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36, 1.32,
    1.45, 1.46, 1.48, 1.40, 1.50, 1.50, 2.60, 2.21, 2.15, 2.06, 2.00, 1.96, 1.90, 1.87,
    1.80, 1.69]))     # Cordero's table ends at Cm

# Ball colours.  Main-group non-metals keep the usual CPK colours;
# the rest follows a system: halogens from green fluorine to violet iodine,
# noble gases in the colours of their discharge lamps, metals grey with more blue
# further right in the table and darker further down, copper and silver as such.
CPK = {'H': '#f2f2f0', 'C': '#a8a8a8', 'N': '#3f6fd0', 'O': '#b5241f', 'P': '#f08a2a',
       'S': '#f0c93a', 'Se': '#e8a032', 'B': '#f2b0a0', 'Si': '#d8c09a', 'Ge': '#8fa3a3',
       'As': '#b58ad6', 'Sb': '#9e73b5', 'Te': '#c98a3a'}
HALOGENS = {'F': '#a6e36b', 'Cl': '#4fbf4f', 'Br': '#3f8fc0', 'I': '#7a3fa0',
            'At': '#5a2d6e'}
NOBLE_GASES = {'He': '#ffb08a', 'Ne': '#ff5a36', 'Ar': '#b07cff', 'Kr': '#dfe6ff',
               'Xe': '#6fa8ff', 'Rn': '#e0607a'}
NATIVE_METALS = {'Fe': '#652b22', 'Cu': '#d08860', 'Ag': '#d9dde3', 'Au': '#ffbf00'}


def period_and_group(element):
    """Returns the row and column (1-18) in the periodic table;
    lanthanides and actinides count as group 3."""
    z = SYMBOLS.index(element) + 1
    periods = [(1, 2), (3, 10), (11, 18), (19, 36), (37, 54), (55, 86), (87, 118)]
    for period, (first, last) in enumerate(periods, 1):
        if first <= z <= last:
            column = z - first + 1
            if period == 1:
                return period, 1 if z == 1 else 18
            if period in (2, 3) and column > 2:
                column += 10                     # p block starts at group 13
            if period >= 6 and column > 2:      # the f block (15 elements) sits in group 3
                column = max(3, column - 14)
            return period, column
    raise ValueError(element)


def base_color(element):
    for table in (CPK, HALOGENS, NOBLE_GASES, NATIVE_METALS):
        if element in table:
            return table[element]
    if element not in SYMBOLS:
        return '#e48ac8'
    period, group = period_and_group(element)
    saturation = 0.04 + 0.26 * (min(group, 13) - 1) / 12     # bluer to the right
    value = 0.95 - 0.08 * (period - 2)                      # darker further down
    return _hsv_to_hex(215, saturation, value)


def _hsv_to_hex(hue, saturation, value):
    r, g, b = colorsys.hsv_to_rgb(hue / 360, saturation, value)
    return '#' + ''.join(f'{round(255 * c):02x}' for c in (r, g, b))


def colors(element):
    """Returns the (lit, shaded) colours of a ball."""
    lit = base_color(element)
    r, g, b = (int(lit[k:k + 2], 16) / 255 for k in (1, 3, 5))
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    return lit, _hsv_to_hex(360 * h, min(1.0, s * 1.1), v * 0.65)


# Hydrogen isotopes with symbols of their own; written back as H(2), H(3).
ISOTOPE_SYMBOLS = {'D': 2, 'T': 3}

# Atom labels: element, optional mass number in
# brackets, optional '*' for a ghost atom (basis functions, no nucleus).
LABEL_RE = re.compile(r'^([A-Za-z]{1,2})(?:\((\d+)\))?(\*)?$')


def valence_electrons(element):
    """Returns the valence electrons of a main-group element (s and p block), else None."""
    if element not in SYMBOLS:
        return None
    if element == 'H':
        return 1
    if element == 'He':
        return 2
    _, group = period_and_group(element)
    return group if group <= 2 else group - 10 if group >= 13 else None


TETRAHEDRAL_DEGREES = 109.4712206      # arccos(-1/3)


def ideal_angle(element, neighbours, on_lone_pairs=0):
    """Returns the ideal angle (degrees) between two bonds of a main-group atom
    with ``neighbours`` bonded atoms, from its steric number (bonds + lone pairs;
    lone pairs = min(valence - 4, valence - bonds), at least 0):
    2 → 180°, 3 → 120°, 4 → tetrahedral.
    None for metals, for steric numbers above 4 and for fewer than two partners.
    ``on_lone_pairs``: hydrogen bonds it accepts, which count as partners
    but take the place of a lone pair."""
    valence = valence_electrons(element)
    if valence is None or neighbours + on_lone_pairs < 2:
        return None
    lone_pairs = max(0, min(valence - 4, valence - neighbours))
    if period_and_group(element)[0] == 2:                      # octet: H3O+, NH4+
        lone_pairs = min(lone_pairs, max(0, 4 - neighbours))
    return {2: 180.0, 3: 120.0, 4: TETRAHEDRAL_DEGREES}.get(neighbours + lone_pairs)


def covalent_radius(element):
    return COVALENT_RADIUS.get(element, 1.5)


def ball_radius(element):
    """Returns the drawn radius in Å: grows with the covalent radius, but less."""
    return 0.20 + 0.32 * covalent_radius(element)


def parse_label(text):
    """Parses an atom label: 'C', 'H(2)', 'D', 'H*' -> (element, isotope or None, ghost)."""
    match = LABEL_RE.match(text.strip())
    if not match:
        raise ValueError(f'bad atom label {text!r}: expected e.g. C, H(2), D or H*')
    symbol, mass, star = match.groups()
    symbol = symbol.capitalize()
    isotope = int(mass) if mass else None
    if symbol in ISOTOPE_SYMBOLS:
        if isotope:
            raise ValueError(f'bad atom label {text!r}: {symbol} already names an isotope')
        symbol, isotope = 'H', ISOTOPE_SYMBOLS[symbol]
    if symbol not in COVALENT_RADIUS:
        raise ValueError(f'unknown element in atom label {text!r}')
    if star and isotope:
        raise ValueError(f'bad atom label {text!r}: a ghost atom has no mass, write {symbol}*')
    return symbol, isotope, bool(star)


def format_label(element, isotope=None, ghost=False):
    return element + (f'({isotope})' if isotope else '') + ('*' if ghost else '')


@dataclass
class Atom:
    element: str
    isotope: int | None = None     # mass number; None = most abundant isotope
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))   # Å
    ghost: bool = False            # basis functions without a nucleus (label H*)

    def __post_init__(self):
        self.position = np.asarray(self.position, float).copy()

    @classmethod
    def from_label(cls, label, position):
        element, isotope, ghost = parse_label(label)
        return cls(element, isotope, position, ghost)

    @property
    def label(self):
        """Full label: tells apart everything the description group must."""
        return format_label(self.element, self.isotope, self.ghost)

    @property
    def electronic_label(self):
        """What the electrons see: element and ghost flag, not the mass."""
        return format_label(self.element, None, self.ghost)

    def moved_to(self, position):
        return Atom(self.element, self.isotope, position, self.ghost)
