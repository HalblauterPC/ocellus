"""Simple chemistry guesses for the view and Relax: bonds limited by valence,
hydrogen bonds, bond orders from the free valences, ideal lengths and angles.

Not a force field: only rules of thumb that make a sketch look like a
molecule, applied under the symmetry of the sketch.
Equivalent atoms get the same targets, so the symmetry averages
what the rules break, e.g. benzene's alternating valence order becomes six equal bonds.
"""

import numpy as np

from .elements import covalent_radius, ideal_angle, period_and_group, valence_electrons
from .internals import Contacts, Internal, Straight, Target

BOND_RATIO = 1.3        # a bond is at most this times the sum of the covalent radii
                        # (benzene's meta C-C is 1.59)
SNUG = 1.2              # atoms with a common neighbour bond only below this ratio
                        # (I...I in CI4 is 1.26)
SHARED = 1.05           # a proton is shared if its two distances differ by less
# Bondi's van der Waals radii (Å) of hydrogen and the usual acceptors
VDW_RADIUS = {'H': 1.20, 'N': 1.55, 'O': 1.52, 'F': 1.47, 'S': 1.80, 'Cl': 1.75}
H_BOND_RATIO = 0.9      # H...O up to 2.45 Å
H_BOND_ANGLE = 120.0    # degrees at H
RELAX_H_BOND_RATIO = 1.3        # Relax pulls H...O together from 3.5 Å
RELAX_H_BOND_ANGLE = 90.0
H_BOND_ORDER = 0.05     # Pauling's rule then gives H...O 1.89 Å, O...O 2.86 Å in water
TIE = 1e-6              # pairs this close in ratio are taken together (symmetry)
PAULING = 0.71          # Å: d(n) = d(1) - 0.71 log10(n) for bond order n
CONTACT = 1.5           # atoms not bonded and with no common neighbour: ≥ this × d(1)
WEIGHTS = {'bond': 1.0, 'angle': 0.3, 'planar': 0.1, 'contact': 1.0,
           'h_bond': 0.1, 'h_angle': 0.03}


def capacity(element):
    """Returns the most bonds an atom takes:
    main group up to 4 valence electrons: the valence;
    period 2 beyond: 8 - valence (octet);
    heavier p block: the valence (expanded octets);
    metals and the rest: 12."""
    valence = valence_electrons(element)
    if valence is None:
        return 12
    if valence <= 4:
        return valence
    period, _ = period_and_group(element)
    return 8 - valence if period <= 2 else valence


def is_metal(element):
    """Returns whether the element has no main-group valence:
    bonds to it (dative, hapto) leave the partner's valence, bond orders and ideal angles alone."""
    return valence_electrons(element) is None


def has_open_site(element):
    """Returns whether the element takes one bond beyond its valence,
    by a lone pair (H3O+, R-NH3+) or an empty orbital (BH4-).
    Not H, the alkali metals or carbon and its group."""
    valence = valence_electrons(element)
    return valence is not None and valence >= 3 and valence != 4


def is_ion_like(element):
    """Returns whether the element is ion-like:
    metals, and the alkali and alkaline earth elements."""
    return is_metal(element) or (element not in ('H', 'He') and valence_electrons(element) <= 2)


def _radii(elements):
    return np.array([covalent_radius(e) for e in elements])


def near_pairs(elements, positions, perms=None):
    """Returns {(i, j): ratio}, i < j, sorted: the pairs closer than BOND_RATIO times
    the sum of their covalent radii, and that ratio.

    perms: the atom permutation of each operation of a group the positions have exactly.
    Then only one atom per orbit is compared with the others; the operations give the rest."""
    n = len(elements)
    if n < 2:
        return {}
    x = np.asarray(positions, float)
    radius = _radii(elements)
    first = np.arange(n) if perms is None else np.unique(perms.min(0))
    square = np.sum(x ** 2, axis=1)
    limit = BOND_RATIO * (radius[first, None] + radius)
    # |x - y|² = |x|² + |y|² - 2 x·y, a little generous: the distance decides
    close = square[first, None] + square - 2 * x[first] @ x.T < limit ** 2 + 1e-6
    close[np.arange(len(first)), first] = False
    row, j = np.where(close)
    i = first[row]
    ratio = np.linalg.norm(x[i] - x[j], axis=1) / (radius[i] + radius[j])
    keep = ratio < BOND_RATIO
    i, j, ratio = i[keep], j[keep], ratio[keep]
    if perms is not None:
        i, j, ratio = perms[:, i].ravel(), perms[:, j].ravel(), np.tile(ratio, len(perms))
    code, where = np.unique(np.minimum(i, j) * n + np.maximum(i, j), return_index=True)
    return dict(zip(zip((code // n).tolist(), (code % n).tolist()), ratio[where].tolist()))


def bonds(elements, positions, join_lone=False, close=None):
    """Returns the bonded pairs (i, j), i < j, up to BOND_RATIO times the radii:
    the shortest first, while both atoms have room (``capacity``;
    pairs of two one-bond atoms last), then those that use an open site.
    Pairs tied within TIE go in together, so equivalent bonds are never split.
    A proton midway between two atoms is bonded to both.
    With ``join_lone`` an atom still without a bond is joined to the nearest atom
    with room left, however far.
    close: the ``near_pairs``, if known."""
    n = len(elements)
    positions = np.asarray(positions, float).reshape(-1, 3)
    ratio = near_pairs(elements, positions) if close is None else close
    room = [capacity(e) for e in elements]
    spare = [int(has_open_site(e)) for e in elements]
    neighbours = [set() for _ in range(n)]
    # two atoms with room for one bond each make a closed diatomic (H2, HF):
    # such pairs come after every pair with an atom that takes several bonds
    near = sorted(((max(room[i], room[j]) == 1, d), i, j) for (i, j), d in ratio.items())

    def fits(i, j):
        return room[i] > 0 and room[j] > 0

    def fits_open_site(i, j):
        """Returns whether one atom has room and the other an open site
        (or a lone pair for a metal)."""
        for a, b in ((i, j), (j, i)):
            if room[a] > 0 and room[b] <= 0:
                if is_metal(elements[a]):
                    return has_open_site(elements[b])
                return spare[b] > 0 and not is_ion_like(elements[a])
        return False

    def join(i, j):
        _use(room, elements, i, j)
        for a, b in ((i, j), (j, i)):
            if room[a] < 0 and not is_metal(elements[b]):
                spare[a] = 0
        neighbours[i].add(j)
        neighbours[j].add(i)

    for allowed in (fits, fits_open_site):
        for tied in _ties(near):
            for i, j in [p for p in tied if p[1] not in neighbours[p[0]] and allowed(*p)
                         and not (ratio[p] > SNUG and neighbours[p[0]] & neighbours[p[1]])]:
                join(i, j)
    around = _around(ratio, n)
    for h in range(n):
        if elements[h] == 'H' and len(neighbours[h]) == 1:
            i, = neighbours[h]
            if not has_lone_pair(elements[i]):
                continue
            for j, d in around[h].items():
                if j != i and d < SHARED * around[h][i] and has_lone_pair(elements[j]):
                    join(h, j)
    if join_lone:
        radius = _radii(elements)
        for i in range(n):
            if neighbours[i] or room[i] <= 0:
                continue
            apart = np.linalg.norm(positions - positions[i], axis=1) / (radius + radius[i])
            nearest = np.argsort(apart).tolist()
            partner = next((j for j in nearest if j != i and room[j] > 0), None)
            if partner is not None:
                join(i, partner)
    return [(i, j) for i in range(n) for j in sorted(neighbours[i]) if i < j]


def _around(ratio, n):
    """Returns, per atom, {neighbour: ratio} from ``near_pairs``, in the order of the atoms."""
    around = [{} for _ in range(n)]
    for (i, j), d in ratio.items():
        around[j][i] = d        # i < j: these come first, in order
    for (i, j), d in ratio.items():
        around[i][j] = d
    return around


def _ties(near):
    """Yields the runs of pairs with the same key within TIE, from sorted [(key, i, j)]."""
    k = 0
    while k < len(near):
        (kind, ratio), run = near[k][0], []
        while k < len(near) and near[k][0][0] == kind and near[k][0][1] - ratio < TIE:
            run.append(near[k][1:])
            k += 1
        yield run


def has_lone_pair(element):
    valence = valence_electrons(element)
    return valence is not None and 5 <= valence <= 7


def weak_bonds(elements, positions, pairs, close=None):
    """Returns the pairs (i, j), i < j, held together by less than a covalent bond,
    given the bonds ``pairs``:

    - hydrogen bonds D-H...A from N, O or F to an atom with a lone pair to spare,
      closer than H_BOND_RATIO times the van der Waals radii and with an angle
      at H above H_BOND_ANGLE;
      also both halves of a shared proton (in ``pairs``)
    - a metal ion next to a lone pair, as close as a bond but beyond the valences

    close: the ``near_pairs``, if known."""
    n = len(elements)
    if n < 2:
        return []
    x = np.asarray(positions, float)
    around = _around(near_pairs(elements, x) if close is None else close, n)
    neighbours = [set() for _ in range(n)]
    for i, j in pairs:
        neighbours[i].add(j)
        neighbours[j].add(i)
    found = set(hydrogen_bonds(elements, x, neighbours, H_BOND_RATIO, H_BOND_ANGLE))
    for h in range(n):
        if (elements[h] == 'H' and len(neighbours[h]) == 2
                and all(has_lone_pair(elements[d]) for d in neighbours[h])):
            found |= {(h, d) for d in neighbours[h]}                    # shared proton
    for m in range(n):
        if is_ion_like(elements[m]):
            found |= {(m, a) for a in around[m]
                      if has_lone_pair(elements[a]) and a not in neighbours[m]
                      and not neighbours[a] & neighbours[m]}
    return sorted({(min(p), max(p)) for p in found})


def hydrogen_bonds(elements, x, neighbours, max_ratio, min_angle):
    """Returns the pairs (h, a) of D-H...A with D = N, O or F and an acceptor A
    that has a lone pair to spare, with H...A below ``max_ratio`` times the van der Waals radii
    and D-H...A above ``min_angle`` (degrees)."""
    acceptors = [a for a, e in enumerate(elements) if e in VDW_RADIUS and e != 'H'
                 and len(neighbours[a]) <= capacity(e)]
    reaches = max_ratio * np.array([VDW_RADIUS['H'] + VDW_RADIUS[elements[a]] for a in acceptors])
    found = []
    for h, element in enumerate(elements):
        if element != 'H' or len(neighbours[h]) != 1:
            continue
        d, = neighbours[h]
        if elements[d] not in ('N', 'O', 'F'):
            continue
        apart = np.linalg.norm(x[acceptors] - x[h], axis=1)
        for k in np.where(apart < reaches + 1e-6)[0]:
            a = acceptors[k]
            u, v = x[d] - x[h], x[a] - x[h]
            reach = max_ratio * (VDW_RADIUS['H'] + VDW_RADIUS[elements[a]])
            if a != d and 0 < v @ v < reach ** 2 and u @ v < (
                    np.cos(np.radians(min_angle)) * np.sqrt((u @ u) * (v @ v))):
                found.append((h, a))
    return found


def _partners_to_relax(elements, x, neighbours):
    """Returns the hydrogen bonds Relax makes, found from further away than those drawn,
    the shortest first:
    one per hydrogen, one between the same two heavy atoms
    and one per lone pair of the acceptor (all that tie),
    and none that closes a ring of five or fewer atoms."""
    near = []
    for h, a in hydrogen_bonds(elements, x, neighbours, RELAX_H_BOND_RATIO, RELAX_H_BOND_ANGLE):
        d, = neighbours[h]
        close = {d}
        for _ in range(3):
            close |= {k for i in close for k in neighbours[i]}
        if a not in close:
            near.append(((0, np.linalg.norm(x[a] - x[h])), h, a, frozenset((d, a))))
    chosen, used = [], set()
    free = [min(3, (valence_electrons(e) or 0) - 4) for e in elements]     # lone pairs
    for tied in _ties(sorted(near, key=lambda t: t[0])):
        taken = [t for t in tied if not used & {t[0], t[2]} and free[t[1]] > 0]
        chosen += [(h, a) for h, a, _ in taken]
        used |= {k for h, _, pair in taken for k in (h, pair)}
        for _, a, _ in taken:
            free[a] -= 1
    return chosen


def _use(room, elements, i, j):
    """Uses up the room of a bond i-j on both atoms;
    a main-group atom's room is not used by a bond to a metal."""
    metal_i, metal_j = is_metal(elements[i]), is_metal(elements[j])
    if metal_i or not metal_j:
        room[i] -= 1
    if metal_j or not metal_i:
        room[j] -= 1


def bond_orders(elements, pairs):
    """Returns the bond order per pair: 1, raised while both atoms have free valence
    (capacity minus bonds), atoms with the fewest options first.
    The bonds of a hydrogen between two atoms (H5O2+, B2H6) are halves."""
    free = [0 if is_metal(e) else capacity(e) for e in elements]
    main = [(i, j) for i, j in pairs if not (is_metal(elements[i]) or is_metal(elements[j]))]
    for i, j in main:
        free[i] -= 1
        free[j] -= 1
    order = {p: 1 for p in pairs}
    count = np.bincount([i for p in main for i in p], minlength=len(elements))
    for i, j in main:       # hydrogen's one bond is divided among its partners
        shares = max([count[a] for a in (i, j) if elements[a] == 'H'], default=1)
        order[(i, j)] = 1 / shares
    while True:
        open_pairs = [p for p in main if free[p[0]] > 0 and free[p[1]] > 0 and order[p] < 3]
        if not open_pairs:
            return order
        options = {i: 0 for p in open_pairs for i in p}
        for i, j in open_pairs:
            options[i] += 1
            options[j] += 1
        i, j = min(open_pairs, key=lambda p: (min(options[p[0]], options[p[1]]), p))
        order[(i, j)] += 1
        free[i] -= 1
        free[j] -= 1


def bond_length(a, b, order=1):
    """Returns the sum of the covalent radii, shortened by Pauling's rule for multiple bonds."""
    return covalent_radius(a) + covalent_radius(b) - PAULING * np.log10(order)


def _angle_target(atoms, degrees, weight):
    if degrees == 180.0:
        return Straight(atoms, weight)
    return Target(Internal(atoms), np.radians(degrees), weight)


def relax_targets(elements, positions, ghosts=()):
    """Returns (targets, contacts, hydrogen bonds) for Relax.
    Targets: bond lengths, ideal angles at main-group atoms,
    planarity across double bonds between trigonal atoms;
    hydrogen bonds, straight at H and on a lone pair of the acceptor;
    and contacts between atoms that are not bonded (nor by a weak bond)
    and share no neighbour."""
    x = np.asarray(positions, float)
    real = [i for i in range(len(elements)) if i not in set(ghosts)]
    close = near_pairs([elements[i] for i in real], x[real])
    sub = bonds([elements[i] for i in real], x[real], join_lone=True, close=close)
    pairs = [(real[i], real[j]) for i, j in sub]
    orders = bond_orders(elements, pairs)
    neighbours = {i: [] for i in real}
    targets = []
    for i, j in pairs:
        targets.append(Target(Internal((i, j)),
                              bond_length(elements[i], elements[j], orders[(i, j)]),
                              WEIGHTS['bond']))
        neighbours[i].append(j)
        neighbours[j].append(i)
    main = {b: [a for a in ns if not is_metal(elements[a])] for b, ns in neighbours.items()}
    ideal = {b: ideal_angle(elements[b], len(ns)) for b, ns in main.items()}
    for b, ns in main.items():
        if ideal[b] is None:
            continue
        for k, a in enumerate(ns):
            for c in ns[k + 1:]:
                targets.append(_angle_target((a, b, c), ideal[b], WEIGHTS['angle']))
    for b, c in pairs:              # planar double bonds: dihedrals to 0 or 180°
        if orders[(b, c)] != 2 or ideal[b] != 120.0 or ideal[c] != 120.0:
            continue
        for a in main[b]:
            for d in main[c]:
                if a in (b, c) or d in (b, c) or a == d:
                    continue
                dihedral = Internal((a, b, c, d))
                flat = 0.0 if abs(dihedral.value(x)) < np.pi / 2 else np.pi
                targets.append(Target(dihedral, flat, WEIGHTS['planar']))
    h_bonds = _partners_to_relax(elements, x, {i: neighbours.get(i, []) for i in range(len(x))})
    accepted = {}
    for h, a in h_bonds:
        d, = neighbours[h]
        targets.append(Target(Internal((h, a)), bond_length('H', elements[a], H_BOND_ORDER),
                              WEIGHTS['h_bond']))
        targets.append(_angle_target((d, h, a), 180.0, WEIGHTS['h_angle']))
        accepted.setdefault(a, []).append(h)
    for a, hs in accepted.items():
        angle = ideal_angle(elements[a], len(main[a]), len(hs))
        if angle is None:
            continue
        for k, h in enumerate(hs):
            for c in main[a] + hs[k + 1:]:
                targets.append(_angle_target((h, a, c), angle, WEIGHTS['h_angle']))
    apart = np.zeros((len(elements), len(elements)), bool)
    apart[np.ix_(real, real)] = True
    for b, ns in neighbours.items():
        apart[b, ns] = apart[ns, b] = False
        apart[np.ix_(ns, ns)] = False
    weak = weak_bonds([elements[i] for i in real], x[real], sub, close)
    for i, j in [(real[i], real[j]) for i, j in weak] + h_bonds:
        apart[i, j] = apart[j, i] = False
    i, j = np.where(np.triu(apart, 1))
    radius = _radii(elements)
    contacts = Contacts(np.stack([i, j], axis=1), CONTACT * (radius[i] + radius[j]),
                        WEIGHTS['contact'])
    return targets, contacts, h_bonds
