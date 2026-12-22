"""Simple chemistry guesses for Relax: bonds limited by valence, bond orders
from the free valences, ideal lengths and angles.

Not a force field: only rules of thumb that make a sketch look like a
molecule, applied under the symmetry of the sketch.  Equivalent atoms get the
same targets, so the symmetry averages what the rules break (benzene's
alternating single and double bonds become six equal ones).
"""

import numpy as np

from .elements import covalent_radius, ideal_angle, period_and_group, valence_electrons
from .internals import Contacts, Internal, Target

BOND_RATIO = 1.3        # a bond is at most this times the sum of the covalent radii
                        # (benzene's meta C-C is 1.59); an atom left without a bond
                        # still joins its nearest partner
TIE = 1e-6              # pairs this close in ratio are taken together (symmetry)
PAULING = 0.71          # Å: d(n) = d(1) - 0.71 log10(n) for bond order n
CONTACT = 1.5           # atoms not bonded and with no common neighbour: ≥ this × d(1)
WEIGHTS = {'bond': 1.0, 'angle': 0.3, 'planar': 0.1, 'contact': 1.0}


def capacity(element):
    """Most bonds an atom takes: main group up to 4 valence electrons: the
    valence; period 2 beyond: 8 - valence (octet); heavier p block: the
    valence (expanded octets); metals and the rest: 12."""
    valence = valence_electrons(element)
    if valence is None:
        return 12
    if valence <= 4:
        return valence
    period, _ = period_and_group(element)
    return 8 - valence if period <= 2 else valence


def is_metal(element):
    """No main-group valence: bonds to it (dative, hapto) leave the partner's
    valence, bond orders and ideal angles alone."""
    return valence_electrons(element) is None


def bonds(elements, positions):
    """Bonded pairs (i, j), i < j.  Pairs are taken by increasing distance over
    the sum of the radii, up to BOND_RATIO (pairs of two one-bond atoms
    last), while both atoms have room
    (capacity); pairs tied within TIE go in together, so equivalent bonds are
    never split.  An atom still without a bond is joined to the nearest atom
    with room left."""
    n = len(elements)
    x = np.asarray(positions, float)
    radius = np.array([covalent_radius(e) for e in elements])
    room = [capacity(e) for e in elements]
    dist = np.linalg.norm(x[:, None] - x[None], axis=2)
    ratio = dist / (radius[:, None] + radius[None])
    # two atoms with room for one bond each make a closed diatomic (H2, HF):
    # such pairs come after every pair with an atom that takes several bonds
    pairs = sorted(((max(room[i], room[j]) == 1, ratio[i, j]), i, j)
                   for i in range(n) for j in range(i + 1, n) if ratio[i, j] < BOND_RATIO)
    chosen = []
    k = 0
    while k < len(pairs):
        first = pairs[k][0]
        tied = [(i, j) for key, i, j in pairs[k:] if key[0] == first[0]
                and key[1] - first[1] < TIE]
        k += len(tied)
        taken = [(i, j) for i, j in tied if room[i] > 0 and room[j] > 0]   # room before
        for i, j in taken:
            _use(room, elements, i, j)
        chosen += taken
    bonded = {i for pair in chosen for i in pair}
    for i in range(n):
        if i in bonded or room[i] <= 0:
            continue
        partners = [j for j in np.argsort(ratio[i]) if j != i and room[j] > 0]
        if partners:
            j = int(partners[0])
            chosen.append((min(i, j), max(i, j)))
            _use(room, elements, i, j)
            bonded |= {i, j}
    return sorted(set(chosen))


def _use(room, elements, i, j):
    """A bond i-j uses room on both; a main-group atom's room is not used by a
    bond to a metal."""
    metal_i, metal_j = is_metal(elements[i]), is_metal(elements[j])
    if metal_i or not metal_j:
        room[i] -= 1
    if metal_j or not metal_i:
        room[j] -= 1


def bond_orders(elements, pairs):
    """Bond order per pair: 1, raised while both atoms have free valence
    (capacity minus bonds), atoms with the fewest options first."""
    free = [0 if is_metal(e) else capacity(e) for e in elements]
    main = [(i, j) for i, j in pairs if not (is_metal(elements[i]) or is_metal(elements[j]))]
    for i, j in main:
        free[i] -= 1
        free[j] -= 1
    order = {p: 1 for p in pairs}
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
    """Sum of the covalent radii, shortened by Pauling's rule for multiple bonds."""
    return covalent_radius(a) + covalent_radius(b) - PAULING * np.log10(order)


def relax_targets(elements, positions, ghosts=()):
    """Targets for Relax: bond lengths, ideal angles at main-group atoms,
    planarity across double bonds between trigonal atoms; and contacts between
    atoms that are neither bonded nor share a neighbour.
    Returns (targets, contacts)."""
    x = np.asarray(positions, float)
    real = [i for i in range(len(elements)) if i not in set(ghosts)]
    sub = bonds([elements[i] for i in real], x[real])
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
                targets.append(Target(Internal((a, b, c)), np.radians(ideal[b]),
                                      WEIGHTS['angle']))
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
    apart = np.zeros((len(elements), len(elements)), bool)
    apart[np.ix_(real, real)] = True
    for b, ns in neighbours.items():
        apart[b, ns] = apart[ns, b] = False
        apart[np.ix_(ns, ns)] = False
    i, j = np.where(np.triu(apart, 1))
    radius = np.array([covalent_radius(e) for e in elements])
    contacts = Contacts(np.stack([i, j], axis=1), CONTACT * (radius[i] + radius[j]),
                        WEIGHTS['contact'])
    return targets, contacts
