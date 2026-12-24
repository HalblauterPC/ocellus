"""The edited molecule (no Qt): atoms, undo, and free or symmetry-locked editing."""
from __future__ import annotations

import copy
from itertools import combinations
from typing import NamedTuple

import numpy as np

from . import chemistry, internals, placement
from . import displacement as disp
from . import pointgroups as pg
from . import symmetry as sym
from .analysis import analyze, standard_coordinates
from .elements import Atom, covalent_radius


class Grabbed(NamedTuple):
    """Atoms being moved together, as they were at the start of the drag."""
    free: list      # (index, position, image_of entry or None)
    held: list      # the same for fixed atoms, which stay
    marks: tuple    # Molecule._marks()


class Molecule:
    """Build mode, free: ``atoms`` is the truth and the groups are detected.

    Build mode, locked: ``unique_atoms`` is the truth, in the standard frame of
    ``locked_group`` with the symmetry centre at the origin, and ``atoms`` is
    its expansion.
    Editing one atom edits its whole orbit;
     an atom that leaves its symmetry
    element gets more images.

    Displacement mode (``reference`` set): the reference geometry is fixed and
    ``atoms`` is the reference plus a displacement;
    no atom is created or deleted.
    With ``irrep_lock`` an atom moves with its whole orbit, inside the irrep
    chosen for the orbit (``irrep_choice``);
    without it, atoms move freely and the group drops as far as needed.
    Leaving the mode restores the reference.
    """

    SNAP = 0.5          # Å: an atom whose image comes this close snaps onto the element (locked)
    CENTRE_SNAP = 0.4   # Å: atoms this close to the centre snap onto it (a sphere)
    UNDO_DEPTH = 200
    RELAXED = 1e-3      # Å: a geometry this close to its relaxed form counts as relaxed
    DISPLACEMENT_TOL = 1e-4     # Å: detection tolerance against an exact reference

    def __init__(self):
        self.atoms: list[Atom] = []
        self.tol = 0.10                         # Å, symmetry detection
        self.chosen_group: str | None = None    # description group picked by the user
        self.frame_index = 0
        self.unit_operation = 0     # the asymmetric unit shown: its image under this operation
        self.locked_group: str | None = None
        self.electronic_group: str | None = None    # forced lower group, kept for export
        self.unique_atoms: list[Atom] = []
        self.image_of: list[tuple[int, int]] = []   # per atom: (unique index, operation index)
        self.reference: list[Atom] | None = None    # displacement mode: the fixed geometry
        self.reference_group: str | None = None     # its group, the one the irreps refer to
        self.irrep_lock = False                 # displacement mode: moves keep the irrep
        self.irrep_choice: dict[int, str | None] = {}   # reference orbit -> irrep
        self.constraints: list[tuple[int, ...]] = []    # kept measurements (atom indices)
        self.groups: list[tuple[int, ...]] = []         # atoms that move rigidly together
        self.fixed: list[int] = []                      # atoms that never move
        self._reference_result = None
        self.listeners = []                     # called with reanalysed: bool
        self.renumber_listeners = []            # called with a function: old indices -> new
        self._analysis = None
        self._bonds = None
        self._undo, self._redo = [], []

    # ------------------------------------------------------------------ undo
    _STATE = ('atoms', 'locked_group', 'unique_atoms', 'image_of', 'chosen_group',
              'frame_index', 'unit_operation', 'electronic_group', 'reference',
              'reference_group', 'irrep_lock', 'irrep_choice', 'constraints', 'groups', 'fixed')

    def _snapshot(self):
        return copy.deepcopy({name: getattr(self, name) for name in self._STATE})

    def push_undo(self):
        self._undo = self._undo[-self.UNDO_DEPTH + 1:] + [self._snapshot()]
        self._redo.clear()

    def undo(self):
        if self._undo:
            self._redo.append(self._snapshot())
            self._restore(self._undo.pop())

    def redo(self):
        if self._redo:
            self._undo.append(self._snapshot())
            self._restore(self._redo.pop())

    def _restore(self, state):
        for name, value in state.items():
            setattr(self, name, value)
        self._reference_result = None
        self.changed()

    def changed(self, reanalyse=True):
        """Tells the listeners; ``reanalyse=False`` during a drag keeps the old analysis."""
        self._bonds = None
        if reanalyse:
            self._analysis = None
        for listener in self.listeners:
            listener(reanalyse)

    # ----------------------------------------------------------- derived data
    @property
    def positions(self):
        return np.array([a.position for a in self.atoms], float).reshape(-1, 3)

    @property
    def displacing(self):
        return self.reference is not None

    def analysis(self):
        if self._analysis is None:
            if self.displacing:     # exact reference: any displacement lowers the group
                self._analysis = analyze(self.atoms, self.DISPLACEMENT_TOL, self.chosen_group,
                                         self.frame_index, unit_operation=self.unit_operation)
            elif self.locked_group:     # the unique atoms: the images under the identity
                self._analysis = analyze(
                    self.atoms, self.tol, locked_group=self.locked_group,
                    perms=self._image_perms(), unit_operation=self.unit_operation,
                    unique=[i for i, (_, g) in enumerate(self.image_of) if g == 0])
            else:
                self._analysis = analyze(self.atoms, self.tol, self.chosen_group,
                                         self.frame_index, unit_operation=self.unit_operation)
        return self._analysis

    def reference_analysis(self):
        """Returns the analysis of the reference geometry (displacement mode)."""
        if self._reference_result is None and self.displacing:
            self._reference_result = analyze(self.reference, self.DISPLACEMENT_TOL,
                                             self.reference_group)
        return self._reference_result

    def _symmetry(self):
        """Returns (centre, operations, perms) of the geometry being edited:
        the locked group, the reference group, or the detected description group."""
        result = self.reference_analysis() if self.displacing else self.analysis()
        if self.locked_group and not self.displacing:
            ops = pg.standard_operations(self.locked_group)
            return np.zeros(3), ops, result.perms
        if result.perms is None:
            return result.centre, np.eye(3)[None], np.arange(len(self.atoms))[None]
        return result.centre, result.operations, result.perms

    def bonds(self):
        """Returns the pairs (i, j) of bonded atoms (``chemistry.bonds``); ghosts have none."""
        return self._connections()[0]

    def weak_bonds(self):
        """Returns the hydrogen bonds and ion contacts;
        a shared proton's bonds are also in ``bonds``."""
        return self._connections()[1]

    def _connections(self):
        if self._bonds is None:
            real = [i for i, a in enumerate(self.atoms) if not a.ghost]
            elements = [self.atoms[i].element for i in real]
            x = self.positions[real] if real else np.zeros((0, 3))
            perms = None
            if self.locked_group and not self.displacing and real:
                now = np.full(len(self.atoms), -1)      # the atoms' numbers without the ghosts
                now[real] = np.arange(len(real))
                perms = now[self._image_perms()[:, real]]
            close = chemistry.near_pairs(elements, x, perms)
            pairs = chemistry.bonds(elements, x, close=close)
            weak = chemistry.weak_bonds(elements, x, pairs, close)
            self._bonds = tuple([(real[i], real[j]) for i, j in p] for p in (pairs, weak))
        return self._bonds

    def neighbours(self, i):
        return [b if a == i else a for a, b in self.bonds() if i in (a, b)]

    # ------------------------------------------------------------------ edits
    def set_atoms(self, atoms, locked_group=None, electronic_group=None, push=True):
        """Replaces the molecule.  With ``locked_group`` the atoms are the unique ones."""
        if push:
            self.push_undo()
        atoms = [copy.deepcopy(a) for a in atoms]
        self.reference, self.irrep_choice, self._reference_result = None, {}, None
        self._describe_in(None)
        self.constraints, self.groups, self.fixed = [], [], []
        self.electronic_group = electronic_group
        self.locked_group = locked_group
        if locked_group:
            self.unique_atoms = atoms
            self._expand()
        else:
            self.atoms = atoms
        self.changed()

    def _expand(self):
        ops = pg.standard_operations(self.locked_group)
        expanded = sym.expand([(a, a.position) for a in self.unique_atoms], ops)
        self.atoms = [atom.moved_to(q) for atom, q, _, _ in expanded]
        self.image_of = [(k, g) for _, _, k, g in expanded]

    def _image_perms(self):
        """Returns perms[h, i] = image of atom i under operation h of the locked group:
        atom i is image g of its unique atom, so it goes where image h g is."""
        ops = pg.standard_operations(self.locked_group)
        table = pg.multiplication_table(self.locked_group)
        unique, made_by = np.array(self.image_of, int).reshape(-1, 2).T
        positions = self.positions
        perms = np.empty((len(ops), len(unique)), int)
        for k in range(len(self.unique_atoms)):
            members = np.where(unique == k)[0]
            images = ops @ positions[members[0]]        # under every operation
            apart = np.linalg.norm(images[:, None] - positions[members], axis=2)
            atom = members[apart.argmin(1)]
            # the first image is made by an operation of its own, usually the identity
            inverse = int(np.where(table[:, made_by[members[0]]] == 0)[0][0])
            perms[:, members] = atom[table[table[:, made_by[members]], inverse]]
        return perms

    def _marks(self):
        """Returns what refers to atoms by index: (constraints, groups, fixed, image_of)."""
        return self.constraints, self.groups, self.fixed, self.image_of

    def _regenerate(self, marks=None):
        """Expands the changed unique atoms;
        constraints, groups and fixed atoms follow the images their operations generate.
        ``marks``: the _marks() to start from, by default the present ones."""
        images = (marks or self._marks())[3]
        self._expand()
        ops = pg.standard_operations(self.locked_group)
        self._renumber([ops[g] @ self.unique_atoms[k].position for k, g in images], marks)

    def _image_nearest(self, unique_index, position):
        """Returns the index of the image of a unique atom closest to ``position``."""
        images = [i for i, (k, _) in enumerate(self.image_of) if k == unique_index]
        return min(images, key=lambda i: np.linalg.norm(self.atoms[i].position - position),
                   default=None)

    def _snap(self, position):
        ops = pg.standard_operations(self.locked_group)
        position = np.asarray(position, float)
        if np.linalg.norm(position) < self.CENTRE_SNAP:
            return sym.fixed_projector(ops) @ position
        return sym.project_to_site(position, ops, self.SNAP)

    def add_atom(self, atom):
        """Adds an atom (in locked mode: its orbit).
        Returns the new atom's index, or None in displacement mode, which never creates atoms.
        Placed closer than SNAP to an atom with the same label, it merges into that one
        (whose index is returned)."""
        if self.displacing:
            return None
        position = self._snap(atom.position) if self.locked_group else atom.position
        twin = self._same_atom_near(atom.label, position)
        if twin is not None:
            return twin
        self.push_undo()
        if self.locked_group:
            self.unique_atoms.append(atom.moved_to(self._snap(atom.position)))
            self._expand()
            index = self._image_nearest(len(self.unique_atoms) - 1, atom.position)
        else:
            self.atoms.append(atom)
            index = len(self.atoms) - 1
        self.changed()
        return index

    def _same_atom_near(self, label, position, exclude=()):
        """Returns the index of the nearest atom with ``label`` closer than SNAP, or None."""
        best = None
        for i, a in enumerate(self.atoms):
            d = np.linalg.norm(a.position - position)
            if i not in exclude and a.label == label and d < self.SNAP and (
                    best is None or d < best[0]):
                best = (d, i)
        return None if best is None else best[1]

    def merge_moved(self, indices, selected=None):
        """Merges moved atoms after a drag, in free build mode:
        a moved atom closer than SNAP to another atom with the same label merges into it.
        Returns the indices of ``selected`` (default: all moved) afterwards,
        merged ones as their partner."""
        selected = indices if selected is None else selected
        if self.locked_group or self.displacing:
            return list(selected)
        moved = set(indices)
        merged = {}
        for i in indices:
            twin = self._same_atom_near(self.atoms[i].label, self.atoms[i].position, moved)
            if twin is not None:
                merged[i] = twin
        if not merged:
            return list(selected)
        self.delete(merged)          # one undo step after the drag's own
        keep = [k for k in range(len(self.atoms) + len(merged)) if k not in merged]
        new_index = {old: new for new, old in enumerate(keep)}
        return list(dict.fromkeys(new_index[merged.get(i, i)] for i in selected))

    def move_atom(self, i, position, live=False, on_element=False, in_irrep=None):
        """Moves atom i (in locked mode: its orbit; in displacement mode as the lock says).
        ``on_element`` keeps the atom on its symmetry plane, axis or point;
        ``in_irrep`` overrides the lock in displacement mode.
        Returns the atom's index afterwards, which changes when a locked orbit grows or shrinks."""
        position = np.asarray(position, float)
        if self.is_fixed(i):
            return i
        if on_element:
            position = self.keep_on_element(i, position)
        if self.displacing:
            self._displace(i, position, self.irrep_lock if in_irrep is None else in_irrep)
        elif self.locked_group:
            k, gi = self.image_of[i]
            g = pg.standard_operations(self.locked_group)[gi]
            self.unique_atoms[k].position = self._snap(g.T @ position)
            self._regenerate()
            i = self._image_nearest(k, position)
        else:
            self.atoms[i].position = position
        self.changed(reanalyse=not live)
        return i

    def keep_on_element(self, i, position):
        """Returns ``position`` projected onto the symmetry element atom i sits on
        (in displacement mode: its reference site)."""
        return self.element_constraint(i)(position)

    def element_constraint(self, i):
        """Returns the projection onto the plane, axis or point atom i sits on now
        (in displacement mode: its reference site), as a function of a position."""
        centre, ops, _ = self._symmetry()
        anchor = (self.reference if self.displacing else self.atoms)[i].position - centre
        projector = sym.fixed_projector(sym.stabiliser(ops, anchor, 10 * sym.MERGE_TOL))
        return lambda position: centre + projector @ (np.asarray(position, float) - centre)

    def grab(self, indices):
        """Starts moving atoms together; pass the result to move_grabbed."""
        locked = self.locked_group and not self.displacing
        free, held = [], []
        for i in indices:
            (held if self.is_fixed(i) else free).append(
                (i, self.atoms[i].position.copy(), self.image_of[i] if locked else None))
        return Grabbed(free, held, self._marks())

    def move_grabbed(self, grabbed, delta, live=False, in_irrep=None):
        """Shifts grabbed atoms rigidly by ``delta``.
        Locked, the images follow;
         displacing, the irrep lock or ``in_irrep`` restricts the shift.
        Returns the grabbed atoms' indices afterwards (locked orbits may grow or shrink)."""
        delta = np.asarray(delta, float)
        indices = [i for i, _, _ in grabbed.free]
        held = [i for i, _, _ in grabbed.held]
        if self.displacing:
            lock = self.irrep_lock if in_irrep is None else in_irrep
            orbit = self.reference_analysis().orbit
            moved = set()
            for i, start, _ in grabbed.free:
                if lock and orbit[i] in moved:
                    continue
                moved.add(orbit[i])
                self._displace(i, start + delta, lock)
        elif self.locked_group:
            ops = pg.standard_operations(self.locked_group)
            moved = {}
            for _, start, (k, gi) in grabbed.free:
                if k not in moved:
                    moved[k] = start + delta
                    self.unique_atoms[k].position = self._snap(ops[gi].T @ (start + delta))
            self._regenerate(grabbed.marks)
            indices = [self._image_nearest(k, start + delta)
                       for _, start, (k, _) in grabbed.free]
            held = [self._image_nearest(k, start) for _, start, (k, _) in grabbed.held]
        else:
            for i, start, _ in grabbed.free:
                self.atoms[i].position = start + delta
        self.changed(reanalyse=not live)
        return indices + held

    def snap_to_element(self, position, radius=0.35):
        """Returns a point on a symmetry element (centre, axis or plane), where an atom
        gets fewer images: the most symmetric element within ``radius`` Å,
        else the nearest one."""
        centre, ops, _ = self._symmetry()
        x = np.asarray(position, float) - centre
        if len(ops) > 1 and np.linalg.norm(x) < self.CENTRE_SNAP:
            return centre + sym.fixed_projector(ops) @ x
        candidates = []          # (dimension of the element, distance, point)
        for g in ops[1:]:
            projector = sym.fixed_projector(pg.powers(g))
            y = projector @ x
            candidates.append((round(float(np.trace(projector))), float(np.linalg.norm(x - y)), y))
        if not candidates:
            return centre + x
        near = [c for c in candidates if c[1] < radius]
        best = (min(near, key=lambda c: (c[0], c[1])) if near
                else min(candidates, key=lambda c: c[1]))
        return centre + best[2]

    def preview(self, position):
        """Returns where atoms would go if one were placed at ``position``:
        the orbit in locked mode, else the position itself."""
        if not self.locked_group or self.displacing:
            return [np.asarray(position, float)]
        ops = pg.standard_operations(self.locked_group)
        return [q for _, q, _, _ in sym.expand([(None, self._snap(position))], ops)]

    # ------------------------------------------------- where a bonded atom goes
    def _bonding_site(self, i):
        """Returns (centre, atom i as a placement.Site)."""
        centre, ops, perms = self._symmetry()
        x = self.positions - centre
        fixing = ops[perms[:, i] == i]

        def bonds_of(j, without=()):
            return np.array([pg.unit(x[k] - x[j]) for k in self.neighbours(j)
                             if k not in without]).reshape(-1, 3)
        partners = list(self.neighbours(i))
        second = bonds_of(partners[0], (i,)) if len(partners) == 1 else np.zeros((0, 3))
        return centre, placement.Site(self.atoms[i].element, sym.fixed_projector(fixing) @ x[i],
                                      bonds_of(i), second, ops, fixing)

    def bonded_position(self, i, element, choose, right, up, other_site=False):
        """Returns where a new ``element`` atom bonded to atom i goes: one bond length away,
        in one of the directions of ``placement.directions``.
        ``choose``: None for the ideal one closest to a sensible default, else a function
        direction -> cost, the lowest wins.
        ``other_site``: only where its orbit spans other irreps than that of atom i;
        None if there is no such place."""
        centre, site = self._bonding_site(i)
        bond = covalent_radius(site.element) + covalent_radius(element)
        default = placement.default_direction(site.neighbours, right, up)
        ways = placement.directions(site, bond, up, everywhere=other_site,
                                    between=choose is not None)
        if not other_site and not len(ways):
            ways = [default]
        for d in sorted(ways, key=choose or (lambda d: -(d @ default))):
            new = site.position + bond * d
            if not other_site or not placement.same_irreps(
                    site.position, self._snap(new) if self.locked_group else new,
                    site.operations):
                return centre + new
        return None

    def position_beyond(self, i, element, right, up):
        """Returns where a new ``element`` atom goes on the same kind of site as atom i,
        a bond length further out, so that both orbits span the same irreps.
        Returns None if there is no such place (an atom on a point)."""
        centre, site = self._bonding_site(i)
        others = [(a.element, a.position - centre) for a in self.atoms]
        new = placement.outwards(site, element, others,
                                 placement.default_direction(site.neighbours, right, up))
        if new is None or self.locked_group and not placement.same_irreps(
                site.position, self._snap(new), site.operations):
            return None
        return centre + new

    def set_labels(self, indices, element, isotope, ghost):
        """Turns atoms into another element, isotope or ghost, in place and in one undo step
        (in locked mode: their orbits).
        The atoms keep their positions and indices.
        Displacement mode, whose reference is fixed, changes nothing."""
        if self.displacing:
            return
        if self.locked_group:
            changing = [self.unique_atoms[k] for k in {self.image_of[i][0] for i in indices}]
        else:
            changing = [self.atoms[i] for i in indices]
        new = (element, isotope, ghost)
        if all((a.element, a.isotope, a.ghost) == new for a in changing):
            return
        self.push_undo()
        for atom in changing:
            atom.element, atom.isotope, atom.ghost = new
        if self.locked_group:
            self._expand()
        self.changed()

    def delete(self, indices):
        """Deletes atoms (in locked mode: their orbits)."""
        indices = set(indices)
        if not indices or self.displacing:
            return
        self.push_undo()
        before = self.positions
        if self.locked_group:
            orbits = {self.image_of[i][0] for i in indices}
            self.unique_atoms = [a for k, a in enumerate(self.unique_atoms) if k not in orbits]
            self._expand()
        else:
            self.atoms = [a for k, a in enumerate(self.atoms) if k not in indices]
        self._renumber(before)
        self.changed()

    def _renumber(self, targets, marks=None, reach=1e-2):
        """Renumbers the atoms after the atom list changed:
        old atom i is now the one closest to targets[i], or gone if none is within ``reach`` (Å).
        A constraint whose atoms went or merged is dropped;
         a group shrinks."""
        constraints, groups, fixed, _ = marks or self._marks()
        after = self.positions

        def now(i):
            if i >= len(targets) or not len(after):
                return None
            d = np.linalg.norm(after - targets[i], axis=1)
            return int(d.argmin()) if d.min() < reach else None

        def surviving(indices):
            return tuple(dict.fromkeys(j for j in map(now, indices) if j is not None))

        self.constraints = [new for c in constraints if len(new := surviving(c)) == len(c)]
        self.groups = [new for g in groups if len(new := surviving(g)) > 1]
        self.fixed = sorted(surviving(fixed))
        if marks is None:       # in a drag, move_grabbed returns the new indices instead
            for listener in self.renumber_listeners:
                listener(surviving)

    # --------------------------------------------------------------- symmetry
    def choose_group(self, name):
        """Describes the geometry in ``name`` (build mode):
        if the atoms fit it within the tolerance they are snapped into it
        (and stay locked if they were);
        else the geometry block is read in ``name`` (force_group).
        Returns how far the atoms moved (Å)."""
        if self.displacing:
            self._describe_in(name)
            self.changed()
            return 0.0
        if name == self.locked_group:
            return 0.0
        if not self.locked_group and name in self.analysis().group_choices:
            self._describe_in(name)
            self.changed()
            return 0.0
        if self.atoms:      # the atoms fit the group within the tolerance: snap them in
            fitted = self._fitted_into(name)
            if fitted is not None:
                result, positions = fitted
                moved = float(np.linalg.norm(positions - self.positions, axis=1).max())
                if self.locked_group or moved > 1e-9:
                    self.push_undo()
                    for atom, x in zip(self.atoms, positions):
                        atom.position = x
                    self._lock_into(result)
                else:
                    self._describe_in(name)
                self.changed()
                return moved
        return self.force_group(name)

    def force_group(self, name):
        """Reads the unique atoms of the current geometry block in group ``name``
        and locks it, as if the block's ``group`` line had been changed:
        each unique atom whose images come closer than SNAP is snapped onto the element,
        the orbits are expanded, and a unique atom closer than SNAP to an image of an
        earlier one (same label) is dropped.
        Returns the largest snapping distance (Å)."""
        uniques, positions = self._unique_atoms_in_frame()
        ops = pg.standard_operations(name)
        kept, images, moved = [], [], 0.0
        for atom in uniques:
            x = sym.project_to_site(atom.position, ops, self.SNAP)
            if any(a.label == atom.label and np.linalg.norm(x - q) < self.SNAP
                   for a, q in images):     # consolidate: closer than SNAP is one atom
                continue
            moved = max(moved, float(np.linalg.norm(x - atom.position)))
            kept.append(atom.moved_to(x))
            images += [(atom, q) for _, q, _, _ in sym.expand([(None, x)], ops)]
        self.push_undo()
        self.unique_atoms = kept
        self.locked_group = name
        self._describe_in(None)
        self._expand()
        self._renumber(positions, reach=self.SNAP)
        self.changed()
        return moved

    def _fitted_into(self, name):
        """Returns (analysis, positions): the atoms symmetrized into group ``name``
        if it fits them within the tolerance, else None."""
        centroid = self.positions.mean(0)
        centred = self.positions - centroid
        labels = [a.label for a in self.atoms]
        fit = sym.fit_group(centred, labels, name, self.tol)
        if fit is None:
            return None
        positions = centroid + sym.symmetrize(centred, *reversed(fit))
        result = analyze([a.moved_to(x) for a, x in zip(self.atoms, positions)], self.tol, name)
        if result.perms is None or result.description_group != name:
            return None
        return result, positions

    def _unique_atoms_in_frame(self):
        """Returns (unique atoms (copies), positions of all atoms) in the standard frame
        of the current group."""
        if self.locked_group and not self.displacing:
            return [copy.deepcopy(self.atoms[u]) for u in self.analysis().unique], self.positions
        if not self.atoms:
            return [], self.positions
        return self._in_frame_of(self.analysis())

    def _in_frame_of(self, result):
        """Returns _unique_atoms_in_frame for ``result``, an analysis of the present atoms."""
        coords = standard_coordinates(self.positions, result)
        return [self.atoms[u].moved_to(coords[u]) for u in result.unique], coords

    def _describe_in(self, name):
        """Chooses the description group (None: the highest),
        in its first frame and with its first asymmetric unit."""
        self.chosen_group, self.frame_index, self.unit_operation = name, 0, 0

    def next_frame(self):
        """Goes to the next orientation of the group's axes."""
        self.frame_index += 1
        self.unit_operation = 0
        self.changed()

    def units(self):
        """Returns the distinct asymmetric units as {atoms: operation that makes it from
        the first one}; every image of an atom is in one of them."""
        result = self.analysis()
        if result.perms is None or not self.atoms:
            return {frozenset(result.unique): 0}
        shown = self.unit_operation % len(result.perms)
        first = result.perms[shown].argsort()[result.unique]
        units = {}
        for g, image in enumerate(result.perms):
            units.setdefault(frozenset(image[first].tolist()), g)
        return units

    def next_unit(self):
        """Goes to the next asymmetric unit: other images of the unique atoms, same frame;
        after the last comes the first.
        Returns (number of the unit now shown, how many there are)."""
        units = self.units()
        k = (list(units).index(frozenset(self.analysis().unique)) + 1) % len(units)
        if len(units) > 1:
            self.unit_operation = list(units.values())[k]
            self.changed()
        return k + 1, len(units)

    def set_tolerance(self, tol):
        self.tol = tol
        self.changed()

    def lock(self, on):
        """Switches locked mode;
         locking needs a geometry that fits the group.
        In displacement mode the lock says whether moves keep the irrep."""
        if self.displacing:
            self.irrep_lock = bool(on)
            self.changed(reanalyse=False)
            return True
        if bool(on) == bool(self.locked_group):
            return True
        if on and not self.atoms:
            self.force_group('C1')
            return True
        if not on:
            self.push_undo()
            self.locked_group = None
            self._describe_in(None)
            self.changed()
            return True
        result = self.analysis()
        if result.perms is None:
            return False
        self.push_undo()
        self._lock_into(result)
        self.changed()
        return True

    def _lock_into(self, result):
        """Locks the group of ``result`` (an analysis of the current atoms)."""
        self.unique_atoms, coords = self._in_frame_of(result)
        self.locked_group = result.description_group
        self._describe_in(None)
        self._expand()
        self._renumber(coords, reach=self.SNAP)

    # ------------------------------------------------------ displacement mode
    def enter_displacement(self):
        """Fixes the current geometry (symmetrized) as the reference."""
        if self.displacing:
            return True
        result = self.analysis()
        if not self.atoms or result.perms is None:
            return False
        self.push_undo()
        exact = result.centre + sym.symmetrize(self.positions - result.centre,
                                               result.perms, result.operations)
        for atom, x in zip(self.atoms, exact):
            atom.position = x
        self.reference = copy.deepcopy(self.atoms)
        self.reference_group = result.description_group
        self.irrep_lock = bool(self.locked_group)
        self.irrep_choice = {}
        self._describe_in(None)
        self._reference_result = None
        self.changed()
        return True

    def leave_displacement(self):
        """Goes back to the reference geometry and build mode."""
        if not self.displacing:
            return
        self.push_undo()
        self.atoms = self.reference
        self.reference = None
        self._describe_in(None)
        self._reference_result = None
        self.changed()

    @property
    def displacement(self):
        """The (n, 3) displacement from the reference (displacement mode)."""
        return self.positions - np.array([a.position for a in self.reference])

    def orbit_members(self, k):
        return np.where(self.reference_analysis().orbit == k)[0]

    def orbit_irrep_labels(self, k):
        """Returns the irreps the displacements of reference orbit k contain."""
        result = self.reference_analysis()
        return disp.irrep_labels(result.description_group, result.operations,
                                         result.perms, self.orbit_members(k))

    def chosen_irrep(self, k):
        """Returns the irrep reference orbit k moves in with the lock on (None: it cannot)."""
        if k not in self.irrep_choice:
            labels = self.orbit_irrep_labels(k)
            symmetric = disp.totally_symmetric(
                self.reference_analysis().description_group)
            return symmetric if symmetric in labels else None
        return self.irrep_choice[k]

    def _orbit_basis(self, k, label):
        result = self.reference_analysis()
        return disp.basis(result.description_group, result.operations, result.perms,
                                  self.orbit_members(k), label)

    def set_irrep(self, k, label):
        """Chooses the irrep of reference orbit k; its displacement is projected into it."""
        self.push_undo()
        self.irrep_choice[k] = label
        members = self.orbit_members(k)
        basis = self._orbit_basis(k, label)
        d = self.displacement
        projected = (basis @ (basis.T @ d[members].ravel())).reshape(-1, 3)
        for atom, ref, step in zip(members, (self.reference[m] for m in members), projected):
            self.atoms[atom].position = ref.position + step
        self.changed()

    def _displace(self, i, position, in_irrep):
        reference = self.reference[i].position
        if not in_irrep:
            self.atoms[i].position = position
            return
        k = int(self.reference_analysis().orbit[i])
        members = self.orbit_members(k)
        label = self.chosen_irrep(k)
        if label is None:
            return
        basis = self._orbit_basis(k, label)
        row = int(np.where(members == i)[0][0])
        steps = disp.follow(basis, row, position - reference).reshape(-1, 3)
        for m, step in zip(members, steps):
            self.atoms[m].position = self.reference[m].position + step

    def scan_files(self):
        """Returns the reference and the displacement in the highest group they share:
        (group, labels, reference coordinates, displacement),
        in that group's standard frame, with each orbit's unique atom first."""
        result = self.reference_analysis()
        d = self.displacement
        keep = disp.common_operations(result.operations, result.perms, d)
        ops, perms = result.operations[keep], result.perms[keep]
        group = pg.name_group(ops)
        frames = pg.find_frames(ops, group, first=True) if len(ops) > 1 else []
        frame = frames[0] if frames else np.eye(3)
        order = []
        for i in range(len(self.atoms)):
            if i not in order:
                order += [int(j) for j in dict.fromkeys(perms[:, i])]
        reference = (np.array([a.position for a in self.reference]) - result.centre) @ frame.T
        return (group, [self.atoms[i].label for i in order], reference[order],
                (d @ frame.T)[order])

    # ------------------------------------------------------------------ groups
    def group_atoms(self, indices):
        """Makes ``indices`` one rigid group (they leave other groups)."""
        members = tuple(sorted({int(i) for i in indices}))
        if len(members) < 2:
            return False
        self.push_undo()
        self.groups = [g for g in ([tuple(i for i in g if i not in members)
                                    for g in self.groups]) if len(g) > 1] + [members]
        self.changed(reanalyse=False)
        return True

    def ungroup(self, indices):
        """Dissolves every group that holds one of ``indices``."""
        hit = set(indices)
        if not any(hit & set(g) for g in self.groups):
            return False
        self.push_undo()
        self.groups = [g for g in self.groups if not hit & set(g)]
        self.changed(reanalyse=False)
        return True

    def with_groups(self, indices):
        """Returns ``indices`` plus the other members of their groups, in order."""
        out = list(dict.fromkeys(int(i) for i in indices))
        for g in self.groups:
            if set(g) & set(out):
                out += [i for i in g if i not in out and i < len(self.atoms)]
        return out

    # ------------------------------------------------------------------- fixed
    def fix_atoms(self, indices, on=True):
        """Fixes atoms for good (with their orbits): no drag, set value or relax moves them.
        ``on=False`` frees the fixed atoms in their orbits."""
        changed = set(int(i) for i in indices)
        if not on:
            orbit = self.analysis().orbit
            if orbit is not None and len(orbit) == len(self.atoms):
                orbits = {orbit[i] for i in changed}
                changed |= {j for j in self.fixed if j < len(orbit) and orbit[j] in orbits}
        fixed = (set(self.fixed) | changed) if on else (set(self.fixed) - changed)
        if fixed == set(self.fixed):
            return False
        self.push_undo()
        self.fixed = sorted(fixed)
        self.changed(reanalyse=False)
        return True

    def is_fixed(self, i):
        return i in self.all_fixed()

    def all_fixed(self):
        """Returns the fixed atoms; locked, with their images (an orbit moves as one)."""
        if not self.fixed or not self.locked_group or self.displacing:
            return set(self.fixed)
        orbits = {self.image_of[j][0] for j in self.fixed}
        return {i for i, (k, _) in enumerate(self.image_of) if k in orbits}

    # ------------------------------------------------------------------ relax
    def relax(self):
        """Pseudo-optimises with the rules of thumb in ``chemistry``.
        Only totally symmetric displacements are allowed, so the group stays.
        Kept constraints and distances inside groups are held stiffly,
        fixed atoms (locked: with their images) exactly.
        Returns the largest distance an atom moved (Å)."""
        result = self.analysis()
        if result.perms is None or not self.atoms:
            return 0.0
        x = self.positions
        ghosts = [i for i, a in enumerate(self.atoms) if a.ghost]
        targets, contacts, h_bonds = chemistry.relax_targets(
            [a.element for a in self.atoms], x, ghosts)
        kept = [internals.Internal(c) for c in self.constraints if max(c) < len(self.atoms)]
        for g in self.groups:
            kept += [internals.Internal((i, j)) for k, i in enumerate(g) for j in g[k + 1:]
                     if max(i, j) < len(self.atoms)]
        targets += [internals.Target(q, q.value(x), exact=True) for q in kept]
        if not targets and not len(contacts.pairs):
            return 0.0
        held = {result.orbit[i] for i in self.fixed if i < len(self.atoms)}
        free = sorted(set(result.orbit) - held)
        basis = internals.symmetric_basis(result.operations, result.perms, result.orbit, free)
        if self.locked_group and not self.displacing:       # exactly symmetric
            targets, contacts = internals.one_per_orbit(targets, contacts, result.perms,
                                                        result.orbit)
        # whole molecules turn to form hydrogen bonds, and in a cluster their targets
        # contradict each other: short steps, and none for little gain
        limits = {'gain': 0.01, 'longest': 0.2} if h_bonds else {}
        solution = internals.solve(x, basis, targets, contacts, settled=self.RELAXED / 10,
                                   **limits)
        moved = float(np.linalg.norm(solution.positions - x, axis=1).max())
        if moved < self.RELAXED:
            return 0.0
        self.push_undo()
        self._set_positions(solution.positions)
        self.changed()
        return moved

    # ------------------------------------------------------------------ sites
    def free_parameters(self, i):
        """Returns [(name, vector, value)] of atom i's free coordinates (locked build
        mode, standard frame;
         see symmetry.free_parameters), else None."""
        if not self.locked_group or self.displacing:
            return None
        x = self.atoms[i].position
        return [(n, v, float(v @ x)) for n, v in sym.free_parameters(self.locked_group, x)]

    def set_free_parameter(self, i, name, value):
        """Sets atom i's free coordinate ``name``: the orbit moves, the site and
        the other coordinates stay.
        Returns atom i's index afterwards."""
        params = {n: (v, old) for n, v, old in self.free_parameters(i) or []}
        if name not in params:
            raise ValueError(f'{name} is not free for atom {i + 1}')
        v, old = params[name]
        self.push_undo()
        return self.move_atom(i, self.atoms[i].position + (value - old) * v)

    def site_choices(self, i):
        """Returns the kinds of site atom i's orbit can take in locked build mode
        (symmetry.Site), else []."""
        if not self.locked_group or self.displacing:
            return []
        k = self.image_of[i][0]
        return sym.site_choices(self.locked_group, self.unique_atoms[k].position)

    def set_site(self, i, site):
        """Moves atom i's orbit to ``site`` (one of site_choices(i));
         its images
        appear or merge.
        Returns the atom's index afterwards."""
        k = self.image_of[i][0]
        self.push_undo()
        self.unique_atoms[k].position = np.array(site.position, float)
        self._regenerate()
        self.changed()
        return self._image_nearest(k, site.position)

    # ------------------------------------------------------------ measurements
    def measurement(self, indices):
        """Returns the distance, angle or dihedral of 2, 3 or 4 atoms (in selection order),
        as (Internal, value in Å or degrees), or None."""
        if len(indices) not in internals.KINDS or len(set(indices)) != len(indices):
            return None
        coordinate = internals.Internal(tuple(int(i) for i in indices))
        return coordinate, coordinate.to_display(coordinate.value(self.positions))

    def set_measurement(self, indices, value):
        """Sets the measurement of ``indices`` to ``value`` (Å or degrees) once.
        Lock on (build: locked; displacing: irrep lock): the last atom moves
        with its orbit along the totally symmetric displacements, so the group stays,
        and the closest reachable value is taken.
        Lock off: only the last atom moves;
         the group drops as far as needed.
        Atoms grouped with the last one move along rigidly.
        Returns None, or a note for the status bar."""
        coordinate, _ = self.measurement(indices)
        target = internals.Target(coordinate, coordinate.from_display(value))
        result = self.analysis()
        last = coordinate.atoms[-1]
        movers = self.with_groups([last])
        if any(self.is_fixed(i) for i in movers):
            return f'{self.atoms[last].label}{last + 1} is fixed: select a free atom last'
        if set(coordinate.atoms) <= set(movers):
            return 'these atoms are in one group, which moves as one: ungroup them first'
        rigid = [internals.Target(q, q.value(self.positions), exact=True)
                 for q in map(internals.Internal, combinations(movers, 2))]
        lock = self.irrep_lock if self.displacing else bool(self.locked_group)
        if lock and result.perms is not None:
            group = result.description_group
            basis = internals.symmetric_basis(result.operations, result.perms,
                                              result.orbit,
                                              sorted({result.orbit[i] for i in movers}))
        else:
            group = None
            basis = np.eye(3 * len(self.atoms))[:, [3 * i + k for i in movers for k in range(3)]]
        solution = internals.solve(self.positions, basis, [target, *rigid])
        if np.allclose(solution.positions, self.positions, rtol=0, atol=1e-12):
            if solution.converged:
                return None
            return (f'the {coordinate.kind} cannot change while {self.atoms[last].label}'
                    f' keeps {group} (select another atom last, or unlock)')
        self.push_undo()
        self._set_positions(solution.positions)
        self.changed()
        if solution.converged:
            return None
        reached = coordinate.to_display(coordinate.value(solution.positions))
        unit = coordinate.unit
        return f'{value:g} {unit} breaks {group}: closest {reached:.4f} {unit}'

    # ------------------------------------------------------------- constraints
    def add_constraint(self, indices):
        """Keeps the measurement of ``indices`` in the constraint list."""
        if self.measurement(indices) is None:
            return False
        atoms = tuple(int(i) for i in indices)
        if atoms not in self.constraints and atoms[::-1] not in self.constraints:
            self.push_undo()
            self.constraints.append(atoms)
            self.changed(reanalyse=False)
        return True

    def remove_constraint(self, k):
        self.push_undo()
        del self.constraints[k]
        self.changed(reanalyse=False)

    def valid_constraints(self):
        """Returns [(index in the list, Internal, value)] of the constraints whose atoms exist."""
        out = []
        for k, atoms in enumerate(self.constraints):
            if max(atoms) < len(self.atoms):
                coordinate, value = self.measurement(atoms)
                out.append((k, coordinate, value))
        return out

    def _set_positions(self, positions):
        """Sets new positions for all atoms; in locked mode they must keep the group."""
        if self.locked_group and not self.displacing:
            ops = pg.standard_operations(self.locked_group)
            for i, (k, gi) in enumerate(self.image_of):
                self.unique_atoms[k].position = ops[gi].T @ positions[i]
            self._regenerate()
        else:
            for atom, x in zip(self.atoms, positions):
                atom.position = np.array(x, float)

    # ----------------------------------------------------------------- export
    def unique_atom_block(self):
        """Returns (description group, [(label, position)]) in the group's standard frame."""
        atoms, _ = self._unique_atoms_in_frame()
        locked = not self.displacing and self.locked_group
        return (locked or self.analysis().description_group,
                [(a.label, a.position) for a in atoms])
