"""What dragging the mouse over the canvas does: one class per kind of drag.

The canvas creates a Drag when a button is pressed, passes it every cursor
position, and ends it with the release.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt

from . import pointgroups as pg


class Drag:
    """A drag that does nothing; the others override what they need."""
    edits = False       # changes the molecule: one undo step, and a click does nothing

    def __init__(self, canvas, x, y):
        self.canvas = canvas
        self.press = self.last = np.array([x, y], float)

    def move(self, x, y, modifiers):
        """Handles the cursor at (x, y)."""

    def release(self, x, y, dragged, modifiers):
        """Ends the drag when the button is up; ``dragged`` is False for a click."""

    def _step(self, x, y):
        """Returns the pixels moved since the last call."""
        before, self.last = self.last, np.array([x, y], float)
        return self.last - before


class Pan(Drag):
    def move(self, x, y, modifiers):
        self.canvas.pan += self._step(x, y)


class Rotate(Drag):
    def move(self, x, y, modifiers):
        dx, dy = 0.01 * self._step(x, y)
        self.canvas.view_rotation = (pg.rotation(pg.Y_AXIS, dx) @ pg.rotation(pg.X_AXIS, dy)
                                     @ self.canvas.view_rotation)


class TurnInPlane(Drag):
    """A drag that turns about the view axis by the angle the cursor sweeps around the centre."""

    def move(self, x, y, modifiers):
        canvas = self.canvas
        centre = np.array([canvas.width() / 2, canvas.height() / 2]) + canvas.pan
        before = self.last - centre
        self._step(x, y)
        after = self.last - centre
        turn = np.arctan2(-after[1], after[0]) - np.arctan2(-before[1], before[0])
        canvas.view_rotation = pg.rotation(pg.Z_AXIS, turn) @ canvas.view_rotation


class SelectRectangle(Drag):
    def __init__(self, canvas, x, y, add):
        super().__init__(canvas, x, y)
        self.add = add          # to the present selection

    def move(self, x, y, modifiers):
        self.canvas.selection_rectangle = (self.press, (x, y))

    def release(self, x, y, dragged, modifiers):
        inside = self.canvas.atoms_in_rectangle(self.press, (x, y)) if dragged else []
        self.canvas.set_selection([*(self.canvas.selection if self.add else []), *inside])


class DrawAtom(Drag):
    """A drag that places an atom; ``start``: the atom it is bonded to, or None."""

    def __init__(self, canvas, x, y, start):
        super().__init__(canvas, x, y)
        self.start = start

    def move(self, x, y, modifiers):
        if self.start is not None:
            canvas = self.canvas
            (start,), _ = canvas.project(canvas.molecule.atoms[self.start].position)
            canvas.rubber_band = (start, (x, y))
            canvas.update_preview(x, y, modifiers)

    def release(self, x, y, dragged, modifiers):
        canvas = self.canvas
        if canvas.molecule.displacing:          # never creates atoms
            return
        position = canvas.placement(self.start, x, y, dragged, modifiers)
        if position is None:
            canvas.noteRaised.emit('no free place with the same irreps: the atom sits on a point'
                                   if modifiers & Qt.ControlModifier else
                                   'no place with other irreps within a bond length')
            return
        index = canvas.molecule.add_atom(canvas.brush.moved_to(position))
        if index is not None:
            canvas.set_selection([index])


class MoveSelection(Drag):
    """A drag that moves the selection and the groups it belongs to, led by one atom."""
    edits = True

    def __init__(self, canvas, x, y, leader):
        super().__init__(canvas, x, y)
        self.start = canvas.molecule.atoms[leader].position.copy()
        atoms = canvas.molecule.with_groups([leader, *canvas.selection])
        self.grabbed = canvas.molecule.grab(atoms)
        order = [i for i, *_ in (*self.grabbed.free, *self.grabbed.held)]
        self.selected = [order.index(i) for i in canvas.selection]      # places in ``moved``
        self.leader = order.index(leader)
        self.moved = order

    def shift(self, delta, in_irrep=None):
        molecule = self.canvas.molecule
        self.moved = molecule.move_grabbed(self.grabbed, delta, live=True, in_irrep=in_irrep)
        self.canvas.selection = list(dict.fromkeys(self.moved[k] for k in self.selected))

    def release(self, x, y, dragged, modifiers):
        if dragged:
            canvas = self.canvas
            canvas.selection = canvas.molecule.merge_moved(self.moved, canvas.selection)
            canvas.molecule.changed()
            canvas.selectionChanged.emit(canvas.selection)


class MoveAtoms(MoveSelection):
    """A drag that follows the cursor.
    Ctrl keeps the atom under it on its symmetry element;
    Alt keeps the orbit in its irrep (displacing)."""

    def __init__(self, canvas, x, y, leader):
        super().__init__(canvas, x, y, leader)
        self.depth = canvas.depth_of(self.start)
        self.constraint = canvas.molecule.element_constraint(leader)

    def move(self, x, y, modifiers):
        target = self.canvas.unproject(x, y, self.depth)
        if modifiers & Qt.ControlModifier:
            target = self.constraint(target)
        self.shift(target - self.start, in_irrep=True if modifiers & Qt.AltModifier else None)


class MoveAlongAxis(MoveSelection):
    """A drag that follows an arrow of the atom ``arrows_on``, along x, y or z."""

    def __init__(self, canvas, x, y, axis):
        super().__init__(canvas, x, y, canvas.arrows_on)
        self.axis = np.eye(3)[axis]

    def move(self, x, y, modifiers):
        canvas = self.canvas
        (origin, tip), _ = canvas.project(np.array([self.start, self.start + self.axis]))
        per_angstrom = tip - origin             # px
        distance = ((np.array([x, y]) - self.press) @ per_angstrom
                    / max(per_angstrom @ per_angstrom, 1e-9))
        self.shift(distance * self.axis)
        canvas.arrows_on = self.moved[self.leader]
