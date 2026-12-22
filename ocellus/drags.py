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
        """The cursor is at (x, y)."""

    def release(self, x, y, dragged, modifiers):
        """The button is up; ``dragged`` is False for a click."""

    def _step(self, x, y):
        """Pixels since the last call."""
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
    """Turn about the view axis by the angle the cursor sweeps around the centre."""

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
    """Place an atom; ``start``: the atom it is bonded to, or None."""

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
        position = canvas.placement(self.start, x, y, dragged, modifiers)
        index = canvas.molecule.add_atom(canvas.brush.moved_to(position))
        if index is not None:
            canvas.set_selection([index])


class MoveAtoms(Drag):
    """Move the selection, led by the atom under the cursor.  Ctrl keeps that
    atom on its symmetry element; Alt keeps the orbit in its irrep (displacing)."""
    edits = True

    def __init__(self, canvas, x, y, leader):
        super().__init__(canvas, x, y)
        molecule = canvas.molecule
        self.start = molecule.atoms[leader].position.copy()
        self.depth = canvas.depth_of(self.start)
        self.constraint = molecule.element_constraint(leader)
        self.grabbed = molecule.grab([leader] + [i for i in canvas.selection if i != leader])

    def move(self, x, y, modifiers):
        target = self.canvas.unproject(x, y, self.depth)
        if modifiers & Qt.ControlModifier:
            target = self.constraint(target)
        self.canvas.selection = self.canvas.molecule.move_grabbed(
            self.grabbed, target - self.start, live=True,
            in_irrep=True if modifiers & Qt.AltModifier else None)

    def release(self, x, y, dragged, modifiers):
        if dragged:
            canvas = self.canvas
            canvas.selection = canvas.molecule.merge_moved(canvas.selection)
            canvas.molecule.changed()
            canvas.selectionChanged.emit(canvas.selection)


class MoveAlongAxis(Drag):
    """Move the selection by an arrow of the atom ``arrows_on``, along x, y or z."""
    edits = True

    def __init__(self, canvas, x, y, axis):
        super().__init__(canvas, x, y)
        leader = canvas.arrows_on
        self.axis = np.eye(3)[axis]
        self.start = canvas.molecule.atoms[leader].position.copy()
        self.grabbed = canvas.molecule.grab([leader]
                                            + [i for i in canvas.selection if i != leader])

    def move(self, x, y, modifiers):
        canvas = self.canvas
        (origin, tip), _ = canvas.project(np.array([self.start, self.start + self.axis]))
        per_angstrom = tip - origin             # px
        distance = ((np.array([x, y]) - self.press) @ per_angstrom
                    / max(per_angstrom @ per_angstrom, 1e-9))
        moved = canvas.molecule.move_grabbed(self.grabbed, distance * self.axis, live=True)
        canvas.selection, canvas.arrows_on = moved, moved[0]

    def release(self, x, y, dragged, modifiers):
        if dragged:
            self.canvas.molecule.changed()
            self.canvas.selectionChanged.emit(self.canvas.selection)
