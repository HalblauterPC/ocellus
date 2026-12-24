"""3D view of the molecule, drawn with QPainter in a flat paper style.

Everything drawn is a primitive (depth, layer, draw function);
primitives are painted back to front, so atoms, bonds, planes and axes overlap correctly.
At equal depth the higher layer is on top.
"""
from __future__ import annotations

from math import cos, pi, sin

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from . import drags
from . import pointgroups as pg
from .elements import Atom, ball_radius, colors, covalent_radius
from .shapes import (
    SEAM_OVERLAP,
    ball_colors,
    draw_arrow,
    paper_pixmap,
    point,
    qt_polygons,
    stick_polygons,
)
from .theme import LIGHT
from .viewcube import ViewCube, draw_triad

# layers: what is on top at equal depth
PLANES, AXES, STICKS, BALLS, MARKERS, ARROWS = range(6)

# ' · ' separates commands; a line after '\n' starts at the left edge of the one above
HINTS = {
    'rotate': 'drag: rotate · ctrl-drag: turn in the screen plane · shift/middle-drag: pan'
              ' · wheel: zoom'
              ' · right click on an atom: arrows, group, fix',
    'move': 'click: select · drag: move the selection · drag on empty space: select in a'
            ' rectangle (shift: add) · element box: replace the selected atoms'
            ' · ctrl: stay on the plane or axis'
            ' · right click on an atom: arrows, group, fix',
    'draw': 'click empty: place atom (ctrl: onto a plane or axis)'
            ' · click atom: add bonded atom, the cursor picks the direction'
            '\nctrl: force same irrep - alt: force different irreps'
            ' · drag from atom: aim freely (ctrl: onto a plane or axis)',
    'erase': 'click atom: delete (locked: deletes the whole orbit)',
}
DISPLACEMENT_HINT = ('displacing · drag: move · lock or alt: the orbit moves in its irrep'
                     ' · ctrl: stay on its plane or axis')
CURSORS = {'rotate': Qt.ArrowCursor, 'move': Qt.PointingHandCursor,
           'draw': Qt.CrossCursor, 'erase': Qt.PointingHandCursor}
BOND_HALF_WIDTH = 0.105     # Å
DOT_RADIUS, DOT_SPACING = 0.07, 0.24    # Å, of the dotted hydrogen bonds
# × the ball radius: the draw tool picks the direction itself inside DEFAULT_ZONE,
# and the bond lies in the screen plane from RIM on
DEFAULT_ZONE, RIM = 0.25, 0.75
CLICK_RADIUS = 4            # px: a press that moves less is a click


class Canvas(QWidget):
    selectionChanged = Signal(list)
    noteRaised = Signal(str)                    # for the status bar
    atomMenuRequested = Signal(int, QPointF)    # right click on an atom: (atom, global position)

    def __init__(self, molecule, parent=None):
        super().__init__(parent)
        self.molecule = molecule
        molecule.listeners.append(self._forget_missing_atoms)
        molecule.renumber_listeners.append(self._follow_atoms)
        self.view_rotation = pg.rotation((1, 0, 0), -1.15) @ pg.rotation((0, 0, 1), -0.45)
        self.zoom = 70.0                    # pixels per Å
        self.pan = np.zeros(2)              # pixels
        self.view_centre = np.zeros(3)      # Å
        self.tool = 'rotate'
        self.brush = Atom('C')              # what the draw tool places
        # images: 'faded' (mixed with the paper), 'translucent', 'same' (as the unique
        # atoms), or 'hidden' (the asymmetric unit only)
        self.show = dict(planes=False, axes=False, inversion=False, numbers=False,
                         images='faded', hints=True)
        self.selection: list[int] = []
        self.figure = False                 # drawing a figure , not the screen
        self.arrows_on = None               # atom carrying the x, y, z arrows (right-click menu)
        self.hover = None
        self._drag = None                   # the drags.Drag while a button is down
        self._dragging = False              # the cursor has left the click radius
        self.rubber_band = None
        self.selection_rectangle = None    # move tool: drag on empty space
        self._preview = []                  # draw tool: where the atoms would go
        self._orbit_mates = set()
        self._pinned = set()               # fixed atoms and their images
        self.cube = ViewCube(self)
        self._turning = None                # timer of a view turn
        self.ui_scale = 1.0                 # text size (Ctrl +/-)
        self.set_theme(LIGHT)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(420, 420)

    def set_theme(self, theme):
        self.theme = theme
        self._paper = paper_pixmap(theme.paper, theme.grain)
        self.update()

    # ------------------------------------------------------------ projection
    def fit(self):
        p = self.molecule.positions
        if len(p):
            self.view_centre = p.mean(0)
            radius = np.linalg.norm(p - self.view_centre, axis=1).max() + 1.6
        else:
            self.view_centre, radius = np.zeros(3), 3.0
        self.zoom = 0.42 * min(self.width(), self.height()) / radius
        self.pan[:] = 0
        self.update()

    def project(self, positions):
        """Returns the screen coordinates (n, 2) and depths (n,), larger depth = nearer."""
        q = (np.asarray(positions, float).reshape(-1, 3) - self.view_centre) @ self.view_rotation.T
        sx = self.width() / 2 + self.pan[0] + q[:, 0] * self.zoom
        sy = self.height() / 2 + self.pan[1] - q[:, 1] * self.zoom
        return np.stack([sx, sy], 1), q[:, 2]

    def unproject(self, x, y, depth=0.0):
        q = np.array([(x - self.width() / 2 - self.pan[0]) / self.zoom,
                      -(y - self.height() / 2 - self.pan[1]) / self.zoom, depth])
        return self.view_centre + self.view_rotation.T @ q

    def depth_of(self, position):
        return float(((np.asarray(position) - self.view_centre) @ self.view_rotation.T)[2])

    def atom_at(self, x, y):
        """Returns the nearest atom under the screen point, or None."""
        atoms = self.molecule.atoms
        if not atoms:
            return None
        screen, depth = self.project(self.molecule.positions)
        radius = np.array([ball_radius(a.element) for a in atoms]) * self.zoom
        hits = np.where(np.hypot(screen[:, 0] - x, screen[:, 1] - y) <= radius + 2)[0]
        hits = np.setdiff1d(hits, list(self.hidden_atoms()))
        return int(hits[np.argmax(depth[hits])]) if len(hits) else None

    def hidden_atoms(self):
        """Returns the symmetry images, when only the asymmetric unit is shown."""
        if self.show['images'] != 'hidden' or not self.molecule.atoms:
            return set()
        try:
            result = self.molecule.analysis()
        except Exception:        # a half-edited molecule shows everything
            return set()
        if result.perms is None or len(result.orbit) != len(self.molecule.atoms):
            return set()
        return set(range(len(self.molecule.atoms))) - set(result.unique)

    # -------------------------------------------------------------- painting
    def paintEvent(self, event):
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.fillRect(self.rect(), QBrush(self._paper))
            self.draw_scene(painter)
        finally:        # after an error too: Qt crashes at exit on an open painter
            painter.end()

    def draw_scene(self, painter):
        """Draws everything on the paper.
        As a figure (``self.figure``) only the molecule, its symmetry elements
        and displacements: no selection, hover, preview, measurements, arrows,
        hints, triad or cube."""
        try:
            result = self.molecule.analysis()
        except Exception:        # a half-edited molecule must still draw
            result = None
        if result is not None and self.molecule.atoms and (
                result.orbit is None or len(result.orbit) != len(self.molecule.atoms)):
            result = None
        primitives = self._atom_and_bond_primitives(result)
        if not self.figure:
            primitives += self._preview_primitives()
        if result is not None and result.operations is not None and len(result.operations) > 1:
            primitives += self._symmetry_primitives(result)
        for _, _, draw in sorted(primitives, key=lambda t: (t[0], t[1])):
            draw(painter)
        if self.figure:
            return
        if self.rubber_band is not None:
            painter.setPen(QPen(QColor(self.theme.accent), 2, Qt.DashLine))
            painter.drawLine(point(self.rubber_band[0]), point(self.rubber_band[1]))
        if self.selection_rectangle is not None:
            fill = QColor(self.theme.accent)
            fill.setAlpha(28)
            painter.setPen(QPen(QColor(self.theme.accent), 1.2, Qt.DashLine))
            painter.setBrush(fill)
            (x0, y0), (x1, y1) = self.selection_rectangle
            painter.drawRoundedRect(QRectF(min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0)),
                                    3, 3)
        self._draw_measurement(painter)
        self._draw_arrows(painter)
        self._draw_hint(painter)
        draw_triad(self, painter)
        self.cube.draw(painter)

    # ----------------------------------------------------------------- figure
    def _draw_measurement(self, painter):
        """Draws the selection's measurement (2-4 atoms) and the kept constraints:
        a dashed chain in atom order and the value next to it."""
        shown = []
        measured = self.molecule.measurement(self.selection)
        if measured is not None:
            shown.append((*measured, self.theme.accent))
        selected = measured[0].atoms if measured is not None else None
        for _, coordinate, value in self.molecule.valid_constraints():
            if coordinate.atoms != selected:
                shown.append((coordinate, value, self.theme.muted))
        for coordinate, value, color in shown:
            self._draw_one_measurement(painter, coordinate, value, QColor(color))

    def _draw_one_measurement(self, painter, coordinate, value, color):
        screen, _ = self.project(self.molecule.positions[list(coordinate.atoms)])
        painter.setPen(QPen(color, 1.3 * self.ui_scale, Qt.DashLine))
        for a, b in zip(screen[:-1], screen[1:]):
            painter.drawLine(point(a), point(b))
        # the label sits at the bond's middle, the angle's vertex, the dihedral's axis
        middle = {2: screen.mean(0), 3: screen[1], 4: screen[1:3].mean(0)}[len(screen)]
        text = f'{value:.3f} Å' if coordinate.kind == 'distance' else f'{value:.1f}°'
        font = QFont('DejaVu Sans', round(10 * self.ui_scale))
        font.setBold(True)
        painter.setFont(font)
        box = painter.fontMetrics().boundingRect(text).adjusted(-5, -2, 5, 2)
        box.moveCenter(point(middle + np.array([0, -16 * self.ui_scale])).toPoint())
        paper = QColor(*self.theme.paper)
        paper.setAlpha(220)
        painter.setPen(Qt.NoPen)
        painter.setBrush(paper)
        painter.drawRoundedRect(QRectF(box), 4, 4)
        painter.setPen(color)
        painter.drawText(QRectF(box), Qt.AlignCenter, text)

    # ----------------------------------------------------- x, y, z arrows
    ARROW_COLORS = ('#c4473a', '#4f9a4f', '#3f6fd0')    # x, y, z
    ARROW_REACH = 0.9                                    # Å beyond the ball

    def show_arrows(self, atom):
        """Puts the x, y, z arrows on ``atom`` (None removes them);
        dragging an arrow moves the selection along that axis."""
        self.arrows_on = atom
        if atom is not None and atom not in self.selection:
            self.set_selection([atom])
        self.update()

    def _arrow_ends(self):
        """Returns (screen start, [screen tip per axis]) of the arrows, or None."""
        i = self.arrows_on
        if i is None or i >= len(self.molecule.atoms):
            return None
        atom = self.molecule.atoms[i]
        reach = ball_radius(atom.element) + self.ARROW_REACH
        points = atom.position + np.vstack([np.zeros(3), reach * np.eye(3)])
        screen, _ = self.project(points)
        return screen[0], screen[1:]

    def _draw_arrows(self, painter):
        ends = self._arrow_ends()
        if ends is None:
            return
        start, tips = ends
        painter.setFont(QFont('DejaVu Serif', round(10 * self.ui_scale), italic=True))
        for k, tip in enumerate(tips):
            v = tip - start
            if np.linalg.norm(v) < 4:          # pointing at the viewer: no arrow
                continue
            u = v / np.linalg.norm(v)
            color, head = QColor(self.ARROW_COLORS[k]), 8 * self.ui_scale
            draw_arrow(painter, start, tip + u * head, color, 2.2 * self.ui_scale, head)
            painter.setPen(color)
            label = tip + u * (head + 8 * self.ui_scale)
            painter.drawText(QRectF(label[0] - 8, label[1] - 8, 16, 16), Qt.AlignCenter,
                             'xyz'[k])

    def arrow_at(self, x, y):
        """Returns the axis (0, 1, 2) whose arrow is under the screen point, or None."""
        ends = self._arrow_ends()
        if ends is None:
            return None
        start, tips = ends
        best = None
        for k, tip in enumerate(tips):
            v = tip - start
            length = np.linalg.norm(v)
            if length < 4:
                continue
            t = np.clip(np.dot((x, y) - start, v) / length ** 2, 0.35, 1.25)
            d = np.linalg.norm(start + t * v - (x, y))
            if d < 8 * self.ui_scale and (best is None or d < best[0]):
                best = (d, k)
        return None if best is None else best[1]

    def look_along(self, direction, steps=10):
        """Turns the view so that ``direction`` points at the viewer
        (z stays up unless looking along it), in a short animation."""
        if self._turning is not None:
            self._turning.stop()
        z = pg.unit(np.asarray(direction, float))
        up = pg.Z_AXIS if abs(z[2]) < 0.95 else pg.Y_AXIS * np.sign(z[2] or 1)
        y = pg.unit(up - np.dot(up, z) * z)
        target = np.array([np.cross(y, z), y, z])
        turn = target @ self.view_rotation.T
        angle = float(np.arccos(np.clip((np.trace(turn) - 1) / 2, -1, 1)))
        if angle < 1e-6:
            return
        values, vectors = np.linalg.eig(turn)
        axis = np.real(vectors[:, np.argmin(np.abs(values - 1))])
        if not np.allclose(pg.rotation(axis, angle), turn, atol=1e-6):
            axis = -axis
        start = self.view_rotation.copy()
        frames = iter(range(1, steps + 1))

        def step():
            k = next(frames, None)
            if k is None:
                self._turning.stop()
                self.view_rotation = target
            else:
                self.view_rotation = pg.rotation(axis, angle * k / steps) @ start
            self.update()
        self._turning = QTimer(self, interval=15)
        self._turning.timeout.connect(step)
        self._turning.start()

    def _atom_and_bond_primitives(self, result):
        atoms = self.molecule.atoms
        if not atoms:
            return []
        positions = self.molecule.positions
        screen, depth = self.project(positions)
        fade_images = (self.show['images'] != 'same' and result is not None
                       and result.perms is not None)
        faded = [fade_images and i not in result.unique for i in range(len(atoms))]
        # a subtle ring: what moves along with the selected atoms (group, images)
        self._orbit_mates = set(self.molecule.with_groups(self.selection)) - set(self.selection)
        if result is not None and result.orbit is not None and self.selection:
            orbits = {result.orbit[i] for i in self.selection if i < len(result.orbit)}
            self._orbit_mates |= {i for i in range(len(atoms))
                                  if result.orbit[i] in orbits and i not in self.selection}
        hidden = self.hidden_atoms()
        self._pinned = self.molecule.all_fixed()
        prims = [(depth[i], BALLS, lambda p, i=i: self._draw_atom(p, i, screen[i], faded[i]))
                 for i in range(len(atoms)) if i not in hidden]
        if self.molecule.displacing:
            prims += self._displacement_primitives(screen)
        weak = [p for p in self.molecule.weak_bonds() if not hidden & set(p)]
        bonds = [p for p in self.molecule.bonds() if not hidden & set(p) and p not in weak]
        return (prims + self._stick_primitives(positions, bonds, faded)
                + self._dotted_primitives(positions, weak, faded))

    def _dotted_primitives(self, positions, pairs, faded):
        """Returns the hydrogen bonds and ion contacts: a row of dots between the two balls."""
        prims = []
        for i, j in pairs:
            vector = positions[j] - positions[i]
            length = np.linalg.norm(vector)
            a, b = (ball_radius(self.molecule.atoms[k].element) for k in (i, j))
            gap = length - a - b
            if gap <= 0:
                continue
            n = max(1, round(gap / DOT_SPACING))
            along = a + gap * (np.arange(n) + 0.5) / n
            screen, depth = self.project(positions[i] + along[:, None] * vector / length)
            color = QColor(self.theme.muted)
            if faded[i] or faded[j]:
                color.setAlphaF(0.5)
            prims.append((depth.mean(), STICKS,
                          lambda p, s=screen, c=color: self._draw_dots(p, s, c)))
        return prims

    def _draw_dots(self, painter, centres, color):
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        r = DOT_RADIUS * self.zoom
        for c in centres:
            painter.drawEllipse(point(c), r, r)

    def visible_sticks(self, positions, bonds):
        """Returns the sticks that show between their two balls:
        (indices into ``bonds``, screen points (m, 3, 2) of start, middle and end,
        squash (m,), depth (m,)).

        A stick of half width w leaves a ball of radius r at the distance
        sqrt(r² - w²) from its centre.
        Its round end there is seen as an ellipse whose axes have the ratio ``squash``,
        |cos| of the angle between the stick and the line of sight."""
        i, j = np.array(bonds, int).reshape(-1, 2).T
        radius = np.array([ball_radius(a.element) for a in self.molecule.atoms])
        trim = np.sqrt(np.maximum(radius ** 2 - BOND_HALF_WIDTH ** 2, 0.0))
        vector = positions[j] - positions[i]
        length = np.linalg.norm(vector, axis=1)
        shown = np.where(length > np.maximum(trim[i] + trim[j], 1e-6))[0]
        i, j = i[shown], j[shown]
        u = vector[shown] / length[shown, None]
        start, end = positions[i] + trim[i, None] * u, positions[j] - trim[j, None] * u
        screen, depth = self.project(np.stack([start, (start + end) / 2, end], axis=1))
        return (shown, screen.reshape(-1, 3, 2), np.abs(u @ self.view_rotation[2]),
                depth.reshape(-1, 3)[:, 1])

    def _stick_primitives(self, positions, bonds, faded):
        """Returns the sticks between the ball surfaces:
        dark rim, each half in its atom's colours,
        with round ends where it leaves the balls;
        a half that belongs to a translucent image is painted in its own layer."""
        shown, screen, squash, depth = self.visible_sticks(positions, bonds)
        long_enough = np.linalg.norm(screen[:, 2] - screen[:, 0], axis=1) >= 1e-3   # not end-on
        shown, screen, squash, depth = (x[long_enough] for x in (shown, screen, squash, depth))
        if not len(shown):
            return []
        pairs = [bonds[k] for k in shown]
        layered = [[self._translucent(faded[i]) for i in pair] for pair in pairs]
        half = BOND_HALF_WIDTH * self.zoom
        rim = min(max(0.2 * half, 1.4), 5.0)
        # the first half reaches a little past the middle, under the second, so
        # no anti-aliased seam shows between them
        overlap = np.where(np.any(layered, axis=1), 0.0, SEAM_OVERLAP)
        rims, bodies, shades = (qt_polygons(p.reshape(-1, *p.shape[2:])) for p in
                                stick_polygons(screen, squash, half, rim, overlap))
        outline = QColor(self.theme.outline)

        def draw(painter, k):
            for side, atom in enumerate(pairs[k]):
                lit, shade = self._atom_colors(self.molecule.atoms[atom].element, faded[atom])

                def draw_half(p, side=side, lit=lit, shade=shade):
                    p.setPen(Qt.NoPen)
                    for color, polygons in ((outline, rims), (lit, bodies), (shade, shades)):
                        p.setBrush(color)
                        p.drawPolygon(polygons[2 * k + side])

                if layered[k][side]:
                    reach = half + rim + 2
                    ends = screen[k][[0, 2]]
                    lo, hi = ends.min(0) - reach, ends.max(0) + reach
                    self._translucent_layer(painter, QRectF(*lo, *(hi - lo)), draw_half)
                else:
                    draw_half(painter)

        return [(d, STICKS, lambda p, k=k: draw(p, k)) for k, d in enumerate(depth)]

    TRANSLUCENT = 0.3   # opacity of translucent symmetry images

    def _atom_colors(self, element, faded):
        mixed = faded and self.show['images'] == 'faded'
        return ball_colors(element, self.theme.paper if mixed else None)

    def number_color(self, element, faded):
        """Returns the number colour: near-black on light balls (H, F, metals),
        near-white on dark ones: whichever contrasts with the ball's lit colour
        (relative luminance)."""
        lit, _ = self._atom_colors(element, faded)
        rgb = np.array(lit.getRgbF()[:3])
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        luminance = linear @ [0.2126, 0.7152, 0.0722]
        return QColor('#151515' if luminance > 0.18 else '#f6f1e6')

    def _translucent_layer(self, painter, rect, draw):
        """Paints ``draw`` opaquely into a layer, then lays the layer down
        translucently: overlapping parts (shading, rims) keep their look instead
        of mixing with each other."""
        if self.figure:          # vector output: no bitmap layer, overlaps mix a little
            painter.save()
            painter.setOpacity(self.TRANSLUCENT)
            draw(painter)
            painter.restore()
            return
        ratio = painter.device().devicePixelRatioF()
        rect = rect.toAlignedRect()
        image = QImage(rect.size() * ratio, QImage.Format_ARGB32_Premultiplied)
        image.setDevicePixelRatio(ratio)
        image.fill(Qt.transparent)
        layer = QPainter(image)
        layer.setRenderHint(QPainter.Antialiasing)
        layer.translate(-rect.topLeft())
        draw(layer)
        layer.end()
        painter.save()
        painter.setOpacity(self.TRANSLUCENT)
        painter.drawImage(rect.topLeft(), image)
        painter.restore()

    def _translucent(self, faded):
        return faded and self.show['images'] == 'translucent'

    def _draw_atom(self, painter, i, centre, faded):
        atom = self.molecule.atoms[i]
        r = ball_radius(atom.element) * self.zoom
        rim_width = min(max(0.10 * r, 1.4), 6.0)
        if i in self._pinned and not self.figure:      # fixed for good: a heavy rim
            rim_width *= 2.2
        if self._translucent(faded):
            reach = r + rim_width + 2
            self._translucent_layer(
                painter, QRectF(centre[0] - reach, centre[1] - reach, 2 * reach, 2 * reach),
                lambda p: self._draw_ball(p, atom, centre, r, rim_width, faded))
        else:
            self._draw_ball(painter, atom, centre, r, rim_width, faded)
        if self.figure:
            pass
        elif i in self.selection or i == self.hover:
            style = Qt.DashLine if i in self.selection else Qt.SolidLine
            painter.setPen(QPen(QColor(self.theme.accent), 2.2, style))
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(point(centre), r + rim_width + 3, r + rim_width + 3)
        elif i in self._orbit_mates:
            ring = QColor(self.theme.accent)
            ring.setAlpha(120)
            painter.setPen(QPen(ring, 1.4))
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(point(centre), r + rim_width + 2.5, r + rim_width + 2.5)
        if self.show['numbers']:
            painter.setPen(self.number_color(atom.element, faded))
            font = QFont('DejaVu Sans', max(7, int(r * 0.42)))
            font.setBold(True)
            painter.setFont(font)
            painter.drawText(QRectF(centre[0] - r, centre[1] - r, 2 * r, 2 * r),
                             Qt.AlignCenter, str(i + 1))

    def _draw_ball(self, painter, atom, centre, r, rim_width, faded):
        """Draws the shaded side, lit disc to the upper left, dark rim (dashed for ghosts)."""
        lit, shade = self._atom_colors(atom.element, faded)
        rim = QColor(self.theme.outline)
        if faded and self.show['images'] == 'faded':
            rim.setAlpha(110)
        if atom.ghost:             # no nucleus: translucent with a dashed rim
            lit, shade = QColor(lit), QColor(shade)     # copies: the originals are cached
            lit.setAlpha(60)
            shade.setAlpha(60)
            rim.setAlpha(150)
        ball = QPainterPath()
        ball.addEllipse(point(centre), r, r)
        painter.setPen(Qt.NoPen)
        painter.setBrush(shade)
        painter.drawPath(ball)
        painter.save()
        painter.setClipPath(ball)
        painter.setBrush(lit)
        painter.drawEllipse(QPointF(centre[0] - 0.16 * r, centre[1] - 0.10 * r), 0.9 * r, 0.9 * r)
        painter.restore()
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(rim, rim_width, Qt.DashLine if atom.ghost else Qt.SolidLine))
        painter.drawPath(ball)

    # ------------------------------------------------------ symmetry elements
    def _displacement_primitives(self, screen):
        """Returns the drawing of the displacement mode: a flat shadow at each moved atom's
        reference position and a red arrow to where it is now (drawn on top)."""
        reference = np.array([a.position for a in self.molecule.reference])
        moved = np.where(np.linalg.norm(self.molecule.displacement, axis=1) > 1e-3)[0]
        if not len(moved):
            return []
        ref_screen, ref_depth = self.project(reference)
        top = float(np.max(self.project(self.molecule.positions)[1])) + 10
        prims = []
        for i in moved:
            r = ball_radius(self.molecule.atoms[i].element) * self.zoom
            prims.append((ref_depth[i], PLANES,
                          lambda p, c=ref_screen[i], r=r: self._draw_shadow(p, c, r)))
            prims.append((top, ARROWS,
                          lambda p, a=ref_screen[i], b=screen[i]:
                          draw_arrow(p, a, b, QColor(self.theme.error))))
        return prims

    def _draw_shadow(self, painter, centre, r):
        color = QColor(self.theme.ink)
        color.setAlpha(45)
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.drawEllipse(point(centre), r, r)

    def _preview_primitives(self):
        """Returns the translucent discs of the draw tool,
        where the new atom and its images would go."""
        if not self._preview:
            return []
        screen, depth = self.project(np.array(self._preview))
        r = ball_radius(self.brush.element) * self.zoom
        lit = QColor(colors(self.brush.element)[0])
        lit.setAlpha(110)
        rim = QColor(self.theme.accent)

        def draw(painter, c):
            painter.setBrush(lit)
            painter.setPen(QPen(rim, 1.4, Qt.DashLine))
            painter.drawEllipse(point(c), r, r)
        return [(d, BALLS, lambda p, c=c: draw(p, c)) for c, d in zip(screen, depth)]

    def _symmetry_primitives(self, result):
        if not any(self.show[key] for key in ('planes', 'axes', 'inversion')):
            return []
        centre = result.centre
        shown = np.vstack([self.molecule.positions, np.reshape(self._preview, (-1, 3))])
        # an empty locked molecule still shows its elements, to place atoms on
        extent = (np.linalg.norm(shown - centre, axis=1).max() if len(shown) else 1.4) + 0.6
        elements = pg.symmetry_elements(result.operations)
        prims = []
        if self.show['planes']:
            # many planes (Oh has 9) would hide the molecule: thin them out
            opacity = min(1.0, np.sqrt(2 / max(len(elements.plane_normals), 1)))
            for normal in elements.plane_normals:
                prims += self._plane_primitives(centre, normal, extent, opacity)
        if self.show['axes']:
            for axis in elements.axes:
                if axis.rotation_order > 1 or axis.improper_order > 2:
                    prims += self._axis_primitives(centre, axis, extent + 0.7)
        if self.show['inversion'] and elements.has_inversion:
            (screen,), (depth,) = self.project(centre)
            prims.append((depth + 0.01, MARKERS, lambda p: self._draw_inversion(p, screen)))
        return prims

    def _plane_primitives(self, centre, normal, extent, opacity=1.0, tiles=8):
        """Returns a square plane cut into tiles, so that it interleaves with the atoms."""
        u = pg.perpendicular(normal)
        v = np.cross(normal, u)
        steps = np.linspace(-extent, extent, tiles + 1)
        grid = centre + steps[:, None, None] * u + steps[None, :, None] * v
        screen, depth = self.project(grid.reshape(-1, 3))
        screen = screen.reshape(tiles + 1, tiles + 1, 2)
        depth = depth.reshape(tiles + 1, tiles + 1)
        fill, lines, ink = (QColor(*self.theme.plane_fill), QColor(*self.theme.plane_grid),
                            QColor(self.theme.ink))
        for color, alpha in ((fill, fill.alpha()), (lines, lines.alpha()), (ink, 255)):
            color.setAlpha(int(alpha * opacity))
        last = tiles - 1
        prims = []
        for i in range(tiles):
            for j in range(tiles):
                corners = [screen[i, j], screen[i + 1, j], screen[i + 1, j + 1], screen[i, j + 1]]
                border = [(screen[a], screen[b]) for on_edge, a, b in (
                    (i == 0, (0, j), (0, j + 1)), (i == last, (tiles, j), (tiles, j + 1)),
                    (j == 0, (i, 0), (i + 1, 0)), (j == last, (i, tiles), (i + 1, tiles)))
                    if on_edge]

                def draw(painter, corners=corners, border=border):
                    painter.setPen(QPen(lines, 1))
                    painter.setBrush(fill)
                    painter.drawPolygon(QPolygonF([point(c) for c in corners]))
                    pen = QPen(ink, 2.4)
                    pen.setCapStyle(Qt.RoundCap)
                    painter.setPen(pen)
                    for e0, e1 in border:
                        painter.drawLine(point(e0), point(e1))
                prims.append((depth[i:i + 2, j:j + 2].mean(), PLANES, draw))
        return prims

    def _axis_primitives(self, centre, axis, extent, segments=12):
        """Returns an axis in segments (to interleave with atoms), with a marker at each end:
        an ellipse for C2, a polygon for Cn, labelled at the far end."""
        steps = np.linspace(-extent, extent, segments + 1)
        screen, depth = self.project(centre + steps[:, None] * axis.direction)
        n = axis.rotation_order
        label = f'C{n}' if n > 1 else ''
        if axis.improper_order > 2 and axis.improper_order != n:
            label = (label + ', ' if label else '') + f'S{axis.improper_order}'
        angle = np.degrees(np.arctan2(*(screen[-1] - screen[0])[::-1]))
        prims = []
        for k in range(segments):
            def draw(painter, p0=screen[k], p1=screen[k + 1]):
                pen = QPen(QColor(self.theme.axis), 3.0)
                pen.setCapStyle(Qt.FlatCap)
                painter.setPen(pen)
                painter.drawLine(point(p0), point(p1))
            prims.append(((depth[k] + depth[k + 1]) / 2, AXES, draw))
        for k, text in ((0, ''), (segments, label)):
            def marker(painter, at=screen[k], text=text):
                self._draw_axis_marker(painter, at, n, angle, text)
            prims.append((depth[k] + 0.02, MARKERS, marker))
        return prims

    def _draw_axis_marker(self, painter, at, n, angle, text, size=9):
        painter.save()
        painter.translate(point(at))
        painter.setPen(QPen(QColor(self.theme.ink), 2))
        painter.setBrush(QColor(self.theme.axis_marker if n > 1 else self.theme.marker))
        if n <= 2:
            painter.rotate(angle)
            painter.drawEllipse(QPointF(0, 0), size, size * 0.55)
            painter.rotate(-angle)
        else:
            painter.drawPolygon(QPolygonF([QPointF(size * sin(2 * pi * t / n),
                                                   -size * cos(2 * pi * t / n)) for t in range(n)]))
        painter.setFont(QFont('DejaVu Serif', round(10 * self.ui_scale), italic=True))
        painter.setPen(QColor(self.theme.ink))
        painter.drawText(QPointF(12, -10), text)
        painter.restore()

    def _draw_inversion(self, painter, at):
        painter.setPen(QPen(QColor(self.theme.ink), 2))
        painter.setBrush(QColor(self.theme.marker))
        painter.drawEllipse(point(at), 6, 6)
        painter.setBrush(QColor(self.theme.ink))
        painter.drawEllipse(point(at), 2, 2)
        painter.setFont(QFont('DejaVu Serif', round(11 * self.ui_scale), italic=True))
        painter.drawText(QPointF(at[0] + 9, at[1] - 7), 'i')

    def hint_lines(self):
        """Returns the mouse commands of the current tool, one per line."""
        locked = self.molecule.locked_group
        if self.molecule.displacing:
            text = DISPLACEMENT_HINT
        else:
            text = HINTS[self.tool] + (f' · locked to {locked}' if locked else '')
        return text.split(' · ')

    def _draw_hint(self, painter):
        """Draws the hints at the bottom right, one command per line (View ▾ → Hints, ?)."""
        if not self.show['hints']:
            return
        painter.setPen(QColor(self.theme.muted))
        painter.setFont(QFont('DejaVu Sans', round(9 * self.ui_scale)))
        metrics = painter.fontMetrics()
        bottom = self.height() - 12
        for command in reversed(self.hint_lines()):
            lines = command.split('\n')
            left = self.width() - 12 - max(map(metrics.horizontalAdvance, lines))
            for line in reversed(lines):
                painter.drawText(QPointF(left, bottom - metrics.descent()), line)
                bottom -= metrics.height()

    # ------------------------------------------------------------ interaction
    def set_tool(self, tool):
        self.tool = tool
        self.rubber_band = None
        self._preview = []
        self.setCursor(CURSORS[tool])
        self.update()

    def set_selection(self, indices, emit=True):
        """Selects ``indices``;
        atoms already selected keep their place,
        new ones come last (a measurement moves the last-selected atom)."""
        indices = list(dict.fromkeys(int(i) for i in indices))
        kept = [i for i in self.selection if i in indices]
        self.selection = kept + [i for i in indices if i not in kept]
        if emit:
            self.selectionChanged.emit(self.selection)
        self.update()

    def _forget_missing_atoms(self, _reanalysed):
        """Removes the indices past the end of the atom list:
        undo and new molecules can leave them."""
        n = len(self.molecule.atoms)
        self.selection = [i for i in self.selection if i < n]
        if self.hover is not None and self.hover >= n:
            self.hover = None
        if self.arrows_on is not None and self.arrows_on >= n:
            self.arrows_on = None

    def _follow_atoms(self, surviving):
        """Follows a reordering of the atom list: ``surviving`` maps old indices to new ones."""
        self.selection = list(surviving(self.selection))
        self.hover = None
        if self.arrows_on is not None:
            self.arrows_on = next(iter(surviving([self.arrows_on])), None)

    def mousePressEvent(self, event):
        x, y = event.position().x(), event.position().y()
        self._dragging = False
        if event.button() == Qt.LeftButton:
            direction = self.cube.direction_at(x, y)
            if direction is not None:
                self.look_along(direction)
                return
        self._drag = self._start_drag(x, y, event.button(), event.modifiers())

    def _start_drag(self, x, y, button, modifiers):
        """Returns the Drag that a press at (x, y) begins."""
        if button == Qt.MiddleButton:
            return drags.Pan(self, x, y)
        if button == Qt.RightButton:
            return drags.Rotate(self, x, y)
        if button != Qt.LeftButton:
            return drags.Drag(self, x, y)
        axis = self.arrow_at(x, y)
        if axis is not None:
            return drags.MoveAlongAxis(self, x, y, axis)
        if self.arrows_on is not None:
            self.show_arrows(None)
        shift = bool(modifiers & Qt.ShiftModifier)
        if self.tool == 'rotate':
            if shift:
                return drags.Pan(self, x, y)
            in_plane = modifiers & Qt.ControlModifier
            return (drags.TurnInPlane if in_plane else drags.Rotate)(self, x, y)
        hit = self.atom_at(x, y)
        if self.tool == 'draw':
            return drags.DrawAtom(self, x, y, hit)
        if self.tool == 'erase':
            if hit is not None:
                self._delete([hit])
            return drags.Rotate(self, x, y)
        if hit is None:
            return drags.SelectRectangle(self, x, y, add=shift)
        if shift:
            self.set_selection(set(self.selection) ^ {hit})
        elif hit not in self.selection:
            self.set_selection([hit])
        if hit not in self.selection:           # shift took it out
            return drags.Drag(self, x, y)
        return drags.MoveAtoms(self, x, y, hit)

    def mouseMoveEvent(self, event):
        x, y = event.position().x(), event.position().y()
        drag = self._drag
        if drag is None:
            self._hover_at(x, y, event.modifiers())
            return
        if not self._dragging and np.hypot(*(drag.press - (x, y))) > CLICK_RADIUS:
            self._dragging = True
            if drag.edits:
                self.molecule.push_undo()
        if self._dragging or not drag.edits:
            drag.move(x, y, event.modifiers())
        self.update()

    def _hover_at(self, x, y, modifiers):
        cube, atom = self.cube.direction_at(x, y), self.atom_at(x, y)
        if (cube, atom) != (self.cube.hover, self.hover):
            self.cube.hover, self.hover = cube, atom
            self.update()
        if self.tool == 'draw':
            self.update_preview(x, y, modifiers)

    def mouseReleaseEvent(self, event):
        if self._drag is None:
            return
        x, y = event.position().x(), event.position().y()
        drag, self._drag = self._drag, None
        self.rubber_band = self.selection_rectangle = None
        if (event.button() == Qt.RightButton and not self._dragging
                and (hit := self.atom_at(x, y)) is not None):
            self.atomMenuRequested.emit(hit, event.globalPosition())
            return
        drag.release(x, y, self._dragging, event.modifiers())
        self.update()

    def atoms_in_rectangle(self, corner, other):
        """Returns the atoms whose centres lie inside the screen rectangle."""
        if not self.molecule.atoms:
            return []
        screen, _ = self.project(self.molecule.positions)
        lo, hi = np.minimum(corner, other), np.maximum(corner, other)
        inside = np.all((screen >= lo) & (screen <= hi), axis=1)
        hidden = self.hidden_atoms()
        return [int(i) for i in np.where(inside)[0] if i not in hidden]

    def placement(self, start, x, y, dragged, modifiers):
        """Returns where the draw tool puts an atom, or None if there is no such place:

        - on empty paper (``start`` None): at the cursor, in the plane through the view centre
        - on atom ``start``: bonded to it, in the snapped direction the cursor points to;
          ctrl: on the same kind of site, further out; alt: on another kind of site
        - ``dragged`` from atom ``start``: bonded to it, towards the cursor

        On empty paper and while dragging, ctrl snaps onto a symmetry element."""
        if start is not None and not dragged:
            return self._position_on_atom(start, x, y, modifiers)
        if start is None:
            position = self.unproject(x, y, 0.0)
        else:
            atom = self.molecule.atoms[start]
            tip = self.unproject(x, y, self.depth_of(atom.position))
            bond = covalent_radius(atom.element) + covalent_radius(self.brush.element)
            position = atom.position + bond * pg.unit(tip - atom.position)
        if modifiers & Qt.ControlModifier:
            position = self.molecule.snap_to_element(position)
        return position

    def _position_on_atom(self, i, x, y, modifiers):
        atom, element = self.molecule.atoms[i], self.brush.element
        right, up, nearer = self.view_rotation
        if modifiers & Qt.ControlModifier:
            return self.molecule.position_beyond(i, element, right, up)
        (centre,), _ = self.project(atom.position)
        cursor = np.array([x - centre[0], centre[1] - y]) / (ball_radius(atom.element) * self.zoom)
        distance = np.linalg.norm(cursor)
        cursor /= max(distance, RIM)

        def cost(direction):        # of two that look the same, the one in front
            seen = np.array([direction @ right, direction @ up])
            return np.linalg.norm(cursor - seen) + 0.05 * (direction @ nearer < -1e-6)
        choose = cost if distance > DEFAULT_ZONE else None
        return self.molecule.bonded_position(i, element, choose, right, up,
                                             other_site=bool(modifiers & Qt.AltModifier))

    def update_preview(self, x, y, modifiers):
        if self.molecule.displacing:
            self._preview = []
        else:
            drawing = isinstance(self._drag, drags.DrawAtom)
            start = self._drag.start if drawing else self.atom_at(x, y)
            position = self.placement(start, x, y, drawing and self._dragging, modifiers)
            self._preview = [] if position is None else self.molecule.preview(position)
        self.update()

    def keyPressEvent(self, event):         # ctrl and alt change the draw preview
        self._modifier_changed(event)
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        self._modifier_changed(event)
        super().keyReleaseEvent(event)

    def _modifier_changed(self, event):
        if self.tool == 'draw' and event.key() in (Qt.Key_Control, Qt.Key_Alt):
            where = self.mapFromGlobal(self.cursor().pos())
            self.update_preview(where.x(), where.y(), event.modifiers())

    def _delete(self, indices):
        self.molecule.delete(indices)
        self.hover = None
        self.set_selection([])

    def delete_hovered_or_selected(self):
        """Handles Del: deletes the atom under the cursor (as in Avogadro), else the selection."""
        if self.hover is not None and self.hover not in self.selection:
            self._delete([self.hover])
        elif self.selection:
            self._delete(self.selection)

    def select_all(self):
        self.set_selection(range(len(self.molecule.atoms)))

    def leaveEvent(self, event):
        self.hover = self.cube.hover = None
        self._preview = []
        self.update()
        super().leaveEvent(event)

    def wheelEvent(self, event):
        self.zoom = float(np.clip(self.zoom * 1.0015 ** event.angleDelta().y(), 5, 600))
        self.update()
