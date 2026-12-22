"""3D view of the molecule, drawn with QPainter in a flat paper style.

Everything drawn is a primitive (depth, layer, draw function); primitives are
painted back to front, so atoms, bonds, planes and axes overlap correctly.
"""
from __future__ import annotations

from functools import cache
from math import cos, pi, sin

import numpy as np
from PySide6.QtCore import (
    QByteArray,
    QDataStream,
    QMarginsF,
    QPointF,
    QRect,
    QRectF,
    QSizeF,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QPageSize,
    QPainter,
    QPainterPath,
    QPdfWriter,
    QPen,
    QPicture,
    QPixmap,
    QPolygonF,
)
from PySide6.QtSvg import QSvgGenerator
from PySide6.QtWidgets import QWidget

from . import pointgroups as pg
from .elements import Atom, ball_radius, colors, covalent_radius
from .theme import LIGHT

HINTS = {
    'rotate': 'drag: rotate · ctrl-drag: turn in the screen plane · shift/middle-drag: pan'
              ' · wheel: zoom'
              ' · right click on an atom: arrows, group, fix',
    'move': 'click: select · drag: move the selection · drag on empty space: select in a'
            ' rectangle (shift: add) · ctrl: stay on the plane or axis'
            ' · right click on an atom: arrows, group, fix',
    'draw': 'click empty: place atom · click atom: add bonded atom · drag from atom: aim'
            ' · ctrl: onto a plane or axis',
    'erase': 'click atom: delete (locked: deletes the whole orbit)',
}
DISPLACEMENT_HINT = ('displacing · drag: move · lock or alt: the orbit moves in its irrep'
                     ' · ctrl: stay on its plane or axis')
CURSORS = {'rotate': Qt.ArrowCursor, 'move': Qt.PointingHandCursor,
           'draw': Qt.CrossCursor, 'erase': Qt.PointingHandCursor}
BOND_HALF_WIDTH = 0.105     # Å
CLICK_RADIUS = 4            # px: a press that moves less is a click
TETRAHEDRAL = np.radians(109.5)


def paper_pixmap(rgb, grain, size=256):
    """Background tile: base colour, noise and horizontal fibres."""
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 3.2 * grain, (size, size))
    fibres = rng.normal(0, grain, (size, size)).cumsum(1) * 0.08
    img = np.zeros((size, size, 4), np.uint8)
    for c in range(3):
        img[..., c] = np.clip(rgb[c] + noise + fibres - fibres.mean(), 0, 255)
    img[..., 3] = 255
    return QPixmap.fromImage(QImage(img.data, size, size, 4 * size, QImage.Format_RGBA8888).copy())


def point(xy):
    return QPointF(float(xy[0]), float(xy[1]))



CAP_POINTS = 13         # points on the half ellipse closing a stick
SEAM_OVERLAP = 0.8      # px the first stick half reaches under the second
SHADE_EDGE = 0.35       # a stick is in shade beyond this fraction of its half width
FADE = 0.6              # faded symmetry images: this much of the colour is paper


FIGURE_DPI = 96         # the resolution QPicture records at
FIGURE_RASTER_SCALE = 3     # PNG/JPG: pixels per screen pixel (288 dpi)


def clip_half_plane(points, origin, direction):
    """The part of a polygon (n, 2 or more coordinates) on the side of the line
    through ``origin`` that ``direction`` points to (Sutherland-Hodgman, one edge)."""
    if len(points) == 0:
        return points
    d = (points - origin) @ direction
    out = []
    for k in range(len(points)):
        p, q, dp, dq = points[k - 1], points[k], d[k - 1], d[k]
        if dq >= 0:
            if dp < 0:
                out.append(p + (q - p) * dp / (dp - dq))
            out.append(q)
        elif dp >= 0:
            out.append(p + (q - p) * dp / (dp - dq))
    return np.array(out).reshape(-1, points.shape[1])


def _stick_templates():
    """The outline of half a stick, from its square end in the middle to its round
    end at the ball, and the part of it in shade.  Rows: (0 at the middle or 1 at
    the end, along the stick in units of the cap's reach, across in half widths)."""
    t = np.linspace(pi / 2, -pi / 2, CAP_POINTS)
    cap = np.stack([np.ones(CAP_POINTS), np.cos(t), np.sin(t)], axis=1)
    outline = np.vstack([cap, [(0, 0, -1), (0, 0, 1)]])
    return outline, clip_half_plane(outline, np.array([0, 0, SHADE_EDGE]), np.array([0, 0, 1]))


STICK_OUTLINE, STICK_SHADE = _stick_templates()


def stick_polygons(screen, squash, half, rim, overlap):
    """Polygons of m sticks: (rims, bodies, shaded parts), each (m, 2, points, 2)
    for the halves towards the first and the second atom.

    screen: (m, 3, 2), start, middle and end of each stick; squash: (m,), short
    over long axis of its round ends; half, rim: half width and rim width in px;
    overlap: (m,), px the first half reaches past the middle."""
    along = screen[:, 2] - screen[:, 0]
    along /= np.linalg.norm(along, axis=1)[:, None]
    outwards = np.stack([-along, along], axis=1)                # (m, 2, 2): per half
    across = np.stack([-along[:, 1], along[:, 0]], axis=1)[:, None, None]
    ends = screen[:, [0, 2]]
    middles = np.repeat(screen[:, 1:2], 2, axis=1)
    middles[:, 0] -= overlap[:, None] * outwards[:, 0]

    def place(template, extra):
        at_end, forward, sideways = template.T[:, :, None]
        reach = (half * squash + extra)[:, None, None, None]
        return (middles[:, :, None] + at_end * (ends - middles)[:, :, None]
                + forward * reach * outwards[:, :, None] + sideways * (half + extra) * across)

    return place(STICK_OUTLINE, rim), place(STICK_OUTLINE, 0), place(STICK_SHADE, 0)


def qt_polygons(points):
    """The QPolygonF of each row of (n, points, 2).  Qt reads them from one binary
    stream (count, then x, y as big-endian doubles): about 20 times faster than
    creating every QPointF in Python."""
    n, size = points.shape[:2]
    records = np.empty(n, [('size', '>u4'), ('points', '>f8', (size, 2))])
    records['size'], records['points'] = size, points
    stream = QDataStream(QByteArray(records.tobytes()))
    polygons = [QPolygonF() for _ in range(n)]
    for p in polygons:
        stream >> p
    return polygons


@cache
def ball_colors(element, paper=None):
    """(lit, shaded) colours of an atom, mixed with the ``paper`` colour if given."""
    lit, shade = (QColor(c) for c in colors(element))
    if paper is not None:
        for c in (lit, shade):
            c.setRgb(*(int((1 - FADE) * own + FADE * other)
                       for own, other in zip(c.getRgb(), paper)))
    return lit, shade


class Canvas(QWidget):
    selectionChanged = Signal(list)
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
        self.figure = False                 # drawing a figure (save_figure), not the screen
        self.arrows_on = None               # atom carrying the x, y, z arrows (right-click menu)
        self.hover = None
        self._press = None                  # (x, y, button, modifiers) while a button is down
        self._last = None
        self._drag = None                   # (kind, ...) as set in mousePressEvent
        self._dragging = False              # the cursor has left the click radius
        self._rubber_band = None
        self._selection_rectangle = None    # move tool: drag on empty space
        self._preview = []                  # draw tool: where the atoms would go
        self._orbit_mates = set()
        self._pinned = set()               # fixed atoms and their images
        self._cube_hover = None             # direction of the view cube under the cursor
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
        """Screen coordinates (n, 2) and depths (n,), larger depth = nearer."""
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
        """Nearest atom under the screen point, or None."""
        atoms = self.molecule.atoms
        if not atoms:
            return None
        screen, depth = self.project(self.molecule.positions)
        radius = np.array([ball_radius(a.element) for a in atoms]) * self.zoom
        hits = np.where(np.hypot(screen[:, 0] - x, screen[:, 1] - y) <= radius + 2)[0]
        hits = np.setdiff1d(hits, list(self.hidden_atoms()))
        return int(hits[np.argmax(depth[hits])]) if len(hits) else None

    def hidden_atoms(self):
        """The symmetry images, when only the asymmetric unit is shown."""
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
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QBrush(self._paper))
        self._draw_scene(painter)
        painter.end()

    def _draw_scene(self, painter):
        """Everything on the paper.  As a figure (``self.figure``) only the
        molecule, its symmetry elements and displacements: no selection, hover,
        preview, measurements, arrows, hints, triad or cube."""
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
        if self._rubber_band is not None:
            painter.setPen(QPen(QColor(self.theme.accent), 2, Qt.DashLine))
            painter.drawLine(point(self._rubber_band[0]), point(self._rubber_band[1]))
        if self._selection_rectangle is not None:
            fill = QColor(self.theme.accent)
            fill.setAlpha(28)
            painter.setPen(QPen(QColor(self.theme.accent), 1.2, Qt.DashLine))
            painter.setBrush(fill)
            (x0, y0), (x1, y1) = self._selection_rectangle
            painter.drawRoundedRect(QRectF(min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0)),
                                    3, 3)
        self._draw_measurement(painter)
        self._draw_arrows(painter)
        self._draw_hint(painter)
        self._draw_triad(painter)
        self._draw_cube(painter)

    # ----------------------------------------------------------------- figure
    FIGURE_MARGIN = 12      # px around the drawing

    def figure_picture(self):
        """The view as a figure, recorded as vector commands, and the rectangle
        it covers (with a margin)."""
        picture = QPicture()
        painter = QPainter(picture)
        painter.setRenderHint(QPainter.Antialiasing)
        self.figure = True
        try:
            self._draw_scene(painter)
        finally:
            self.figure = False
            painter.end()
        # the painted pixels give the extent (QPicture.boundingRect is unreliable)
        image = QImage(self.size(), QImage.Format_ARGB32)
        image.fill(Qt.transparent)
        probe = QPainter(image)
        picture.play(probe)
        probe.end()
        bits = image.constBits()
        alpha = np.frombuffer(bits, np.uint8).reshape(image.height(), image.bytesPerLine())
        alpha = alpha[:, 3:4 * image.width():4]                 # ARGB32 little-endian: A last
        rows, cols = np.nonzero(alpha)
        if not len(rows):
            return picture, QRect(0, 0, 1, 1)
        m = self.FIGURE_MARGIN
        return picture, QRect(int(cols.min()) - m, int(rows.min()) - m,
                              int(cols.max() - cols.min()) + 1 + 2 * m,
                              int(rows.max() - rows.min()) + 1 + 2 * m)

    def save_figure(self, path):
        """Write the view as a figure, cropped to the drawing; the extension
        picks the format: SVG or PDF (vector; no background, PDF: the white
        page), PNG (transparent) or JPG (white), rendered at FIGURE_RASTER_SCALE
        times the screen size."""
        path = str(path)
        picture, rect = self.figure_picture()
        suffix = path.lower().rsplit('.', 1)[-1]
        if suffix in ('png', 'jpg', 'jpeg'):
            k = FIGURE_RASTER_SCALE
            image = QImage(rect.size() * k, QImage.Format_ARGB32_Premultiplied)
            image.fill(Qt.transparent if suffix == 'png' else Qt.white)
            painter = QPainter(image)
            painter.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing
                                   | QPainter.SmoothPixmapTransform)
            painter.scale(k, k)
            painter.translate(-rect.topLeft())
            picture.play(painter)
            painter.end()
            if suffix != 'png':
                image = image.convertToFormat(QImage.Format_RGB32)
            # the print size (288 dpi), set only now: a QPicture would scale by it
            dots_per_metre = round(FIGURE_DPI * k / 0.0254)
            image.setDotsPerMeterX(dots_per_metre)
            image.setDotsPerMeterY(dots_per_metre)
            if not image.save(path, quality=95 if suffix != 'png' else -1):
                raise OSError(f'could not write {path}')
            return
        if suffix == 'pdf':
            # a QPicture scales by the device's resolution against its own (the
            # screen's, 96 dpi): both devices get 96 dpi, the page is in points
            device = QPdfWriter(path)
            device.setResolution(FIGURE_DPI)
            device.setPageSize(QPageSize(QSizeF(rect.size()) * 72 / FIGURE_DPI, QPageSize.Point))
            device.setPageMargins(QMarginsF(0, 0, 0, 0))
            device.setCreator('Ocellus')
        elif suffix == 'svg':
            device = QSvgGenerator()
            device.setFileName(path)
            device.setResolution(FIGURE_DPI)
            device.setSize(rect.size())
            device.setViewBox(QRect(0, 0, rect.width(), rect.height()))
            device.setTitle('Ocellus figure')
        else:
            raise ValueError(f'a figure is .svg, .pdf, .png or .jpg, not {path}')
        painter = QPainter(device)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.translate(-rect.topLeft())
        picture.play(painter)
        painter.end()

    def _draw_measurement(self, painter):
        """The selection's measurement (2-4 atoms) and the kept constraints: a
        dashed chain in atom order and the value next to it."""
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
        """Put the x, y, z arrows on ``atom`` (None removes them); dragging an
        arrow moves the selection along that axis."""
        self.arrows_on = atom
        if atom is not None and atom not in self.selection:
            self.set_selection(self.molecule.with_groups([atom]))
        self.update()

    def _arrow_ends(self):
        """(screen start, [screen tip per axis]) of the arrows, or None."""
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
            color = QColor(self.ARROW_COLORS[k])
            painter.setPen(QPen(color, 2.2 * self.ui_scale, Qt.SolidLine, Qt.RoundCap))
            painter.drawLine(point(start), point(tip))
            head = 8 * self.ui_scale
            side = np.array([-u[1], u[0]])
            painter.setBrush(color)
            painter.setPen(Qt.NoPen)
            painter.drawPolygon([point(tip + u * head), point(tip + side * head * 0.5),
                                 point(tip - side * head * 0.5)])
            painter.setPen(color)
            label = tip + u * (head + 8 * self.ui_scale)
            painter.drawText(QRectF(label[0] - 8, label[1] - 8, 16, 16), Qt.AlignCenter,
                             'xyz'[k])

    def arrow_at(self, x, y):
        """The axis (0, 1, 2) whose arrow is under the screen point, or None."""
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

    # --------------------------------------------------- view cube and triad
    CUBE_HALF = 26          # px, half the edge of the view cube (times ui_scale)
    CUBE_ZONE = 0.55        # face coordinate beyond which a click means an edge or corner
    FACE_NAMES = {(0, 1): 'x', (0, -1): '−x', (1, 1): 'y', (1, -1): '−y',
                  (2, 1): 'z', (2, -1): '−z'}

    def _cube_centre(self):
        margin = (self.CUBE_HALF + 22) * self.ui_scale
        return np.array([self.width() - margin, margin])

    def _cube_point(self, x, y):
        """The point of the view cube (cube coordinates in [-1, 1]) under the
        screen point, on a face turned to the viewer; None if off the cube."""
        h = self.CUBE_HALF * self.ui_scale
        q = (np.array([x, y]) - self._cube_centre()) / h * [1, -1]
        r = self.view_rotation
        base, ray = r.T @ np.array([q[0], q[1], 0.0]), r.T @ pg.Z_AXIS
        best = None
        for k in range(3):
            for sign in (1, -1):
                facing = sign * ray[k]
                if facing <= 1e-6:
                    continue
                t = (sign - base[k]) / ray[k]
                p = base + t * ray
                if np.abs(p).max() <= 1 + 1e-6 and (best is None or t > best[0]):
                    best = (t, p)
        return None if best is None else best[1]

    def cube_direction(self, x, y):
        """Face, edge or corner of the view cube under the screen point, as a
        direction with components -1, 0, 1; None if off the cube."""
        p = self._cube_point(x, y)
        if p is None:
            return None
        return tuple(int(np.sign(c)) if abs(c) > self.CUBE_ZONE else 0 for c in p)

    def look_along(self, direction, steps=10):
        """Turn the view so that ``direction`` points at the viewer (z stays up
        unless looking along it), in a short animation."""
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

    def _draw_cube(self, painter):
        """A paper cube: faces named by the axes they face; clicks on a face,
        an edge or a corner look along it."""
        h, centre = self.CUBE_HALF * self.ui_scale, self._cube_centre()
        r = self.view_rotation

        def screen(p):
            q = r @ p
            return QPointF(centre[0] + h * q[0], centre[1] - h * q[1])

        def face_rectangle(k, sign, lo, hi):
            """Rectangle on face (k, sign) over the face coordinates [lo, hi]²."""
            j, m = [a for a in range(3) if a != k]
            corners = []
            for u, v in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])):
                p = np.zeros(3)
                p[k], p[j], p[m] = sign, u, v
                corners.append(screen(p))
            return QPolygonF(corners)

        faces = [(k, sign) for k in range(3) for sign in (1, -1) if sign * r[2, k] > 1e-3]
        faces.sort(key=lambda f: f[1] * r[2, f[0]])
        line, card = QColor(self.theme.border), QColor(self.theme.card)
        hover = self._cube_hover
        for k, sign in faces:
            painter.setPen(QPen(line, 1.2))
            painter.setBrush(card)
            painter.drawPolygon(face_rectangle(k, sign, (-1, -1), (1, 1)))
            if hover is not None and hover[k] == sign:
                j, m = [a for a in range(3) if a != k]
                span = {1: (self.CUBE_ZONE, 1), -1: (-1, -self.CUBE_ZONE),
                        0: (-self.CUBE_ZONE, self.CUBE_ZONE)}
                lo = (span[hover[j]][0], span[hover[m]][0])
                hi = (span[hover[j]][1], span[hover[m]][1])
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(self.theme.active))
                painter.drawPolygon(face_rectangle(k, sign, lo, hi))
            painter.setPen(QPen(QColor(self.theme.line), 1))
            painter.setBrush(Qt.NoBrush)
            z = self.CUBE_ZONE
            painter.drawPolygon(face_rectangle(k, sign, (-z, -z), (z, z)))
            middle = np.zeros(3)
            middle[k] = sign
            painter.setPen(QColor(self.theme.ink if sign * r[2, k] > 0.35 else self.theme.muted))
            painter.setFont(QFont('DejaVu Serif', round(10 * self.ui_scale), italic=True))
            at = screen(middle)
            painter.drawText(QRectF(at.x() - 20, at.y() - 10, 40, 20), Qt.AlignCenter,
                             self.FACE_NAMES[(k, sign)])

    def _draw_triad(self, painter):
        """The coordinate axes x, y, z in the bottom left corner, ink on paper."""
        length = 22 * self.ui_scale
        origin = np.array([34 * self.ui_scale, self.height() - 52 * self.ui_scale])
        r = self.view_rotation
        painter.setFont(QFont('DejaVu Serif', round(10 * self.ui_scale), italic=True))
        for k in sorted(range(3), key=lambda k: r[2, k]):         # back to front
            v = r[:, k]
            end = origin + length * np.array([v[0], -v[1]])
            color = QColor(self.theme.ink if v[2] > -0.2 else self.theme.muted)
            painter.setPen(QPen(color, 1.5, Qt.SolidLine, Qt.RoundCap))
            painter.drawLine(point(origin), point(end))
            label = end + 8 * self.ui_scale * pg.unit(np.array([v[0], -v[1]]) + 1e-9)
            painter.drawText(QRectF(label[0] - 8, label[1] - 8, 16, 16), Qt.AlignCenter, 'xyz'[k])

    def _atom_and_bond_primitives(self, result):
        atoms = self.molecule.atoms
        if not atoms:
            return []
        positions = self.molecule.positions
        screen, depth = self.project(positions)
        fade_images = (self.show['images'] != 'same' and result is not None
                       and result.perms is not None)
        faded = [fade_images and i not in result.unique for i in range(len(atoms))]
        self._orbit_mates = set()        # images of the selected atoms: a subtle ring
        if result is not None and result.orbit is not None and self.selection:
            orbits = {result.orbit[i] for i in self.selection if i < len(result.orbit)}
            self._orbit_mates = {i for i in range(len(atoms))
                                 if result.orbit[i] in orbits and i not in self.selection}
        hidden = self.hidden_atoms()
        self._pinned = set(self.molecule.fixed)   # fixed atoms (locked: with images)
        if (result is not None and result.orbit is not None and self.molecule.fixed
                and self.molecule.locked_group and not self.molecule.displacing):
            orbits = {result.orbit[i] for i in self.molecule.fixed if i < len(atoms)}
            self._pinned = {i for i in range(len(atoms)) if result.orbit[i] in orbits}
        prims = [(depth[i], 2, lambda p, i=i: self._draw_atom(p, i, screen[i], faded[i]))
                 for i in range(len(atoms)) if i not in hidden]
        if self.molecule.displacing:
            prims += self._displacement_primitives(screen)
        bonds = [(i, j) for i, j in self.molecule.bonds() if i not in hidden and j not in hidden]
        return prims + self._stick_primitives(positions, bonds, faded)

    def visible_sticks(self, positions, bonds):
        """The sticks that show between their two balls: (indices into ``bonds``,
        screen points (m, 3, 2) of start, middle and end, squash (m,), depth (m,)).

        A stick of half width w leaves a ball of radius r at the distance
        sqrt(r² - w²) from its centre.  Its round end there is seen as an ellipse
        whose axes have the ratio ``squash``, |cos| of the angle between the stick
        and the line of sight."""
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
        """Sticks between the ball surfaces: dark rim, each half in its atom's
        colours, with round ends where it leaves the balls.  A half that belongs
        to a translucent image is painted in its own layer."""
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

        return [(d, 1, lambda p, k=k: draw(p, k)) for k, d in enumerate(depth)]

    TRANSLUCENT = 0.3   # opacity of translucent symmetry images

    def _atom_colors(self, element, faded):
        mixed = faded and self.show['images'] == 'faded'
        return ball_colors(element, self.theme.paper if mixed else None)

    def number_color(self, element, faded):
        """Near-black on light balls (H, F, metals), near-white on dark ones:
        whichever contrasts with the ball's lit colour (relative luminance)."""
        lit, _ = self._atom_colors(element, faded)
        rgb = np.array(lit.getRgbF()[:3])
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        luminance = linear @ [0.2126, 0.7152, 0.0722]
        return QColor('#151515' if luminance > 0.18 else '#f6f1e6')

    def _translucent_layer(self, painter, rect, draw):
        """Paint ``draw`` opaquely into a layer, then lay the layer down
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
        """Shaded side, lit disc to the upper left, dark rim (dashed for ghosts)."""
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
        """Displacement mode: a flat shadow at each moved atom's reference
        position and a red arrow to where it is now (drawn on top)."""
        reference = np.array([a.position for a in self.molecule.reference])
        moved = np.where(np.linalg.norm(self.molecule.displacement, axis=1) > 1e-3)[0]
        if not len(moved):
            return []
        ref_screen, ref_depth = self.project(reference)
        top = float(np.max(self.project(self.molecule.positions)[1])) + 10
        prims = []
        for i in moved:
            r = ball_radius(self.molecule.atoms[i].element) * self.zoom
            prims.append((ref_depth[i], 0,
                          lambda p, c=ref_screen[i], r=r: self._draw_shadow(p, c, r)))
            prims.append((top, 4,
                          lambda p, a=ref_screen[i], b=screen[i]: self._draw_arrow(p, a, b)))
        return prims

    def _draw_shadow(self, painter, centre, r):
        color = QColor(self.theme.ink)
        color.setAlpha(45)
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.drawEllipse(point(centre), r, r)

    def _draw_arrow(self, painter, a, b, head=9.0):
        length = np.hypot(*(b - a))
        if length < 2:
            return
        u = (b - a) / length
        n = np.array([-u[1], u[0]])
        color = QColor(self.theme.error)
        painter.setPen(QPen(color, 2.2, Qt.SolidLine, Qt.RoundCap))
        tip = b - u * min(head * 0.6, length / 2)
        painter.drawLine(point(a), point(tip))
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.drawPolygon(QPolygonF([point(b), point(b - u * head + n * head * 0.45),
                                       point(b - u * head - n * head * 0.45)]))

    def _preview_primitives(self):
        """Draw tool: translucent discs where the new atom and its images would go."""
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
        return [(d, 2, lambda p, c=c: draw(p, c)) for c, d in zip(screen, depth)]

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
            prims.append((depth + 0.01, 3, lambda p: self._draw_inversion(p, screen)))
        return prims

    def _plane_primitives(self, centre, normal, extent, opacity=1.0, tiles=8):
        """A square plane cut into tiles, so that it interleaves with the atoms."""
        helper = pg.X_AXIS if abs(normal[0]) < 0.9 else pg.Y_AXIS
        u = pg.unit(np.cross(normal, helper))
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
                prims.append((depth[i:i + 2, j:j + 2].mean(), 0, draw))
        return prims

    def _axis_primitives(self, centre, axis, extent, segments=12):
        """An axis in segments (to interleave with atoms), with a marker at each end:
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
            prims.append(((depth[k] + depth[k + 1]) / 2, 0.5, draw))
        for k, text in ((0, ''), (segments, label)):
            def marker(painter, at=screen[k], text=text):
                self._draw_axis_marker(painter, at, n, angle, text)
            prims.append((depth[k] + 0.02, 3, marker))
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
        """The mouse commands of the current tool, one per line."""
        locked = self.molecule.locked_group
        if self.molecule.displacing:
            text = DISPLACEMENT_HINT
        else:
            text = HINTS[self.tool] + (f' · locked to {locked}' if locked else '')
        return text.split(' · ')

    def _draw_hint(self, painter):
        """Bottom right, one command per line (View ▾ → Hints, ?)."""
        if not self.show['hints']:
            return
        painter.setPen(QColor(self.theme.muted))
        painter.setFont(QFont('DejaVu Sans', round(9 * self.ui_scale)))
        lines = self.hint_lines()
        height = painter.fontMetrics().height()
        box = QRectF(12, self.height() - 12 - len(lines) * height, self.width() - 24,
                     len(lines) * height)
        painter.drawText(box, Qt.AlignRight | Qt.AlignBottom, '\n'.join(lines))

    # ------------------------------------------------------------ interaction
    def set_tool(self, tool):
        self.tool = tool
        self._rubber_band = None
        self._preview = []
        self.setCursor(CURSORS[tool])
        self.update()

    def set_selection(self, indices, emit=True):
        """Select ``indices``; atoms already selected keep their place, new ones
        come last (a measurement moves the last-selected atom)."""
        indices = list(dict.fromkeys(int(i) for i in indices))
        kept = [i for i in self.selection if i in indices]
        self.selection = kept + [i for i in indices if i not in kept]
        if emit:
            self.selectionChanged.emit(self.selection)
        self.update()

    def _forget_missing_atoms(self, _reanalysed):
        """Undo and new molecules can leave indices past the end of the atom list."""
        n = len(self.molecule.atoms)
        self.selection = [i for i in self.selection if i < n]
        if self.hover is not None and self.hover >= n:
            self.hover = None
        if self.arrows_on is not None and self.arrows_on >= n:
            self.arrows_on = None

    def _follow_atoms(self, surviving):
        """The atom list was reordered; ``surviving`` maps old indices to new ones."""
        self.selection = list(surviving(self.selection))
        self.hover = None
        if self.arrows_on is not None:
            self.arrows_on = next(iter(surviving([self.arrows_on])), None)

    def mousePressEvent(self, event):
        x, y = event.position().x(), event.position().y()
        self._press = (x, y, event.button(), event.modifiers())
        self._last = (x, y)
        self._drag, self._dragging = None, False
        if event.button() != Qt.LeftButton:
            return
        direction = self.cube_direction(x, y)
        if direction is not None:
            self._press = None
            self.look_along(direction)
            return
        axis = self.arrow_at(x, y)
        if axis is not None:          # drag along x, y or z
            start = self.molecule.atoms[self.arrows_on].position.copy()
            moving = [self.arrows_on] + [i for i in self.selection if i != self.arrows_on]
            self._drag = ('axis', start, np.eye(3)[axis], self.molecule.grab(moving))
            return
        if self.arrows_on is not None:
            self.show_arrows(None)
        hit = self.atom_at(x, y)
        if self.tool == 'move' and hit is not None:
            if event.modifiers() & Qt.ShiftModifier:
                self.set_selection(set(self.selection) ^ set(self.molecule.with_groups([hit])))
            elif hit not in self.selection:
                self.set_selection(self.molecule.with_groups([hit]))
            if hit in self.selection:
                start = self.molecule.atoms[hit].position.copy()
                self._drag = ('move', start, self.depth_of(start),
                              self.molecule.grab([hit] + [i for i in self.selection if i != hit]),
                              self.molecule.element_constraint(hit))
        elif self.tool == 'move':
            self._drag = ('select', event.modifiers() & Qt.ShiftModifier)
        elif self.tool == 'draw':
            self._drag = ('draw', hit)
        elif self.tool == 'erase' and hit is not None:
            self._delete([hit])

    def mouseMoveEvent(self, event):
        x, y = event.position().x(), event.position().y()
        if self._press is None:
            cube = self.cube_direction(x, y)
            if cube != self._cube_hover:
                self._cube_hover = cube
                self.update()
            hover = self.atom_at(x, y)
            if hover != self.hover:
                self.hover = hover
                self.update()
            if self.tool == 'draw':
                self._update_preview(x, y, event.modifiers())
            return
        dx, dy = x - self._last[0], y - self._last[1]
        self._last = (x, y)
        button, modifiers = self._press[2:]
        editing = self._drag is not None and self._drag[0] in ('axis', 'move')
        if not self._dragging and np.hypot(x - self._press[0], y - self._press[1]) > CLICK_RADIUS:
            self._dragging = True
            if editing:
                self.molecule.push_undo()
        if editing and not self._dragging:
            return
        left = button == Qt.LeftButton
        if self._drag and self._drag[0] == 'axis':
            _, start, axis, grabbed = self._drag
            (s0, s1), _ = self.project(np.array([start, start + axis]))
            direction = s1 - s0                     # screen pixels per Å along the axis
            press = np.array(self._press[:2])
            t = np.dot((x, y) - press, direction) / max(np.dot(direction, direction), 1e-9)
            moved = self.molecule.move_grabbed(grabbed, t * axis, live=True)
            self.selection, self.arrows_on = moved, moved[0]
        elif button == Qt.MiddleButton or (left and self.tool == 'rotate'
                                         and modifiers & Qt.ShiftModifier):
            self.pan += (dx, dy)
        elif left and self.tool == 'rotate' and modifiers & Qt.ControlModifier:
            # turn in the screen plane, about the view axis, by the angle the
            # cursor sweeps around the centre of the view
            cx, cy = self.width() / 2 + self.pan[0], self.height() / 2 + self.pan[1]
            before = np.arctan2(-(y - dy - cy), x - dx - cx)
            after = np.arctan2(-(y - cy), x - cx)
            turn = (after - before + np.pi) % (2 * np.pi) - np.pi
            self.view_rotation = pg.rotation((0, 0, 1), turn) @ self.view_rotation
        elif button == Qt.RightButton or (left and self.tool in ('rotate', 'erase')):
            self.view_rotation = (pg.rotation((0, 1, 0), dx * 0.01)
                                  @ pg.rotation((1, 0, 0), dy * 0.01) @ self.view_rotation)
        elif self._drag and self._drag[0] == 'move':
            _, start, depth, grabbed, constraint = self._drag
            current = event.modifiers()
            target = self.unproject(x, y, depth)
            if current & Qt.ControlModifier:   # the grabbed atom stays on its element
                target = constraint(target)
            self.selection = self.molecule.move_grabbed(
                grabbed, target - start, live=True,
                in_irrep=True if current & Qt.AltModifier else None)
        elif self._drag and self._drag[0] == 'select':
            self._selection_rectangle = (self._press[:2], (x, y))
        elif self._drag and self._drag[0] == 'draw' and self._drag[1] is not None:
            (start,), _ = self.project(self.molecule.atoms[self._drag[1]].position)
            self._rubber_band = (start, (x, y))
            self._update_preview(x, y, event.modifiers())
        self.update()

    def mouseReleaseEvent(self, event):
        if self._press is None:
            return
        x, y = event.position().x(), event.position().y()
        dragged = self._dragging
        drag, rectangle = self._drag, self._selection_rectangle
        self._press = self._drag = self._rubber_band = self._selection_rectangle = None
        if (event.button() == Qt.RightButton and not dragged
                and (hit := self.atom_at(x, y)) is not None):
            self.atomMenuRequested.emit(hit, event.globalPosition())
            return
        if dragged and drag and drag[0] == 'axis':
            self.molecule.changed()
            self.selectionChanged.emit(self.selection)
        if dragged and drag and drag[0] == 'move':
            self.selection = self.molecule.merge_moved(self.selection)
            self.molecule.changed()
            self.selectionChanged.emit(self.selection)
        elif drag and drag[0] == 'select':
            inside = self.atoms_in_rectangle(*rectangle) if rectangle and dragged else []
            self.set_selection((set(self.selection) if drag[1] else set()) | set(inside))
        elif drag and drag[0] == 'draw':
            start = drag[1]
            position = self._placement(start, x, y, dragged, event.modifiers())
            index = self.molecule.add_atom(self.brush.moved_to(position))
            if index is not None:
                self.set_selection([index])
        self.update()

    def atoms_in_rectangle(self, corner, other):
        """Atoms whose centres lie inside the screen rectangle."""
        if not self.molecule.atoms:
            return []
        screen, _ = self.project(self.molecule.positions)
        lo, hi = np.minimum(corner, other), np.maximum(corner, other)
        inside = np.all((screen >= lo) & (screen <= hi), axis=1)
        hidden = self.hidden_atoms()
        return [int(i) for i in np.where(inside)[0] if i not in hidden]

    def _placement(self, start, x, y, dragged, modifiers):
        """Where the draw tool puts an atom: at the cursor (in the plane through
        the view centre), or bonded to atom ``start``; ctrl snaps it onto a
        symmetry element."""
        if start is None:
            position = self.unproject(x, y, 0.0)
        else:
            position = self._bonded_position(start, (x, y) if dragged else None)
        if modifiers & Qt.ControlModifier:
            position = self.molecule.snap_to_element(position)
        return position

    def _update_preview(self, x, y, modifiers):
        if self.molecule.displacing:
            self._preview = []
        else:
            start = self._drag[1] if self._drag else self.atom_at(x, y)
            dragged = self._drag is not None and start is not None
            self._preview = self.molecule.preview(
                self._placement(start, x, y, dragged, modifiers))
        self.update()

    def keyPressEvent(self, event):         # ctrl changes the draw preview at once
        self._modifier_changed(event)
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        self._modifier_changed(event)
        super().keyReleaseEvent(event)

    def _modifier_changed(self, event):
        if self.tool == 'draw' and event.key() == Qt.Key_Control:
            where = self.mapFromGlobal(self.cursor().pos())
            self._update_preview(where.x(), where.y(), event.modifiers())

    def _bonded_position(self, i, target):
        """Where a new atom bonded to atom i goes: towards ``target`` (screen
        point) if given, else in a sensible direction away from the neighbours."""
        atom = self.molecule.atoms[i]
        bond = covalent_radius(atom.element) + covalent_radius(self.brush.element)
        if target is not None:
            tip = self.unproject(*target, self.depth_of(atom.position))
            return atom.position + bond * pg.unit(tip - atom.position)
        neighbours = [pg.unit(self.molecule.atoms[j].position - atom.position)
                      for j in self.molecule.neighbours(i)]
        right = self.view_rotation.T @ pg.X_AXIS
        up = self.view_rotation.T @ pg.Y_AXIS
        if not neighbours:
            direction = right
        elif len(neighbours) == 1:             # tetrahedral angle, towards screen-up
            u = neighbours[0]
            w = up - np.dot(up, u) * u
            if np.linalg.norm(w) < 1e-3:
                w = right - np.dot(right, u) * u
            direction = cos(TETRAHEDRAL) * u + sin(TETRAHEDRAL) * pg.unit(w)
        else:                                  # away from the neighbours
            away = -np.sum(neighbours, axis=0)
            if np.linalg.norm(away) < 0.2:
                away = np.cross(neighbours[0], neighbours[1])
                if np.linalg.norm(away) < 1e-3:
                    away = np.cross(neighbours[0], up)
            direction = pg.unit(away)
        return atom.position + bond * direction

    def _delete(self, indices):
        self.molecule.delete(indices)
        self.hover = None
        self.set_selection([])

    def delete_hovered_or_selected(self):
        """Del: the atom under the cursor (as in Avogadro), else the selection."""
        if self.hover is not None and self.hover not in self.selection:
            self._delete([self.hover])
        elif self.selection:
            self._delete(self.selection)

    def select_all(self):
        self.set_selection(range(len(self.molecule.atoms)))

    def leaveEvent(self, event):
        self.hover = self._cube_hover = None
        self._preview = []
        self.update()
        super().leaveEvent(event)

    def wheelEvent(self, event):
        self.zoom = float(np.clip(self.zoom * 1.0015 ** event.angleDelta().y(), 5, 600))
        self.update()
