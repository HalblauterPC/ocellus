"""The view cube (top right) and the x, y, z triad (bottom left) of the canvas."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPen, QPolygonF

from . import pointgroups as pg
from .shapes import point


class ViewCube:
    """A paper cube whose faces are named by the axes they face;
    a click on a face, an edge or a corner looks along it."""

    HALF = 26          # px, half the edge of the view cube (times ui_scale)
    ZONE = 0.55        # face coordinate beyond which a click means an edge or corner
    FACE_NAMES = {(0, 1): 'x', (0, -1): '−x', (1, 1): 'y', (1, -1): '−y',
                  (2, 1): 'z', (2, -1): '−z'}

    def __init__(self, canvas):
        self.canvas = canvas
        self.hover = None       # the direction under the cursor

    def centre(self):
        margin = (self.HALF + 22) * self.canvas.ui_scale
        return np.array([self.canvas.width() - margin, margin])

    def _point_at(self, x, y):
        """Returns the point of the view cube (cube coordinates in [-1, 1]) under the
        screen point, on a face turned to the viewer;
        None if off the cube."""
        h = self.HALF * self.canvas.ui_scale
        q = (np.array([x, y]) - self.centre()) / h * [1, -1]
        r = self.canvas.view_rotation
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

    def direction_at(self, x, y):
        """Returns the face, edge or corner of the view cube under the screen point,
        as a direction with components -1, 0, 1;
        None if off the cube."""
        p = self._point_at(x, y)
        if p is None:
            return None
        return tuple(int(np.sign(c)) if abs(c) > self.ZONE else 0 for c in p)

    def draw(self, painter):
        h, centre = self.HALF * self.canvas.ui_scale, self.centre()
        r, theme = self.canvas.view_rotation, self.canvas.theme

        def screen(p):
            q = r @ p
            return QPointF(centre[0] + h * q[0], centre[1] - h * q[1])

        def face_rectangle(k, sign, lo, hi):
            """Returns the rectangle on face (k, sign) over the face coordinates [lo, hi]²."""
            j, m = [a for a in range(3) if a != k]
            corners = []
            for u, v in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])):
                p = np.zeros(3)
                p[k], p[j], p[m] = sign, u, v
                corners.append(screen(p))
            return QPolygonF(corners)

        faces = [(k, sign) for k in range(3) for sign in (1, -1) if sign * r[2, k] > 1e-3]
        faces.sort(key=lambda f: f[1] * r[2, f[0]])
        line, card = QColor(theme.border), QColor(theme.card)
        hover = self.hover
        for k, sign in faces:
            painter.setPen(QPen(line, 1.2))
            painter.setBrush(card)
            painter.drawPolygon(face_rectangle(k, sign, (-1, -1), (1, 1)))
            if hover is not None and hover[k] == sign:
                j, m = [a for a in range(3) if a != k]
                span = {1: (self.ZONE, 1), -1: (-1, -self.ZONE),
                        0: (-self.ZONE, self.ZONE)}
                lo = (span[hover[j]][0], span[hover[m]][0])
                hi = (span[hover[j]][1], span[hover[m]][1])
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(theme.active))
                painter.drawPolygon(face_rectangle(k, sign, lo, hi))
            painter.setPen(QPen(QColor(theme.line), 1))
            painter.setBrush(Qt.NoBrush)
            z = self.ZONE
            painter.drawPolygon(face_rectangle(k, sign, (-z, -z), (z, z)))
            middle = np.zeros(3)
            middle[k] = sign
            painter.setPen(QColor(theme.ink if sign * r[2, k] > 0.35 else theme.muted))
            painter.setFont(QFont('DejaVu Serif', round(10 * self.canvas.ui_scale), italic=True))
            at = screen(middle)
            painter.drawText(QRectF(at.x() - 20, at.y() - 10, 40, 20), Qt.AlignCenter,
                             self.FACE_NAMES[(k, sign)])


def draw_triad(canvas, painter):
    """Draws the coordinate axes x, y, z in the bottom left corner, ink on paper."""
    length = 22 * canvas.ui_scale
    origin = np.array([34 * canvas.ui_scale, canvas.height() - 52 * canvas.ui_scale])
    r = canvas.view_rotation
    painter.setFont(QFont('DejaVu Serif', round(10 * canvas.ui_scale), italic=True))
    for k in sorted(range(3), key=lambda k: r[2, k]):         # back to front
        v = r[:, k]
        end = origin + length * np.array([v[0], -v[1]])
        color = QColor(canvas.theme.ink if v[2] > -0.2 else canvas.theme.muted)
        painter.setPen(QPen(color, 1.5, Qt.SolidLine, Qt.RoundCap))
        painter.drawLine(point(origin), point(end))
        label = end + 8 * canvas.ui_scale * pg.unit(np.array([v[0], -v[1]]) + 1e-9)
        painter.drawText(QRectF(label[0] - 8, label[1] - 8, 16, 16), Qt.AlignCenter, 'xyz'[k])
