"""Drawing helpers without state: stick outlines, arrows, ball colours, paper."""
from __future__ import annotations

from functools import cache
from math import pi

import numpy as np
from PySide6.QtCore import QByteArray, QDataStream, QPointF, Qt
from PySide6.QtGui import QColor, QImage, QPen, QPixmap, QPolygonF

from .elements import colors


def paper_pixmap(rgb, grain, size=256):
    """Returns the background tile: base colour, noise and horizontal fibres."""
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


def clip_half_plane(points, origin, direction):
    """Returns the part of a polygon (n, 2 or more coordinates) on the side of the line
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
    """Returns the outline of half a stick, from its square end in the middle to its round
    end at the ball, and the part of it in shade.
    Rows: (0 at the middle or 1 at the end, along the stick in units of the cap's reach,
    across in half widths)."""
    t = np.linspace(pi / 2, -pi / 2, CAP_POINTS)
    cap = np.stack([np.ones(CAP_POINTS), np.cos(t), np.sin(t)], axis=1)
    outline = np.vstack([cap, [(0, 0, -1), (0, 0, 1)]])
    return outline, clip_half_plane(outline, np.array([0, 0, SHADE_EDGE]), np.array([0, 0, 1]))


STICK_OUTLINE, STICK_SHADE = _stick_templates()


def stick_polygons(screen, squash, half, rim, overlap):
    """Returns the polygons of m sticks: (rims, bodies, shaded parts),
    each (m, 2, points, 2) for the halves towards the first and the second atom.

    screen: (m, 3, 2), start, middle and end of each stick;
    squash: (m,), short over long axis of its round ends;
    half, rim: half width and rim width in px;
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
    """Returns the QPolygonF of each row of (n, points, 2).
    Qt reads them from one binary stream (count, then x, y as big-endian doubles):
    about 20 times faster than creating every QPointF in Python."""
    n, size = points.shape[:2]
    records = np.empty(n, [('size', '>u4'), ('points', '>f8', (size, 2))])
    records['size'], records['points'] = size, points
    stream = QDataStream(QByteArray(records.tobytes()))
    polygons = [QPolygonF() for _ in range(n)]
    for p in polygons:
        stream >> p
    return polygons


def draw_arrow(painter, a, b, color, width=2.2, head=9.0):
    """Draws an arrow from a to b (screen points) with a head of ``head`` px."""
    length = np.hypot(*(b - a))
    if length < 2:
        return
    u = (b - a) / length
    n = 0.45 * head * np.array([-u[1], u[0]])
    painter.setPen(QPen(color, width, Qt.SolidLine, Qt.RoundCap))
    painter.drawLine(point(a), point(b - u * min(head * 0.6, length / 2)))
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    painter.drawPolygon(QPolygonF([point(b), point(b - u * head + n), point(b - u * head - n)]))


@cache
def ball_colors(element, paper=None):
    """Returns the (lit, shaded) colours of an atom, mixed with the ``paper`` colour if given."""
    lit, shade = (QColor(c) for c in colors(element))
    if paper is not None:
        for c in (lit, shade):
            c.setRgb(*(int((1 - FADE) * own + FADE * other)
                       for own, other in zip(c.getRgb(), paper)))
    return lit, shade
