"""Figures of the view: SVG and PDF (vector), PNG and JPG."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QMarginsF, QRect, QSizeF, Qt
from PySide6.QtGui import QImage, QPageSize, QPainter, QPdfWriter, QPicture
from PySide6.QtSvg import QSvgGenerator

DPI = 96                # the resolution QPicture records at
RASTER_SCALE = 3        # PNG/JPG: pixels per screen pixel (288 dpi)
MARGIN = 12             # px around the drawing


def figure_picture(canvas):
    """Records the view as a figure, as vector commands, and returns it with the
    rectangle it covers (with a margin)."""
    picture = QPicture()
    painter = QPainter(picture)
    painter.setRenderHint(QPainter.Antialiasing)
    canvas.figure = True
    try:
        canvas.draw_scene(painter)
    finally:
        canvas.figure = False
        painter.end()
    # the painted pixels give the extent (QPicture.boundingRect is unreliable)
    image = QImage(canvas.size(), QImage.Format_ARGB32)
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
    m = MARGIN
    return picture, QRect(int(cols.min()) - m, int(rows.min()) - m,
                          int(cols.max() - cols.min()) + 1 + 2 * m,
                          int(rows.max() - rows.min()) + 1 + 2 * m)


def save_figure(canvas, path):
    """Writes the view as a figure, cropped to the drawing;
    the extension picks the format:
    SVG or PDF (vector; no background, PDF: the white page),
    PNG (transparent) or JPG (white),
    rendered at RASTER_SCALE times the screen size."""
    path = str(path)
    picture, rect = figure_picture(canvas)
    suffix = path.lower().rsplit('.', 1)[-1]
    if suffix in ('png', 'jpg', 'jpeg'):
        _save_raster(picture, rect, path, transparent=suffix == 'png')
        return
    if suffix not in ('svg', 'pdf'):
        raise ValueError(f'a figure is .svg, .pdf, .png or .jpg, not {path}')
    device = (_pdf_device if suffix == 'pdf' else _svg_device)(path, rect)
    painter = QPainter(device)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.translate(-rect.topLeft())
    picture.play(painter)
    painter.end()


def _save_raster(picture, rect, path, transparent):
    image = QImage(rect.size() * RASTER_SCALE, QImage.Format_ARGB32_Premultiplied)
    image.fill(Qt.transparent if transparent else Qt.white)
    painter = QPainter(image)
    painter.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing
                           | QPainter.SmoothPixmapTransform)
    painter.scale(RASTER_SCALE, RASTER_SCALE)
    painter.translate(-rect.topLeft())
    picture.play(painter)
    painter.end()
    if not transparent:
        image = image.convertToFormat(QImage.Format_RGB32)
    # the print size, set only now: a QPicture would scale by it
    dots_per_metre = round(DPI * RASTER_SCALE / 0.0254)
    image.setDotsPerMeterX(dots_per_metre)
    image.setDotsPerMeterY(dots_per_metre)
    if not image.save(path, quality=-1 if transparent else 95):
        raise OSError(f'could not write {path}')


def _pdf_device(path, rect):
    # a QPicture scales by the device's resolution against its own: both get DPI,
    # and the page is in points
    device = QPdfWriter(path)
    device.setResolution(DPI)
    device.setPageSize(QPageSize(QSizeF(rect.size()) * 72 / DPI, QPageSize.Point))
    device.setPageMargins(QMarginsF(0, 0, 0, 0))
    device.setCreator('Ocellus')
    return device


def _svg_device(path, rect):
    device = QSvgGenerator()
    device.setFileName(path)
    device.setResolution(DPI)
    device.setSize(rect.size())
    device.setViewBox(QRect(0, 0, rect.width(), rect.height()))
    device.setTitle('Ocellus figure')
    return device
