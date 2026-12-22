"""Colours and the Qt style sheet.  All colours of the program live here."""
from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPalette, QPen, QPixmap


@dataclass(frozen=True)
class Theme:
    name: str
    paper: tuple            # RGB of the canvas background (with paper grain)
    grain: float            # strength of the paper grain
    window: str             # panel background
    card: str               # cards, tables and text fields
    bar: str                # toolbar and table headers
    ink: str                # text
    border: str             # strong frames (focused fields)
    line: str               # quiet 1-px lines between areas
    hover: str              # hover pill background
    active: str             # checked buttons
    outline: str            # rims of balls and sticks
    muted: str              # secondary text
    accent: str             # selection and hover rings
    selection: str          # selected table rows
    error: str
    plane_fill: tuple       # RGBA of mirror planes
    plane_grid: tuple       # RGBA of their grid
    axis: str               # rotation axes
    axis_marker: str        # fill of Cn markers (n > 2)
    marker: str             # fill of C2 and inversion markers


LIGHT = Theme(       # cream paper, black ink
    name='light', paper=(246, 241, 230), grain=1.0,
    window='#f4efe5', card='#fbf8f1', bar='#efe9dd', ink='#1d1b18', border='#8c8273',
    line='#e0d8c8', hover='#e9e2d4', active='#ded4c1',
    outline='#151515', muted='#5d5444', accent='#2f6fde',
    selection='#dbe6fb', error='#b5241f', plane_fill=(38, 64, 104, 78),
    plane_grid=(12, 22, 40, 70), axis='#1d2a3a', axis_marker='#f2c14e', marker='#fbf7ee',
)

DARK = Theme(        # warm charcoal paper, soft borders, off-white ink
    name='dark', paper=(31, 30, 28), grain=0.6,
    window='#1f1e1c', card='#252421', bar='#1b1a18', ink='#e6e1d6', border='#6a645a',
    line='#34312d', hover='#2e2c29', active='#3a3732',
    outline='#0d0c0b', muted='#9c968a', accent='#7aa2f7',
    selection='#2f3a52', error='#e0675f', plane_fill=(150, 180, 230, 55),
    plane_grid=(200, 215, 240, 45), axis='#c8d3e2', axis_marker='#e3b341', marker='#2a2926',
)
THEMES = {t.name: t for t in (LIGHT, DARK)}


def system_theme():
    """Returns DARK if the desktop prefers a dark colour scheme."""
    scheme = QGuiApplication.styleHints().colorScheme()
    return DARK if scheme == Qt.ColorScheme.Dark else LIGHT


def palette(theme):
    """Returns the Qt palette, so that widgets without a style rule follow the theme too
    (otherwise a dark desktop theme gives light text on light paper)."""
    p = QPalette()
    roles = {
        QPalette.Window: theme.window, QPalette.WindowText: theme.ink,
        QPalette.Base: theme.card, QPalette.AlternateBase: theme.bar,
        QPalette.Text: theme.ink, QPalette.Button: theme.card,
        QPalette.ButtonText: theme.ink, QPalette.ToolTipBase: theme.card,
        QPalette.ToolTipText: theme.ink, QPalette.Highlight: theme.selection,
        QPalette.HighlightedText: theme.ink, QPalette.PlaceholderText: theme.muted,
        QPalette.Link: theme.accent,
    }
    for role, color in roles.items():
        p.setColor(role, QColor(color))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, QColor(theme.muted))
    return p


def _icons(t):
    """Returns the paths of chevrons and a check mark in the theme's colours,
    as small SVG files (Qt style sheets take images only from files)."""
    folder = Path(tempfile.gettempdir()) / 'ocellus-icons'
    folder.mkdir(exist_ok=True)
    shapes = {
        'down': 'M3 6 L8 11 L13 6', 'right': 'M6 3 L11 8 L6 13',
        'check': 'M3.5 8.5 L6.5 11.5 L12.5 4.5',
        'tick': 'M3.5 8.5 L6.5 11.5 L12.5 4.5',
    }
    paths = {}
    for name, d in shapes.items():
        color = {'check': t.card, 'tick': t.ink}.get(name, t.muted)
        path = folder / f'{name}-{color.lstrip("#")}.svg'
        if not path.exists():
            path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16">'
                            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.8" '
                            f'stroke-linecap="round" stroke-linejoin="round"/></svg>')
        paths[name] = path.as_posix()
    return paths


def thin_line(color):
    """Returns a background that shows as a line in the middle of a wide,
    easily grabbed handle."""
    stops = ((0, 'transparent'), (0.4, 'transparent'), (0.41, color), (0.59, color),
             (0.6, 'transparent'), (1, 'transparent'))
    return ('qlineargradient(x1:0, y1:0, x2:0, y2:1, '
            + ', '.join(f'stop:{at} {c}' for at, c in stops) + ')')


def stylesheet(t, scale=1.0):
    """Returns the style sheet, flat: areas differ by shade and 1-px lines;
    one corner radius;
    hover pills.
    ``scale`` multiplies every font size (Ctrl +/-)."""
    def px(size):
        return f'{round(size * scale)}px'
    icon = _icons(t)
    return f"""
* {{ font-size: {px(13)}; }}
QMainWindow, QWidget#panel {{ background: {t.window}; }}
QSplitter::handle {{ background: {t.line}; width: 1px; }}
QSplitter#sections::handle {{ background: {thin_line(t.border)}; }}
QSplitter#sections::handle:hover {{ background: {thin_line(t.accent)}; }}
QSplitter#sections::handle:disabled {{ background: transparent; }}
QToolBar {{ background: {t.bar}; border: none; border-bottom: 1px solid {t.line};
           spacing: 2px; padding: 4px 8px; }}
QToolBar QToolButton {{ background: transparent; border: none; border-radius: 6px;
           padding: 4px 9px; color: {t.ink}; }}
QToolBar QToolButton:hover {{ background: {t.hover}; }}
QToolBar QToolButton:checked {{ background: {t.active}; font-weight: 600; }}
QToolBar QToolButton::menu-indicator {{ image: none; width: 0; }}
QToolBar::separator {{ background: {t.line}; width: 1px; margin: 5px 6px; }}
QLabel {{ color: {t.ink}; }}
QLabel#group {{ font-family: 'DejaVu Serif'; font-size: {px(32)}; }}
QLabel#sub {{ color: {t.muted}; font-size: {px(12)}; }}
QLabel#caption {{ color: {t.muted}; font-size: {px(11)}; font-weight: 600; letter-spacing: 1px; }}
QFrame#card {{ background: {t.card}; border: 1px solid {t.line}; border-radius: 8px; }}
QTableWidget, QTreeWidget {{ background: {t.card}; color: {t.ink}; border: 1px solid {t.line};
               border-radius: 8px; gridline-color: {t.line}; outline: 0;
               selection-background-color: {t.active}; selection-color: {t.ink};
               font-size: {px(12)}; }}
QTreeWidget::item {{ padding: 3px 0; }}
QTreeWidget::item:hover {{ background: {t.hover}; }}
QTreeWidget::item:selected {{ background: {t.active}; color: {t.ink}; }}
QTreeView::branch {{ background: transparent; }}
QTreeView::branch:has-children:closed {{ image: url({icon['right']}); }}
QTreeView::branch:has-children:open {{ image: url({icon['down']}); }}
QHeaderView {{ background: transparent; }}
QHeaderView::section {{ background: transparent; color: {t.muted}; border: none;
               border-bottom: 1px solid {t.line}; padding: 4px; font-weight: 600;
               font-size: {px(12)}; }}
QTableCornerButton::section {{ background: transparent; border: none; }}
QPlainTextEdit {{ background: {t.card}; color: {t.ink}; border: 1px solid {t.line};
               border-radius: 8px; font-family: 'DejaVu Sans Mono'; font-size: {px(12)};
               padding: 4px; }}
QPushButton {{ background: transparent; color: {t.ink}; border: 1px solid {t.line};
              border-radius: 6px; padding: 3px 10px; }}
QPushButton:hover {{ background: {t.hover}; }}
QPushButton:disabled {{ color: {t.muted}; }}
QComboBox, QDoubleSpinBox {{ background: {t.card}; color: {t.ink}; border: 1px solid {t.line};
              border-radius: 6px; padding: 2px 6px; }}
QComboBox:hover, QDoubleSpinBox:hover {{ border-color: {t.border}; }}
QComboBox:focus, QDoubleSpinBox:focus {{ border-color: {t.border}; }}
QComboBox:disabled {{ color: {t.muted}; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox::down-arrow {{ image: url({icon['down']}); width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{ background: {t.card}; color: {t.ink}; border: 1px solid {t.line};
              selection-background-color: {t.active}; selection-color: {t.ink}; outline: 0; }}
QToolButton#groups {{ background: {t.card}; color: {t.ink}; border: 1px solid {t.line};
              border-radius: 6px; padding: 2px 8px; text-align: left; }}
QToolButton#groups:hover {{ border-color: {t.border}; }}
QToolButton#groups::menu-indicator {{ image: none; width: 0; }}
QToolButton#site {{ border: none; padding: 0 2px; color: {t.ink}; }}
QToolButton#site:hover {{ background: {t.hover}; border-radius: 4px; }}
QToolButton#site::menu-indicator {{ image: none; width: 0; }}
QMenu::right-arrow {{ image: url({icon['right']}); width: 12px; height: 12px; }}
QCheckBox {{ color: {t.ink}; spacing: 6px; }}
QCheckBox::indicator {{ width: 13px; height: 13px; border: 1px solid {t.border};
              border-radius: 4px; background: {t.card}; }}
QCheckBox::indicator:checked {{ background: {t.ink}; border-color: {t.ink};
              image: url({icon['check']}); }}
QMenu {{ background: {t.card}; color: {t.ink}; border: 1px solid {t.line}; border-radius: 8px;
         padding: 4px; }}
QMenu::item {{ padding: 5px 22px 5px 12px; border-radius: 5px; }}
QMenu::item:selected {{ background: {t.hover}; }}
QMenu::separator {{ height: 1px; background: {t.line}; margin: 4px 8px; }}
QMenu::indicator {{ width: 13px; height: 13px; left: 4px; }}
QMenu::indicator:checked {{ image: url({icon['tick']}); }}
QStatusBar {{ background: {t.window}; color: {t.muted}; border-top: 1px solid {t.line}; }}
QToolTip {{ background: {t.card}; color: {t.ink}; border: 1px solid {t.line}; padding: 4px; }}
QScrollBar:vertical {{ background: transparent; width: 9px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 9px; margin: 2px; }}
QScrollBar::handle {{ background: {t.line}; border-radius: 3px; min-height: 24px;
              min-width: 24px; }}
QScrollBar::handle:hover {{ background: {t.border}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
QTableWidget#characters {{ font-size: {px(11)}; }}
QTableWidget#characters QHeaderView::section {{ padding: 2px 3px; font-size: {px(11)}; }}
QToolButton#section {{ border: none; color: {t.muted}; font-size: {px(11)}; font-weight: 600;
              letter-spacing: 1px; padding: 0; }}
QToolButton#section:hover {{ color: {t.ink}; }}
"""


def lock_pixmap(color, size=16, ratio=2.0):
    """Returns a padlock in one colour: an arc over a rounded body with a keyhole."""
    pixmap = QPixmap(round(size * ratio), round(size * ratio))
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(Qt.transparent)
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.Antialiasing)
    ink = QColor(color)
    s = size / 16
    p.setPen(QPen(ink, 1.8 * s))
    p.setBrush(Qt.NoBrush)
    p.drawArc(QRectF(4.5 * s, 1.5 * s, 7 * s, 9 * s), 0, 180 * 16)     # shackle
    for x in (4.5, 11.5):                                              # shackle legs
        p.drawLine(QPointF(x * s, 6 * s), QPointF(x * s, 8 * s))
    p.setPen(Qt.NoPen)
    p.setBrush(ink)
    p.drawRoundedRect(QRectF(2.5 * s, 7.5 * s, 11 * s, 7.5 * s), 1.5 * s, 1.5 * s)   # body
    p.setCompositionMode(QPainter.CompositionMode_Clear)
    p.drawEllipse(QRectF(7 * s, 9.5 * s, 2 * s, 2 * s))                          # keyhole
    p.drawRect(QRectF(7.6 * s, 11 * s, 0.8 * s, 2 * s))
    p.end()
    return pixmap
