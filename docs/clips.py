"""The README clips, made by driving the real window without a display:

    .venv/bin/python docs/clips.py [ferrocene] [stretch]

(offscreen, on a 1920 x 1200 screen so menus open where they would, with fresh
settings).
Writes docs/ferrocene.gif and docs/stretch.gif (ffmpeg needed).  Mouse events
go to the canvas as a user's would; buttons are triggered directly with the
cursor moved onto them.  Menus and drop-downs really open: offscreen they are
windows of their own, so each frame pastes them in where they sit.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QApplication, QToolBar, QToolButton

from ocellus.app import MainWindow
from ocellus.theme import DARK, LIGHT

HERE = Path(__file__).resolve().parent
SIZE = (1200, 720)          # window
SCALE = 0.72                # frames
FPS = 12


class Film:
    def __init__(self, app, window):
        self.app, self.window = app, window
        self.frames = []
        self.cursor = QPointF(SIZE[0] * 0.3, SIZE[1] * 0.5)    # window coordinates
        self.caption = ''
        self.popups = []            # open menus and drop-down lists, pasted into frames

    # ----------------------------------------------------------------- frames
    def shoot(self, count=1):
        timer = self.window._refresh_timer         # the panel follows edits on a timer
        if timer.isActive():
            timer.stop()
            self.window.panel.refresh()
        self.app.processEvents()
        image = self.window.grab().toImage().convertToFormat(QImage.Format_RGB32)
        p = QPainter(image)
        p.setRenderHint(QPainter.Antialiasing)
        origin = self.window.mapToGlobal(QPoint(0, 0))
        for popup in self.popups:
            if popup.isVisible():
                p.drawPixmap(popup.pos() - origin, popup.grab())
        if self.caption:
            p.setFont(QFont('DejaVu Sans', 17))
            width = p.fontMetrics().horizontalAdvance(self.caption) + 40
            box = QRectF(24, image.height() - 70, width, 46)
            p.setPen(Qt.NoPen)
            theme = self.window.theme          # inverted, to stand out in both themes
            fill = QColor(theme.ink)
            fill.setAlpha(225)
            p.setBrush(fill)
            p.drawRoundedRect(box, 10, 10)
            p.setPen(QColor(theme.card))
            p.drawText(box, Qt.AlignCenter, self.caption)
        arrow = QPainterPath()
        x, y = self.cursor.x(), self.cursor.y()
        for dx, dy in ((0, 0), (0, 22), (6, 17), (10, 26), (14, 24), (10, 15), (17, 15)):
            (arrow.moveTo if not dx and not dy else arrow.lineTo)(x + dx, y + dy)
        arrow.closeSubpath()
        p.setPen(QPen(QColor('white'), 1.6))
        p.setBrush(QColor('black'))
        p.drawPath(arrow)
        p.end()
        image = image.scaledToWidth(round(SIZE[0] * SCALE), Qt.SmoothTransformation)
        self.frames += [image] * count

    def say(self, text, hold=8):
        self.caption = text
        self.shoot(hold)

    # ------------------------------------------------------------------ mouse
    def in_window(self, widget, point):
        return QPointF(widget.mapTo(self.window, QPoint(round(point[0]), round(point[1]))))

    def glide(self, target, steps=8, on=None, buttons=Qt.NoButton, modifiers=Qt.NoModifier):
        """Move the cursor to ``target`` (window coordinates); with ``on`` (the
        canvas) the moves are sent to it, as hover or drag."""
        start = np.array([self.cursor.x(), self.cursor.y()])
        end = np.array([target.x(), target.y()])
        for t in np.linspace(0, 1, steps + 1)[1:]:
            t = 0.5 - 0.5 * np.cos(np.pi * t)
            q = start + t * (end - start)
            self.cursor = QPointF(*q)
            if on is not None:
                local = QPointF(on.mapFrom(self.window, self.cursor.toPoint()))
                on.mouseMoveEvent(QMouseEvent(QEvent.MouseMove, local, local, Qt.NoButton,
                                              buttons, modifiers))
            self.shoot()

    def to_widget(self, widget, steps=8):
        centre = widget.rect().center()
        self.glide(self.in_window(widget, (centre.x(), centre.y())), steps)

    def at_global(self, point):
        return QPointF(point - self.window.mapToGlobal(QPoint(0, 0)))

    def open_menu(self, button, menu):
        """Move onto ``button`` and open its menu below it."""
        self.to_widget(button)
        menu.popup(button.mapToGlobal(QPoint(0, button.height())))
        self.popups.append(menu)
        self.shoot(4)

    def hover_action(self, menu, text, steps=8, hold=4):
        """Move onto the menu entry starting with ``text`` and highlight it;
        a fly-out opens.  Returns the action."""
        action = next(a for a in menu.actions() if a.text().startswith(text))
        rect = menu.actionGeometry(action)
        self.glide(self.at_global(menu.pos() + rect.center()), steps)
        menu.setActiveAction(action)
        if action.menu() is not None:
            action.menu().popup(menu.pos() + rect.topRight())
            self.popups.append(action.menu())
        self.shoot(hold)
        return action

    def close_popups(self):
        for popup in reversed(self.popups):
            popup.hide()
        self.popups = []

    def pick_in_box(self, box, text, hold=6):
        """Open a drop-down, move onto ``text``, choose it."""
        self.to_widget(box)
        box.showPopup()
        popup = box.view().window()
        self.popups.append(popup)
        self.shoot(4)
        row = box.findText(text)
        view = box.view()
        rect = view.visualRect(view.model().index(row, 0))
        self.glide(self.at_global(view.viewport().mapToGlobal(rect.center())), 8)
        view.setCurrentIndex(view.model().index(row, 0))
        self.shoot(hold)
        box.hidePopup()
        self.popups = []
        box.setCurrentIndex(row)
        box.activated.emit(row)

    def click_canvas(self, point, modifiers=Qt.NoModifier, steps=10):
        canvas = self.window.canvas
        self.glide(self.in_window(canvas, point), steps, on=canvas, modifiers=modifiers)
        local = QPointF(*point)
        for kind in (QEvent.MouseButtonPress, QEvent.MouseButtonRelease):
            event = QMouseEvent(kind, local, local, Qt.LeftButton,
                                Qt.LeftButton if kind == QEvent.MouseButtonPress
                                else Qt.NoButton, modifiers)
            (canvas.mousePressEvent if kind == QEvent.MouseButtonPress
             else canvas.mouseReleaseEvent)(event)
        self.shoot(4)

    def drag_canvas(self, start, end, button=Qt.LeftButton, steps=16):
        canvas = self.window.canvas
        self.glide(self.in_window(canvas, start), 8, on=canvas)
        local = QPointF(*start)
        canvas.mousePressEvent(QMouseEvent(QEvent.MouseButtonPress, local, local, button,
                                           button, Qt.NoModifier))
        self.shoot(2)
        self.glide(self.in_window(canvas, end), steps, on=canvas, buttons=button)
        local = QPointF(*end)
        canvas.mouseReleaseEvent(QMouseEvent(QEvent.MouseButtonRelease, local, local, button,
                                             Qt.NoButton, Qt.NoModifier))
        self.shoot(4)

    # ------------------------------------------------------------------- save
    def save(self, name):
        folder = Path(tempfile.mkdtemp())
        for k, image in enumerate(self.frames):
            image.save(str(folder / f'{k:04d}.png'))
        out = HERE / name
        subprocess.run(
            ['ffmpeg', '-v', 'error', '-y', '-framerate', str(FPS), '-i', str(folder / '%04d.png'),
             # stats_mode=full: diff leaves out the colours of what never moves (the Fe atom)
             '-vf', 'split[a][b];[a]palettegen=max_colors=256:stats_mode=full[p];'
                    '[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle',
             '-loop', '0', str(out)], check=True)
        shutil.rmtree(folder)
        print(f'{out}: {len(self.frames)} frames, {out.stat().st_size / 1e6:.1f} MB')


def open_window(theme):
    window = MainWindow()
    window.apply_theme(theme)
    window.resize(*SIZE)
    window.show()
    return window


def toolbar_widget(window, action):
    return window.findChild(QToolBar).widgetForAction(action)


def ferrocene(app):
    """An empty molecule, D5d, then Fe, one C and one H: 21 atoms; Relax."""
    window = open_window(LIGHT)
    film = Film(app, window)
    canvas, molecule = window.canvas, window.molecule
    window.new_molecule()
    film.say('Ferrocene in a few clicks', 10)
    film.caption = 'describe in ▾: force a group'
    film.open_menu(window.panel.group_button, window.panel.group_menu)
    family = film.hover_action(window.panel.group_menu, 'Dnd').menu()
    film.hover_action(family, 'D5d', hold=8)
    film.close_popups()
    window.choose_group('D5d')
    film.say('D5d: the empty molecule is locked, ready for atoms', 6)
    # look straight onto a σd plane (it contains z and (cos 18°, sin 18°, 0)), so that
    # a click lands on it
    e1 = np.array([np.cos(np.pi / 10), np.sin(np.pi / 10), 0.0])
    e2 = np.array([0.0, 0.0, 1.0])
    canvas.view_rotation = np.array([e1, e2, np.cross(e1, e2)])
    canvas.view_centre = np.zeros(3)
    canvas.pan = np.zeros(2)
    canvas.zoom = 95.0
    film.shoot(12)

    def screen(position):
        (s,), _ = canvas.project(np.array([position], float))
        return s

    for label, where, text in (
            ('Fe', [0, 0, 0], 'Draw Fe; Ctrl-click snaps it onto the centre'),
            ('C', [1.15, 0.37, 1.7], 'Draw C; Ctrl-click on a mirror plane: 10 carbons'),
            ('H', [2.15, 0.70, 1.75], 'Draw H; Ctrl-click on the same plane: 10 hydrogens')):
        film.to_widget(window.brush_box, 6)
        window.brush_box.setCurrentText(label)
        film.say(text, 4)
        film.click_canvas(screen(np.array(where) @ np.eye(3)), Qt.ControlModifier)
        film.say(text, 8)
    film.to_widget(toolbar_widget(window, window.relax_action))
    window.relax()
    film.say(f'Relax: bond lengths and angles by rule of thumb, still D5d '
             f'({len(molecule.atoms)} atoms)', 12)
    window.tool_actions['rotate'].setChecked(True)
    centre = np.array([canvas.width() / 2, canvas.height() / 2])
    film.caption = 'Turn the view; the Qray block on the right has 3 unique atoms'
    film.drag_canvas(centre + (-60, -20), centre + (40, 60), steps=20)
    film.shoot(24)
    film.save('ferrocene.gif')
    window.close()


def stretch(app):
    """Ferrocene, Displace with the lock, A2u for the H orbit: the asymmetric C-H stretch
    (one ring's hydrogens move out, the other's in).  In dark mode."""
    window = open_window(DARK)
    film = Film(app, window)
    canvas, molecule = window.canvas, window.molecule
    window.new_molecule()
    film.say('The asymmetric C–H stretch of ferrocene', 10)
    examples = next(b for b in window.findChildren(QToolButton) if b.text().startswith('Examples'))
    film.open_menu(examples, examples.menu())
    film.hover_action(examples.menu(), 'Ferrocene', hold=6)
    film.close_popups()
    window.load_preset('Ferrocene, staggered (D5d)')
    x = molecule.positions
    h = next(i for i, a in enumerate(molecule.atoms) if a.element == 'H' and x[i][2] > 0)
    c = min((i for i, a in enumerate(molecule.atoms) if a.element == 'C'),
            key=lambda i: np.linalg.norm(x[i] - x[h]))
    # the C-H bond to drag points right in the screen plane; seen from 15° above the rings
    right = (x[h] - x[c]) / np.linalg.norm(x[h] - x[c])
    z, tilt = np.array([0.0, 0.0, 1.0]), np.pi / 12
    towards = np.cos(tilt) * np.cross(right, z) + np.sin(tilt) * z
    canvas.view_rotation = np.array([right, np.cross(towards, right), towards])
    canvas.fit()
    film.shoot(6)
    film.to_widget(toolbar_widget(window, window.displace_action))
    window.displace_action.trigger()
    film.say('Displace: this geometry becomes the reference', 8)
    film.to_widget(toolbar_widget(window, window.lock_action))
    window.lock_action.trigger()
    film.say('Lock: an atom moves with its orbit, inside one irrep', 10)
    window.panel.refresh()
    tree = window.panel.tree
    item = next(window.panel._items[i] for i in sorted(window.panel._items)
                if molecule.atoms[i].element == 'H' and window.panel._items[i].parent() is None)
    box = tree.itemWidget(item, tree.columnCount() - 1)
    film.caption = 'Γ ▾: the irreps the hydrogens can move in'
    film.pick_in_box(box, 'A2u')
    film.say('A2u: the two rings move oppositely', 6)
    start = molecule.positions[h]
    end = start + 0.17 * right     # the C-H sticks stay
    (s0, s1), _ = canvas.project(np.array([start, end]))
    film.caption = 'Drag one H out: its ring follows, the other ring comes in'
    film.drag_canvas(s0, s1, steps=20)
    film.say(f'{molecule.analysis().description_group}: the scan export writes the '
             'reference and this direction', 30)
    film.save('stretch.gif')
    window.close()


def main():
    scratch = Path(tempfile.mkdtemp())
    (scratch / 'screen.json').write_text(json.dumps({'screens': [
        {'name': 'clip', 'x': 0, 'y': 0, 'width': 1920, 'height': 1200,
         'logicalDpi': 96, 'logicalBaseDpi': 96, 'dpr': 1}]}))
    os.environ['QT_QPA_PLATFORM'] = f'offscreen:configfile={scratch / "screen.json"}'
    os.environ['XDG_CONFIG_HOME'] = str(scratch)          # fresh settings
    app = QApplication(sys.argv)
    clips = {'ferrocene': ferrocene, 'stretch': stretch}
    for name in sys.argv[1:] or clips:
        clips[name](app)


if __name__ == '__main__':
    main()
