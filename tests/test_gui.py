"""The window without a display: keys, themes, the character table, bond sticks."""
import os

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
QtWidgets = pytest.importorskip('PySide6.QtWidgets')
QtCore = pytest.importorskip('PySide6.QtCore')
QtGui = pytest.importorskip('PySide6.QtGui')

from ocellus import pointgroups as pg  # noqa: E402
from ocellus.app import MainWindow  # noqa: E402
from ocellus.elements import Atom, ball_radius  # noqa: E402
from ocellus.figure import figure_picture, save_figure  # noqa: E402
from ocellus.theme import DARK, LIGHT  # noqa: E402


@pytest.fixture(scope='module')
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path))     # fresh settings
    w = MainWindow()
    w.resize(1200, 800)
    w.show()
    app.processEvents()
    return w


def test_select_all_and_delete_selection(window):
    window.load_preset('Water (C2v)')
    window.canvas.select_all()
    assert window.canvas.selection == [0, 1, 2]
    window.canvas.delete_hovered_or_selected()
    assert window.molecule.atoms == []


def test_delete_deletes_the_hovered_atom_first(window):
    window.load_preset('Water (C2v)')
    window.canvas.set_selection([0])
    window.canvas.hover = 2
    window.canvas.delete_hovered_or_selected()
    assert [a.label for a in window.molecule.atoms] == ['O', 'H']


def test_themes_switch(window):
    for theme in (DARK, LIGHT):
        window.apply_theme(theme)
        assert window.canvas.theme is theme
        window.canvas.grab()          # paints without error


@pytest.mark.parametrize('name', ['C1', 'Cs', 'C2v', 'D6h', 'Td', 'Oh', 'Ih', 'S8', 'D8d'])
def test_character_table_fills(window, name):
    window.panel._fill_character_table(name)
    table = window.panel.character_table
    assert table.rowCount() == len(pg.character_table(name))
    assert table.columnCount() == len(pg.conjugacy_classes(name)) + 1


def test_sticks_end_on_the_ball_surfaces(window):
    canvas, molecule = window.canvas, window.molecule

    def sticks(distance, view):
        molecule.set_atoms([Atom('C', None, [0, 0, 0]), Atom('H', None, [distance, 0, 0])])
        canvas.view_rotation, canvas.view_centre = view, np.zeros(3)
        return canvas.visible_sticks(molecule.positions, [(0, 1)])

    _, ((start, _, end),), squash, _ = sticks(1.09, np.eye(3))      # along the screen x axis
    assert squash == [0]                  # in the screen plane: the round end is seen edge-on
    trim = [np.sqrt(ball_radius(e) ** 2 - 0.105 ** 2) for e in ('C', 'H')]
    centre = canvas.project([0, 0, 0])[0][0][0]
    assert np.isclose((start[0] - centre) / canvas.zoom, trim[0])
    assert np.isclose((end[0] - centre) / canvas.zoom, 1.09 - trim[1])
    tilted = pg.rotation([0, 1, 0], np.pi / 3)                      # by 60°: cos 30° = sin 60°
    assert np.isclose(sticks(1.09, tilted)[2], np.sin(np.pi / 3))
    assert len(sticks(0.3, np.eye(3))[0]) == 0                      # hidden by the balls


def test_hydrogen_bonds_are_dotted(window):
    """Dots in the theme's colour between H and the other O, no stick there."""
    window.load_preset('Water dimer (Cs)')
    gui = pytest.importorskip('PySide6.QtGui')
    canvas, molecule = window.canvas, window.molecule
    canvas.view_rotation = pg.rotation([1, 0, 0], np.pi / 2)        # O-O in the screen plane
    canvas.fit()
    drawn = []
    canvas._draw_dots = lambda painter, centres, color: drawn.append((centres, color))
    canvas.grab()
    (h, o), = molecule.weak_bonds()
    (centres, color), = drawn
    ends, _ = canvas.project(molecule.positions[[h, o]])
    along = (centres - ends[0]) @ (ends[1] - ends[0]) / np.sum((ends[1] - ends[0]) ** 2)
    assert len(centres) >= 3 and (0 < along).all() and (along < 1).all()
    assert color.name() == gui.QColor(window.theme.muted).name()


def test_qt_reads_the_polygons_as_given():
    from ocellus.shapes import qt_polygons
    points = np.random.default_rng(0).normal(0, 1e3, (4, 5, 2))
    read = [[(p.x(), p.y()) for p in polygon] for polygon in qt_polygons(points)]
    assert np.array_equal(read, points)


# ------------------------------------------------- group list, displacement mode
def test_group_list_offers_every_group_and_forces(window):
    window.new_molecule()
    window.panel.refresh()

    def names(menu):
        found = set()
        for action in menu.actions():
            if action.menu():
                found |= names(action.menu())
            elif action.data():
                found.add(action.data())
        return found
    assert names(window.panel.group_menu) == set(pg.group_names())
    families = pg.group_families()
    assert families['Dnd'][:3] == ['D2d', 'D3d', 'D4d'] and 'Oh' in families['cubic, icosahedral']
    assert sum(len(v) for v in families.values()) == len(pg.group_names())
    window.choose_group('Oh')
    window.panel.refresh()
    assert window.molecule.locked_group == 'Oh' and window.lock_action.isChecked()
    assert window.panel.group_label.text().startswith('O')


def test_displacement_mode_flow(window, tmp_path, monkeypatch):
    from ocellus.io import BOHR, read_xyz
    window.load_preset('Water (C2v)')
    window.lock_action.setChecked(True)
    window.displace_action.setChecked(True)
    molecule = window.molecule
    assert molecule.displacing and molecule.irrep_lock
    window.panel.refresh()
    tree = window.panel.tree
    column = tree.columnCount() - 1
    tops = [tree.topLevelItem(r) for r in range(tree.topLevelItemCount())]
    assert len(tops) == 2                                  # orbits: O, the H pair
    assert all(tree.itemWidget(item, column) is not None for item in tops)
    k = int(molecule.reference_analysis().orbit[1])
    molecule.set_irrep(k, 'B2')
    molecule.move_atom(1, molecule.atoms[1].position + [0.0, 0.08, 0.05])
    assert molecule.analysis().description_group == 'Cs'
    window.canvas.grab()                                   # shadows and arrows paint
    reference = [a.position.copy() for a in molecule.reference]
    for kind in ('along', 'towards'):
        path = tmp_path / f'{kind}.inp'
        monkeypatch.setattr(QtWidgets.QFileDialog, 'getSaveFileName',
                            lambda *a, p=path: (str(p), ''))
        window.save_scan(kind)
        at = read_xyz((tmp_path / f'{kind}-at.xyz').read_text())
        second = read_xyz((tmp_path / f'{kind}-{kind}.xyz').read_text())
        assert [a.label for a in at] == [a.label for a in second]
        x0 = np.array([a.position for a in at])
        x1 = np.array([a.position for a in second])
        d = x1 if kind == 'along' else x1 - x0
        # oracle: the drawn displacement lengths (frame-independent), and λ in bohr
        drawn = np.linalg.norm(molecule.displacement, axis=1)
        assert np.allclose(np.sort(np.linalg.norm(d, axis=1)), np.sort(drawn), atol=1e-5)
        text = path.read_text()
        assert f'{kind:<8} file {kind}-{kind}.xyz' in text
        assert f'to {drawn.sum() / BOHR:.6g}' in text
    window.displace_action.setChecked(False)
    assert not molecule.displacing
    assert np.allclose([a.position for a in molecule.atoms], reference)


def test_orbit_tree(window):
    window.load_preset('Methane (Td)')
    window.panel.refresh()
    tree = window.panel.tree
    assert tree.topLevelItemCount() == 2                   # C, the H4 orbit
    h = tree.topLevelItem(1)
    assert h.childCount() == 3 and not h.isExpanded() and h.text(0).endswith('×4')
    window.panel.expand_all.setChecked(True)
    assert h.isExpanded()
    window.panel.expand_all.setChecked(False)
    h.setSelected(True)                                    # select the orbit's row
    atom = h.data(0, QtCore.Qt.UserRole)
    assert window.canvas.selection == [atom]
    window.canvas.grab()
    assert len(window.canvas._orbit_mates) == 3            # its images get a ring


@pytest.mark.parametrize('style', ['faded', 'translucent', 'same', 'hidden'])
def test_image_styles_paint(window, style):
    window.load_preset('Benzene (D6h)')
    window._set_image_style(style)
    assert not window.canvas.grab().isNull()


def test_asymmetric_unit_only(window):
    """Benzene (D6h): one C and one H stay; images can't be picked or boxed."""
    window.load_preset('Benzene (D6h)')
    canvas, molecule = window.canvas, window.molecule
    window._set_image_style('hidden')
    unique = set(molecule.analysis().unique)
    assert len(unique) == 2 and canvas.hidden_atoms() == set(range(12)) - unique
    big = 10 * max(canvas.width(), canvas.height())
    assert set(canvas.atoms_in_rectangle((-big, -big), (big, big))) == unique
    screen, _ = canvas.project(molecule.positions)
    image = min(canvas.hidden_atoms())
    assert canvas.atom_at(*screen[image]) in unique | {None}
    window._set_image_style('faded')
    assert canvas.hidden_atoms() == set()


def test_one_export_dialog(window, tmp_path, monkeypatch):
    from ocellus.io import read_qray, read_xyz
    window.load_preset('Water (C2v)')
    for name, chosen in (('w.xyz', ''), ('w.inp', 'Qray geometry block (*.inp *.in *.txt)'),
                         ('w2', 'xyz, all atoms (*.xyz)')):
        monkeypatch.setattr(QtWidgets.QFileDialog, 'getSaveFileName',
                            lambda *a, p=tmp_path / name, c=chosen: (str(p), c))
        window.export()
    assert len(read_xyz((tmp_path / 'w.xyz').read_text())) == 3
    assert len(read_xyz((tmp_path / 'w2.xyz').read_text())) == 3
    assert read_qray((tmp_path / 'w.inp').read_text()).group == 'C2v'


def test_view_cube_turns_the_view(window, app):
    canvas = window.canvas
    centre = canvas.cube.centre()
    direction = canvas.cube.direction_at(*centre)              # the face nearest the viewer
    assert direction is not None and sum(map(abs, direction)) == 1
    canvas.look_along((1, 1, 1))
    for _ in range(40):
        app.processEvents()
        QtCore.QThread.msleep(5)
    assert np.allclose(canvas.view_rotation[2], np.ones(3) / np.sqrt(3))
    assert np.allclose(canvas.view_rotation @ canvas.view_rotation.T, np.eye(3))
    assert canvas.cube.direction_at(*centre) == (1, 1, 1)     # now the corner faces us
    assert canvas.cube.direction_at(5, canvas.height() - 5) is None


def test_text_scale(window):
    window.scale_text(1.1)
    window.scale_text(1.1)
    assert np.isclose(window.ui_scale, 1.21) and window.canvas.ui_scale == window.ui_scale
    window.scale_text(None)
    assert window.ui_scale == 1.0


def test_rectangle_selection_and_group_drag(window, app):
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest
    window.load_preset('Water (C2v)')
    window.tool_actions['move'].setChecked(True)
    canvas = window.canvas
    screen, _ = canvas.project(window.molecule.positions)
    lo, hi = screen.min(0) - 30, screen.max(0) + 30
    QTest.mousePress(canvas, QtCore.Qt.LeftButton, pos=QPoint(*map(int, lo)))
    QTest.mouseMove(canvas, QPoint(*map(int, (lo + hi) / 2)))
    QTest.mouseMove(canvas, QPoint(*map(int, hi)))
    QTest.mouseRelease(canvas, QtCore.Qt.LeftButton, pos=QPoint(*map(int, hi)))
    assert canvas.selection == [0, 1, 2]
    before = window.molecule.positions.copy()
    start = QPoint(*map(int, screen[0]))
    QTest.mousePress(canvas, QtCore.Qt.LeftButton, pos=start)
    QTest.mouseMove(canvas, start + QPoint(20, 0))
    QTest.mouseMove(canvas, start + QPoint(40, 10))
    QTest.mouseRelease(canvas, QtCore.Qt.LeftButton, pos=start + QPoint(40, 10))
    shift = window.molecule.positions - before
    assert np.abs(shift).max() > 0.1 and np.allclose(shift, shift[0])   # all moved alike


def test_selection_keeps_its_order(window):
    canvas = window.canvas
    canvas.set_selection([2])
    canvas.set_selection([2, 0])
    canvas.set_selection([1, 2, 0])
    assert canvas.selection == [2, 0, 1]
    canvas.set_selection([0, 1])
    assert canvas.selection == [0, 1]


def test_measure_and_set_an_angle(window):
    """Water: select H, O, H; the panel shows the angle; typing 120 sets it in C2v."""
    window.load_preset('Water (C2v)')
    molecule, panel = window.molecule, window.panel
    o = next(i for i, a in enumerate(molecule.atoms) if a.element == 'O')
    h1, h2 = [i for i, a in enumerate(molecule.atoms) if a.element == 'H']
    window.canvas.set_selection([h1, o, h2])
    assert not panel.measure_row.isHidden()
    assert float(panel.measure_value.text()) == pytest.approx(104.48, abs=0.01)
    assert not window.canvas.grab().isNull()          # the label paints
    panel.measure_value.setText('120')
    panel._set_measurement()
    x = molecule.positions
    u, v = x[h1] - x[o], x[h2] - x[o]
    angle = np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v)))
    assert angle == pytest.approx(120.0, abs=1e-6)
    assert molecule.analysis().description_group == 'C2v'
    window.canvas.set_selection([o])
    assert panel.measure_row.isHidden()


def test_hints_one_command_per_line(window):
    window.canvas.set_tool('move')
    lines = window.canvas.hint_lines()
    assert len(lines) >= 4 and all('·' not in line for line in lines)
    window._toggle_view('hints', False)
    assert not window.canvas.grab().isNull()
    window._toggle_view('hints', True)


def test_edit_the_qray_block(window):
    """Enter applies the edited block."""
    window.load_preset('Water (C2v)')
    block = window.panel.qray_block
    text = 'geometry {\n  group C3v\n  N  0 0 0.1\n  H  0.94 0 -0.27\n}\n'
    block.setPlainText(text)
    block.setFocus()
    qt_test = pytest.importorskip('PySide6.QtTest')
    qt_test.QTest.keyClick(block, QtCore.Qt.Key_Return)
    molecule = window.molecule
    assert molecule.locked_group == 'C3v' and len(molecule.atoms) == 4    # N + 3 H
    window.panel.refresh()
    assert 'C3v' in block.toPlainText()
    block.setPlainText('geometry {\n  group C3v\n  Xx 0 0 0\n}\n')       # an error keeps the text
    assert not window.panel.apply_qray_block()
    assert 'Xx' in block.toPlainText() and len(molecule.atoms) == 4
    molecule.undo()
    assert len(molecule.atoms) == 3


def test_constraint_list(window):
    """Keep a measurement; Enter on it sets only that one."""
    window.load_preset('Water (C2v)')
    molecule, panel, canvas = window.molecule, window.panel, window.canvas
    canvas.set_selection([0, 1])
    panel._add_constraint()
    canvas.set_selection([])                                # a plain click starts anew
    canvas.set_selection([1, 0, 2])
    panel._add_constraint()
    assert molecule.constraints == [(0, 1), (1, 0, 2)]
    assert not panel.constraint_box.isHidden() and panel.constraint_rows.count() == 2
    canvas.set_selection([])
    assert not canvas.grab().isNull()                       # both labels paint
    field = panel.constraint_rows.itemAt(1).widget().findChild(QtWidgets.QLineEdit)
    oh = np.linalg.norm(molecule.positions[1] - molecule.positions[0])
    field.setText('110')
    field.returnPressed.emit()
    x = molecule.positions
    u, v = x[1] - x[0], x[2] - x[0]
    assert np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))) == \
        pytest.approx(110, abs=1e-6)
    assert np.linalg.norm(x[1] - x[0]) == pytest.approx(oh)   # the other one is not enforced
    panel._remove_constraint(0)
    assert molecule.constraints == [(1, 0, 2)]


def test_atom_numbers_contrast_with_the_ball(window):
    """Readable on every ball, also on white H in dark mode."""
    canvas = window.canvas
    for theme in (LIGHT, DARK):
        window.apply_theme(theme)
        assert canvas.number_color('H', False).lightness() < 80        # dark on white
        assert canvas.number_color('O', False).lightness() > 180       # light on red


def test_image_style_shortcuts(window):
    """Keys 1-4 choose the image style; 4 again switches back."""
    actions = window.image_actions
    assert [actions[k].shortcut().toString() for k in ('faded', 'translucent', 'same', 'hidden')] \
        == ['1', '2', '3', '4']
    actions['translucent'].trigger()
    assert window.canvas.show['images'] == 'translucent'
    actions['hidden'].trigger()
    assert window.canvas.show['images'] == 'hidden' and actions['hidden'].isChecked()
    actions['hidden'].trigger()                                         # 4 again: back
    assert window.canvas.show['images'] == 'translucent' and actions['translucent'].isChecked()


def test_site_menu_moves_the_orbit(window):
    """Change an orbit's site from the table."""
    window.load_preset('Ammonia (C3v)')
    molecule, panel = window.molecule, window.panel
    assert molecule.lock(True)
    panel.refresh()
    h = next(i for i, a in enumerate(molecule.atoms) if a.element == 'H')
    button = panel.tree.itemWidget(panel._items[h], panel.SITE_COLUMN)
    assert button.text().startswith('Cs')
    menu = button.menu()
    panel._fill_site_menu(h, menu)
    general = next(a for a in menu.actions() if '×6' in a.text())
    general.trigger()
    assert len(molecule.atoms) == 7


def test_right_click_menu_and_relax_button(window):
    """Right click: arrows, group, fix; Relax in the toolbar."""
    window.load_preset('Water (C2v)')
    molecule, canvas = window.molecule, window.canvas
    menu = window.atom_menu(1, QtCore.QPointF(10, 10))
    texts = [a.text() for a in menu.actions() if a.text()]
    assert texts[0].startswith('Move along') and any('Fix' in t for t in texts)
    menu.close()
    canvas.set_selection([1, 2])
    menu = window.atom_menu(1, QtCore.QPointF(10, 10))
    next(a for a in menu.actions() if a.text().startswith('Group')).trigger()
    menu.close()
    assert molecule.groups == [(1, 2)]
    menu = window.atom_menu(0, QtCore.QPointF(10, 10))
    next(a for a in menu.actions() if a.text().startswith('Fix')).trigger()
    menu.close()
    assert molecule.fixed == [0]
    assert window.relax_action.isEnabled()
    before = molecule.positions
    window.relax_action.trigger()       # O fixed, the H pair keeps its H-H distance
    x = molecule.positions
    assert np.allclose(x[0], before[0])
    hh = np.linalg.norm(before[1] - before[2])
    assert np.linalg.norm(x[1] - x[2]) == pytest.approx(hh, abs=1e-9)
    # with H-H fixed, O-H = 0.97 Å and the angle 109.47° cannot both hold: O-H
    # lands between 0.97 and the length the angle alone gives
    oh = np.linalg.norm(x[1] - x[0])
    assert hh / 2 / np.sin(np.arccos(-1 / 3) / 2) < oh < 0.97
    assert window.statusBar().currentMessage().startswith('relaxed')


def test_drag_along_the_x_arrow(window):
    qt_test = pytest.importorskip('PySide6.QtTest').QTest
    window.load_preset('Water (C2v)')
    molecule, canvas = window.molecule, window.canvas
    canvas.fit()
    before = molecule.positions
    canvas.show_arrows(0)
    start, tips = canvas._arrow_ends()
    k = int(np.argmax([np.linalg.norm(t - start) for t in tips]))   # the longest on screen
    grip = start + 0.8 * (tips[k] - start)
    assert canvas.arrow_at(*grip) == k
    to = grip + 0.5 * (tips[k] - start)
    left = QtCore.Qt.LeftButton
    qt_test.mousePress(canvas, left, QtCore.Qt.NoModifier, QtCore.QPoint(*map(round, grip)))
    move = QtGui.QMouseEvent(QtCore.QEvent.MouseMove, QtCore.QPointF(*to), QtCore.QPointF(*to),
                             QtCore.Qt.NoButton, left, QtCore.Qt.NoModifier)
    canvas.mouseMoveEvent(move)
    qt_test.mouseRelease(canvas, left, QtCore.Qt.NoModifier, QtCore.QPoint(*map(round, to)))
    step = molecule.positions[0] - before[0]
    assert abs(step[k]) > 0.1                                       # moved along axis k
    assert np.allclose(np.delete(step, k), 0)                       # and only along it


def test_ctrl_drag_turns_the_view_in_the_screen_plane(window):
    """Ctrl+drag in the view mode turns in the plane."""
    qt_test = pytest.importorskip('PySide6.QtTest').QTest
    window.load_preset('Water (C2v)')
    canvas = window.canvas
    canvas.set_tool('rotate')
    centre = np.array([canvas.width() / 2 + canvas.pan[0], canvas.height() / 2 + canvas.pan[1]])
    before, _ = canvas.project(window.molecule.positions)
    a, b = centre + (100, 0), centre + (0, -100)          # a quarter turn, anticlockwise
    ctrl, left = QtCore.Qt.ControlModifier, QtCore.Qt.LeftButton
    qt_test.mousePress(canvas, left, ctrl, QtCore.QPoint(*map(round, a)))
    for t in np.linspace(0, np.pi / 2, 10)[1:]:
        p = centre + 100 * np.array([np.cos(t), -np.sin(t)])
        canvas.mouseMoveEvent(QtGui.QMouseEvent(QtCore.QEvent.MouseMove, QtCore.QPointF(*p),
                                                QtCore.QPointF(*p), QtCore.Qt.NoButton, left,
                                                ctrl))
    qt_test.mouseRelease(canvas, left, ctrl, QtCore.QPoint(*map(round, b)))
    after, _ = canvas.project(window.molecule.positions)
    turn = [np.arctan2(-(q - centre)[1], (q - centre)[0])
            - np.arctan2(-(p - centre)[1], (p - centre)[0]) for p, q in zip(before, after)]
    assert np.allclose(np.mod(turn, 2 * np.pi), np.pi / 2, atol=0.05)


def test_clip_half_plane_by_hand():
    from ocellus.shapes import clip_half_plane
    square = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], float)
    right = clip_half_plane(square, np.array([1.0, 0]), np.array([1.0, 0]))
    assert sorted(map(tuple, right)) == [(1, 0), (1, 2), (2, 0), (2, 2)]
    assert len(clip_half_plane(square, np.array([5.0, 0]), np.array([1.0, 0]))) == 0


def test_no_black_sticks_seen_from_the_side(window):
    """No stick is half filled black at any angle.  A stick in
    the screen plane has a round end of zero width, on which Qt's path booleans
    failed.  Ferrocene drawn in D5d and seen onto the mirror plane holding a C and
    its H has such sticks; every visible stick half must show its atom's colour
    halfway along, not the outline."""
    from ocellus.elements import Atom
    molecule, canvas = window.molecule, window.canvas
    window.new_molecule()
    window.choose_group('D5d')
    for label, p in (('Fe', [0, 0, 0]), ('C', [1.15, 0.37, 1.7]), ('H', [2.15, 0.70, 1.75])):
        molecule.add_atom(Atom.from_label(label, molecule.snap_to_element(np.array(p, float))))
    e1, e2 = np.array([np.cos(np.pi / 10), np.sin(np.pi / 10), 0]), np.array([0, 0, 1.0])
    outline = QtGui.QColor(canvas.theme.outline)
    checked, black = 0, []
    for relaxed in (False, True):
        if relaxed:
            molecule.relax()
        x = molecule.positions
        for zoom in np.linspace(60, 140, 9):        # the failure hung on exact pixels
            canvas.view_rotation = np.array([e1, e2, np.cross(e1, e2)])
            canvas.view_centre, canvas.pan, canvas.zoom = np.zeros(3), np.zeros(2), zoom
            image = canvas.grab().toImage()
            ratio = image.devicePixelRatio()
            shown, screen, _, _ = canvas.visible_sticks(x, molecule.bonds())
            for (i, j), (a, middle, b) in zip(np.array(molecule.bonds())[shown], screen):
                for end in (a, b):
                    q = (middle + end) / 2
                    if np.linalg.norm(end - middle) < 6 or canvas.atom_at(*q) is not None:
                        continue
                    checked += 1
                    pixel = image.pixelColor(round(q[0] * ratio), round(q[1] * ratio))
                    if abs(pixel.lightness() - outline.lightness()) < 25:
                        black.append((relaxed, zoom, i, j))
    assert checked > 100 and black == []


# ------------------------------------------------------------------- figures
def figure_pixels(canvas):
    picture, rect = figure_picture(canvas)
    image = QtGui.QImage(rect.size(), QtGui.QImage.Format_ARGB32)
    image.fill(QtCore.Qt.transparent)
    painter = QtGui.QPainter(image)
    painter.translate(-rect.topLeft())
    picture.play(painter)
    painter.end()
    return rect, image


@pytest.mark.parametrize('style', ['faded', 'translucent'])
def test_svg_figure_is_vector_and_cropped(window, tmp_path, style):
    """SVG/PDF export.  Vector only: no embedded bitmap,
    also for translucent images (on screen they are bitmap layers)."""
    import xml.etree.ElementTree as ET
    window.load_preset('Ferrocene, staggered (D5d)')
    canvas = window.canvas
    canvas.show['images'] = style
    canvas.show['numbers'] = True
    save_figure(canvas, tmp_path / 'f.svg')
    root = ET.parse(tmp_path / 'f.svg').getroot()
    tags = {e.tag.split('}')[1] for e in root.iter()}
    assert 'image' not in tags and 'path' in tags and 'text' in tags
    _, rect = figure_picture(canvas)
    assert root.get('viewBox') == f'0 0 {rect.width()} {rect.height()}'
    assert rect.width() < canvas.width() and rect.height() < canvas.height()


def test_pdf_figure_page_is_the_crop(window, tmp_path):
    import re
    window.load_preset('Benzene (D6h)')
    canvas = window.canvas
    canvas.show['images'] = 'translucent'
    save_figure(canvas, tmp_path / 'f.pdf')
    data = (tmp_path / 'f.pdf').read_bytes()
    assert data.startswith(b'%PDF') and b'/Subtype /Image' not in data
    box = [float(v) for v in re.search(rb'/MediaBox \[([^\]]+)\]', data).group(1).split()]
    _, rect = figure_picture(canvas)
    assert box[2] - box[0] == pytest.approx(rect.width() * 72 / 96, abs=0.5)
    assert box[3] - box[1] == pytest.approx(rect.height() * 72 / 96, abs=0.5)


def test_figure_leaves_out_the_interaction(window):
    """Selection, hover, measurement, arrows, hints, triad and cube are not in
    a figure: with them on, the figure is the same picture."""
    window.load_preset('Water (C2v)')
    canvas = window.canvas
    plain = figure_pixels(canvas)
    canvas.set_selection([0, 1, 2])
    canvas.hover = 1
    canvas.show_arrows(0)
    rect, image = figure_pixels(canvas)
    assert rect == plain[0] and image == plain[1]


def test_figure_menu_entry_writes_the_file(window, tmp_path, monkeypatch):
    window.load_preset('Water (C2v)')
    target = tmp_path / 'water'
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getSaveFileName',
                        lambda *a, **k: (str(target), 'PDF figure (*.pdf)'))
    window.export_figure()
    assert (tmp_path / 'water.pdf').read_bytes().startswith(b'%PDF')


def test_lock_icon_is_in_the_ink_colour(window):
    """The padlock takes the theme's colour."""
    from ocellus.theme import DARK
    for theme in (window.theme, DARK):
        window.apply_theme(theme)
        image = window.lock_action.icon().pixmap(32, 32).toImage()
        colours = {image.pixelColor(x, y).name() for x in range(image.width())
                   for y in range(image.height()) if image.pixelColor(x, y).alpha() == 255}
        assert colours == {QtGui.QColor(theme.ink).name()}
    assert '🔒' not in window.lock_action.text() + window.panel.lock_badge.text()


@pytest.mark.parametrize('suffix', ['png', 'jpg'])
def test_raster_figure_is_three_times_the_crop(window, tmp_path, suffix):
    """PNG/JPG next to SVG/PDF.  3x the cropped size;
    PNG keeps a transparent background, JPG is white."""
    window.load_preset('Water (C2v)')
    canvas = window.canvas
    save_figure(canvas, tmp_path / f'f.{suffix}')
    image = QtGui.QImage(str(tmp_path / f'f.{suffix}'))
    _, rect = figure_picture(canvas)
    assert (image.width(), image.height()) == (3 * rect.width(), 3 * rect.height())
    assert image.dotsPerMeterX() * 0.0254 == pytest.approx(288, abs=0.5)    # print size
    corner = image.pixelColor(2, 2)
    if suffix == 'png':
        assert corner.alpha() == 0
    else:
        assert corner.lightness() > 250
    (o,), _ = canvas.project(window.molecule.positions[:1])          # the oxygen's centre
    oxygen = image.pixelColor(round(3 * (o[0] - rect.x())), round(3 * (o[1] - rect.y())))
    assert oxygen.alpha() == 255 and oxygen.red() > oxygen.green() + 60    # red


def test_atom_list_shows_free_parameters_when_locked(window):
    """The free parameters as an alternative to x/y/z."""
    window.load_preset('Ammonia (C3v)')
    molecule, panel = window.molecule, window.panel
    molecule.lock(True)
    panel.refresh()
    tree = panel.tree
    assert tree.headerItem().text(2) == 'free'
    n = next(i for i, a in enumerate(molecule.atoms) if a.element == 'N')
    h = next(i for i in sorted(panel._items) if molecule.atoms[i].element == 'H'
             and panel._items[i].parent() is None)
    assert [panel._items[n].text(c) for c in (2, 3, 4)] == ['z 0.00000', '', '']
    assert panel._items[h].text(2).startswith('x ') and panel._items[h].text(3).startswith('z ')
    image = panel._items[h].child(0)
    assert [image.text(c) for c in (2, 3, 4)] == ['', '', '']
    panel._items[h].setText(2, 'x = 1.0')                 # as typed in the cell
    h = next(i for i, a in enumerate(molecule.atoms) if a.element == 'H' and i in
             [u for u in molecule.analysis().unique])
    assert {n: v for n, _, v in molecule.free_parameters(h)}['x'] == pytest.approx(1.0)
    panel.free_box.setChecked(False)
    assert tree.headerItem().text(2) == 'x'


def test_window_has_title_and_icon(window):
    assert window.windowTitle() == 'Ocellus: a symmetry-adapted molecule viewer'
    assert not window.windowIcon().pixmap(64, 64).isNull()


def test_undo_forgets_atoms_that_are_gone(window):
    """A selection of undone atoms must not reach the painting code."""
    window.load_preset('Water (C2v)')
    molecule, canvas = window.molecule, window.canvas
    for z in (3, 4.5):
        molecule.add_atom(Atom('C', None, [z, 0, 0]))
    canvas.set_selection([0, 4])
    canvas.show_arrows(4)
    canvas.hover = 4
    molecule.undo()
    assert (canvas.selection, canvas.arrows_on, canvas.hover) == ([0], None, None)
    assert not canvas.grab().isNull()


def test_the_selection_follows_its_atoms_when_locking(window):
    window.load_preset('Benzene (D6h)')
    window.canvas.set_selection([0, 1])
    window.molecule.lock(True)
    assert [window.molecule.atoms[i].label for i in window.canvas.selection] == ['C', 'H']


@pytest.mark.parametrize('locale', ['en_US', 'de_DE'])
@pytest.mark.parametrize('typed,value', [(None, 0.9578), ('1.2', 1.2), ('1,2', 1.2)])
def test_measurements_read_point_and_comma_in_every_locale(app, window, locale, typed, value):
    qt_test = pytest.importorskip('PySide6.QtTest').QTest
    default = QtCore.QLocale()
    QtCore.QLocale.setDefault(QtCore.QLocale(locale))
    try:
        w = MainWindow()
        w.load_preset('Water (C2v)')
        w.canvas.set_selection([0, 1])
        w.panel.refresh()
        field = w.panel.measure_value
        if typed is not None:
            field.clear()
            qt_test.keyClicks(field, typed)
        qt_test.keyClick(field, QtCore.Qt.Key_Return)
        assert w.molecule.measurement((0, 1))[1] == pytest.approx(value, abs=1e-4)
    finally:
        QtCore.QLocale.setDefault(default)


def test_two_quick_cube_clicks_leave_the_view_free(app, window):
    qt_test = pytest.importorskip('PySide6.QtTest').QTest
    canvas = window.canvas
    canvas.look_along((1, 0, 0))
    qt_test.qWait(50)
    canvas.look_along((0, 1, 0))
    qt_test.qWait(500)
    assert np.allclose(canvas.view_rotation[2], [0, 1, 0])
    turned = pg.rotation([0, 0, 1], 0.5)
    canvas.view_rotation = turned.copy()
    qt_test.qWait(100)
    assert np.allclose(canvas.view_rotation, turned)


def test_a_click_is_not_an_edit(window):
    """Selecting an atom in the move tool adds no undo step, keeps redo and
    does not analyse again; a drag does all three once."""
    qt_test = pytest.importorskip('PySide6.QtTest').QTest
    window.load_preset('Water (C2v)')
    molecule, canvas = window.molecule, window.canvas
    canvas.fit()
    canvas.set_tool('move')
    molecule.add_atom(Atom('C', None, [3.0, 0, 0]))
    molecule.undo()
    analysis, undo, redo = molecule.analysis(), len(molecule._undo), len(molecule._redo)
    at = QtCore.QPoint(*map(round, canvas.project(molecule.positions)[0][0]))
    left, none = QtCore.Qt.LeftButton, QtCore.Qt.NoModifier
    qt_test.mouseClick(canvas, left, none, at)
    assert canvas.selection
    assert (len(molecule._undo), len(molecule._redo)) == (undo, redo)
    assert molecule.analysis() is analysis
    before = molecule.positions
    qt_test.mousePress(canvas, left, none, at)
    for step in (20, 40):
        to = QtCore.QPointF(at.x() + step, at.y())
        canvas.mouseMoveEvent(QtGui.QMouseEvent(QtCore.QEvent.MouseMove, to, to,
                                                QtCore.Qt.NoButton, left, none))
    qt_test.mouseRelease(canvas, left, none, at + QtCore.QPoint(40, 0))
    assert not np.allclose(molecule.positions, before)
    assert (len(molecule._undo), len(molecule._redo)) == (undo + 1, 0)
    molecule.undo()
    assert np.allclose(molecule.positions, before)


def test_group_menus_do_not_pile_up(app, window):
    menu = window.panel.group_menu
    window.panel.refresh()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    count = len(menu.findChildren(QtWidgets.QMenu))
    for _ in range(5):
        window.panel.refresh()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    assert len(menu.findChildren(QtWidgets.QMenu)) == count


def test_files_are_utf8_whatever_the_system_encoding(window, tmp_path, monkeypatch):
    """The scan block holds a λ; Windows' default cp1252 cannot write it."""
    from pathlib import Path
    write, read = Path.write_text, Path.read_text
    monkeypatch.setattr(Path, 'write_text', lambda self, text, encoding='cp1252', **k:
                        write(self, text, encoding=encoding, **k))
    monkeypatch.setattr(Path, 'read_text', lambda self, encoding='cp1252', **k:
                        read(self, encoding=encoding, **k))
    window.load_preset('Water (C2v)')
    window.molecule.enter_displacement()
    window.molecule.move_atom(0, window.molecule.positions[0] + [0, 0, 0.1])
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getSaveFileName',
                        lambda *a, **k: (str(tmp_path / 'scan.inp'), ''))
    window.save_scan('along')
    assert 'λ' in read(tmp_path / 'scan.inp', encoding='utf-8')
    window.molecule.leave_displacement()
    (tmp_path / 'bom.xyz').write_bytes('\ufeff1\nÅ\nHe 0 0 0\n'.encode())
    window.load_path(tmp_path / 'bom.xyz')
    assert [a.label for a in window.molecule.atoms] == ['He']


# ------------------------------------------------------------- grouped atoms
def click(canvas, atom, modifier=None, to=None):
    """Click on an atom, or drag it by ``to`` px."""
    qt_test = pytest.importorskip('PySide6.QtTest').QTest
    from PySide6.QtCore import QPoint, Qt
    modifier = modifier or Qt.NoModifier
    (at,), _ = canvas.project(canvas.molecule.positions[atom])
    start = QPoint(round(at[0]), round(at[1]))
    qt_test.mousePress(canvas, Qt.LeftButton, modifier, start)
    end = start if to is None else start + QPoint(*to)
    if to is not None:
        qt_test.mouseMove(canvas, end)
    qt_test.mouseRelease(canvas, Qt.LeftButton, modifier, end)


@pytest.fixture
def grouped_ethane(window):
    """Seen along y, no atom hidden; the CH3 group 0, 2, 4, 6 moves as one."""
    window.load_preset('Ethane, staggered (D3d)')
    window.canvas.view_rotation = pg.rotation([1, 0, 0], -np.pi / 2) @ pg.rotation([0, 0, 1], 0.3)
    window.canvas.fit()
    window.canvas.set_tool('move')
    window.molecule.group_atoms([0, 2, 4, 6])
    return window


def test_grouped_atoms_can_be_measured(grouped_ethane):
    """Clicks select single atoms, so a distance is a distance; it can be kept."""
    from PySide6.QtCore import Qt
    canvas, molecule = grouped_ethane.canvas, grouped_ethane.molecule
    click(canvas, 0)
    assert canvas.selection == [0]
    click(canvas, 1, Qt.ShiftModifier)
    assert canvas.selection == [0, 1]
    coordinate, value = molecule.measurement(canvas.selection)
    assert coordinate.kind == 'distance' and value == pytest.approx(1.531)    # 2·0.7655
    grouped_ethane.panel._add_constraint()
    assert molecule.constraints == [(0, 1)]


def test_dragging_one_atom_moves_its_group(grouped_ethane):
    canvas, molecule = grouped_ethane.canvas, grouped_ethane.molecule
    before = molecule.positions
    click(canvas, 2, to=(60, 20))
    shift = molecule.positions - before
    group = [0, 2, 4, 6]
    assert np.linalg.norm(shift[0]) > 0.1 and np.allclose(shift[group], shift[0])
    assert np.allclose(np.delete(shift, group, axis=0), 0)
    assert canvas.selection == [2]
    assert not canvas.grab().isNull()                       # the rings of the group paint


def test_z_matrix_export(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    window.load_preset('CH3D (C3v ⊂ Td)')
    monkeypatch.setattr(QFileDialog, 'getSaveFileName',
                        lambda *a, **k: (str(tmp_path / 'm.gzmt'), ''))
    window.export()
    lines = (tmp_path / 'm.gzmt').read_text().splitlines()
    assert [line.split()[0] for line in lines] == ['C', 'H', 'H', 'H', 'H']
    assert [len(line.split()) for line in lines] == [1, 3, 5, 7, 7]
    assert 'without the isotopes' in window.statusBar().currentMessage()


# ------------------------------------------------------ heights of the panel's sections
def drag_line(panel, line, dy):
    qt_test = pytest.importorskip('PySide6.QtTest').QTest
    from PySide6.QtCore import QPoint, Qt
    handle = panel.sections.handle(line)
    middle = handle.rect().center()
    qt_test.mousePress(handle, Qt.LeftButton, Qt.NoModifier, middle)
    qt_test.mouseMove(handle, middle + QPoint(0, dy))
    qt_test.mouseRelease(handle, Qt.LeftButton, Qt.NoModifier, middle + QPoint(0, dy))


def test_the_line_above_the_qray_block_can_be_dragged(window, app):
    """100 px up: the block gains what the atom list loses.  Selecting atoms (the
    measurement row) and a new window keep the height."""
    window.resize(1360, 900)
    app.processEvents()
    panel = window.panel
    _, atoms, block = panel.sections.sizes()
    drag_line(panel, 2, -100)
    assert panel.sections.sizes()[1:] == [atoms - 100, block + 100]
    window.canvas.set_selection([0, 1])
    app.processEvents()
    assert panel.sections.sizes()[2] == block + 100
    again = MainWindow()
    again.resize(1360, 900)
    again.show()
    app.processEvents()
    assert again.panel.sections.sizes()[2] == block + 100
    again.close()


def test_the_character_table_can_be_dragged_and_never_exceeds_its_rows(window, app):
    window.resize(1360, 1000)
    window.load_preset('Ferrocene, staggered (D5d)')            # 8 irreps
    window.panel.refresh()
    panel = window.panel
    closed = panel.sections.sizes()[0]
    assert not panel.sections.handle(1).isEnabled()
    panel.table_toggle.setChecked(True)
    app.processEvents()
    full = panel.sections.sizes()[0]
    drag_line(panel, 1, 80)
    assert panel.sections.sizes()[0] == full                    # all rows show already
    drag_line(panel, 1, -60)
    assert panel.sections.sizes()[0] == full - 60
    panel.table_toggle.setChecked(False)
    app.processEvents()
    assert panel.sections.sizes()[0] == closed
    panel.table_toggle.setChecked(True)
    app.processEvents()
    assert panel.sections.sizes()[0] == full - 60


# ------------------------------------------------------------- draw on an atom
@pytest.fixture
def lone_nitrogen(window):
    """N at the centre of C3v, seen along -y: x to the right, z up."""
    window.molecule.set_atoms([Atom('N', None, [0, 0, 0])], locked_group='C3v')
    window.canvas.view_rotation = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])
    window.canvas.fit()
    window.canvas.set_tool('draw')
    window.canvas.brush = Atom('H')
    return window


def at_angle(canvas, degrees, fraction=0.8):
    """The screen point on the first atom, ``degrees`` counterclockwise from the right."""
    (x, y), = canvas.project(canvas.molecule.positions[0])[0]
    r = fraction * ball_radius(canvas.molecule.atoms[0].element) * canvas.zoom
    t = np.radians(degrees)
    return x + r * np.cos(t), y - r * np.sin(t)


def test_the_cursor_on_an_atom_picks_the_direction(lone_nitrogen):
    from PySide6.QtCore import Qt
    canvas = lone_nitrogen.canvas
    for degrees, images in ((90, 1), (4, 3), (-86, 1)):
        canvas.update_preview(*at_angle(canvas, degrees), Qt.NoModifier)
        assert len(canvas._preview) == images               # on the C3 axis: one atom
        direction = pg.unit(canvas._preview[0])
        if images == 1:
            assert np.allclose(direction, [0, 0, np.sign(degrees)], atol=1e-9)


def test_ctrl_and_alt_on_an_atom(lone_nitrogen):
    from PySide6.QtCore import Qt
    canvas, molecule = lone_nitrogen.canvas, lone_nitrogen.molecule
    canvas.update_preview(*at_angle(canvas, 0), Qt.ControlModifier)
    assert len(canvas._preview) == 1                        # stays on the axis
    qt_test = pytest.importorskip('PySide6.QtTest').QTest
    from PySide6.QtCore import QPoint
    x, y = at_angle(canvas, 70)
    where = QPoint(round(x), round(y))
    canvas.update_preview(where.x(), where.y(), Qt.AltModifier)
    assert len(canvas._preview) > 1                         # leaves it
    shown = np.array(canvas._preview)
    qt_test.mousePress(canvas, Qt.LeftButton, Qt.AltModifier, where)
    qt_test.mouseRelease(canvas, Qt.LeftButton, Qt.AltModifier, where)
    assert np.allclose(molecule.positions[1:], shown)       # the click does what was shown


def test_ctrl_on_a_point_site_says_so(window):
    from PySide6.QtCore import Qt
    window.molecule.set_atoms([Atom('C', None, [0, 0, 0])], locked_group='Td')
    window.canvas.fit()
    window.canvas.set_tool('draw')
    click(window.canvas, 0, Qt.ControlModifier)
    assert len(window.molecule.atoms) == 1
    assert 'same irreps' in window.statusBar().currentMessage()


# --------------------------------------------- the label box replaces atoms (move tool)
def choose_label(window, label):
    """Picks an entry of the drop-down, as a click on it does."""
    box = window.label_box
    index = box.findText(label)
    box.setCurrentIndex(index)
    box.activated.emit(index)


def type_label(window, text):
    qt_test = pytest.importorskip('PySide6.QtTest').QTest
    edit = window.label_box.lineEdit()
    edit.setFocus()
    edit.selectAll()
    qt_test.keyClicks(edit, text)
    qt_test.keyClick(edit, QtCore.Qt.Key_Return)


def labels(window):
    return [a.label for a in window.molecule.atoms]


@pytest.fixture
def moving_water(window):
    window.load_preset('Water (C2v)')
    window.tool_actions['move'].trigger()
    return window


def test_label_box_shows_the_selection_or_the_brush(moving_water):
    window, box = moving_water, moving_water.label_box
    assert box.currentText() == 'C'
    click(window.canvas, 0)
    assert box.currentText() == 'O'
    window.canvas.set_selection([1, 2])
    assert box.currentText() == 'H'
    window.canvas.select_all()
    assert box.currentText() == ''                          # O and H
    window.panel.refresh()
    window.panel.tree.clearSelection()
    window.panel._items[0].setSelected(True)                # selected in the atom list
    assert box.currentText() == 'O'
    window.tool_actions['draw'].trigger()
    assert box.currentText() == window.canvas.brush.label == 'C'
    window.tool_actions['move'].trigger()
    assert box.currentText() == 'O'
    window.canvas.set_selection([])
    assert box.currentText() == 'C'


@pytest.mark.parametrize('change', [choose_label, type_label])
def test_label_box_replaces_all_selected_atoms_in_one_step(moving_water, change):
    window = moving_water
    before = window.molecule.positions
    window.canvas.set_selection([2, 0])                     # H and O: mixed
    undo_steps = len(window.molecule._undo)
    change(window, 'Cl')
    assert labels(window) == ['Cl', 'H', 'Cl']
    assert np.array_equal(window.molecule.positions, before)
    assert window.canvas.selection == [2, 0] and window.canvas.tool == 'move'
    assert window.canvas.brush.label == 'C'
    assert len(window.molecule._undo) == undo_steps + 1     # not one more for the C of Cl
    window.molecule.undo()
    assert labels(window) == ['O', 'H', 'H'] and window.label_box.currentText() == ''


def test_label_box_takes_labels_outside_its_list(moving_water):
    window = moving_water
    window.canvas.set_selection([1])
    type_label(window, 'D')
    assert labels(window) == ['O', 'H(2)', 'H']
    type_label(window, 'Se')
    assert labels(window) == ['O', 'Se', 'H'] and window.label_box.currentText() == 'Se'
    type_label(window, 'Xx')
    assert labels(window) == ['O', 'Se', 'H'] and window.label_box.currentText() == 'Se'
    assert 'unknown element' in window.statusBar().currentMessage()


def test_label_box_replaces_whole_orbits_when_locked(moving_water):
    window = moving_water
    window.molecule.lock(True)
    before = window.molecule.positions
    hydrogen = labels(window).index('H')
    window.canvas.set_selection([hydrogen])
    choose_label(window, 'F')
    assert sorted(labels(window)) == ['F', 'F', 'O']
    assert window.molecule.locked_group == 'C2v'
    assert np.allclose(window.molecule.positions, before)
    assert window.canvas.selection == [hydrogen]


def test_label_box_leaves_a_displaced_molecule_alone(moving_water):
    window = moving_water
    window.displace_action.trigger()
    assert window.molecule.displacing
    window.canvas.set_selection([1, 2])
    choose_label(window, 'F')
    assert labels(window) == ['O', 'H', 'H'] and window.label_box.currentText() == 'H'
    assert 'displacement mode' in window.statusBar().currentMessage()


def test_label_box_still_picks_the_brush(moving_water):
    window = moving_water                                   # nothing selected
    type_label(window, 'Cl')
    assert window.canvas.brush.label == 'Cl' and window.canvas.tool == 'draw'
    assert labels(window) == ['O', 'H', 'H']


@pytest.mark.parametrize('locked', [False, True])
def test_unit_button_shows_the_next_asymmetric_unit(window, locked):
    window.load_preset('Methane (Td)')
    window.molecule.lock(locked)
    window.canvas.show['images'] = 'hidden'
    shown = []
    for k in (2, 3, 4, 1):
        window.panel.refresh()
        window.panel.unit_button.click()
        assert window.statusBar().currentMessage() == f'asymmetric unit {k} of 4'
        shown.append(frozenset(range(5)) - window.canvas.hidden_atoms())
    assert len(set(shown)) == 4
    window._enable_next_frame()
    assert window.frame_action.isEnabled() is not locked
    window.molecule.lock(False)
    window.molecule.choose_group('C1')
    window.panel.refresh()
    assert not window.panel.unit_button.isEnabled()
