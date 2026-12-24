"""Main window: toolbar on top, the view on the left, the panel on the right."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QMainWindow,
    QMenu,
    QMessageBox,
    QSizePolicy,
    QSplitter,
    QToolBar,
    QToolButton,
    QWidget,
)

from .canvas import Canvas
from .elements import Atom, parse_label
from .figure import save_figure
from .io import read_file, read_qray, read_xyz, scan_block, write_xyz, write_zmatrix
from .molecule import Molecule
from .panel import Panel
from .presets import PRESETS
from .theme import DARK, THEMES, lock_pixmap, palette, stylesheet, system_theme

TITLE = 'Ocellus: a symmetry-adapted molecule viewer'
ICON = Path(__file__).with_name('icon.png')     # ocellus.svg at 256 px

BRUSH_LABELS = ['H', 'C', 'N', 'O', 'F', 'H(2)', 'H*', 'B', 'Si', 'P', 'S', 'Cl', 'Br', 'I',
                'Li', 'Na', 'Fe', 'Cu']
TOOLS = {   # key: (text, tooltip, shortcut)
    'rotate': ('⟲ View', 'Rotate, pan and zoom the view', 'R'),
    'move': ('✥ Move', 'Select and drag atoms', 'M'),
    'draw': ('✎ Draw', 'Place atoms and bonded atoms', 'B'),
    'erase': ('⌫ Erase', 'Delete atoms', 'E'),
}
IMAGE_STYLES = {   # canvas.show['images']: menu text
    'faded': 'Images faded',
    'translucent': 'Images translucent',
    'same': 'Images in full colour (for figures)',
    'hidden': 'Asymmetric unit only',
}
IMAGE_SHORTCUTS = {'faded': '1', 'translucent': '2', 'same': '3', 'hidden': '4'}
VIEW_TOGGLES = {   # canvas.show key: (menu text, shortcut)
    'planes': ('Mirror planes σ', 'P'),
    'axes': ('Rotation axes Cₙ', 'A'),
    'inversion': ('Inversion centre i', 'I'),
    'numbers': ('Atom numbers', 'N'),
    'hints': ('Hints (mouse commands)', '?'),
}
EXPORT_FILTERS = {   # file dialog filter: format
    'Qray geometry block (*.inp *.in *.txt)': 'qray',
    'xyz, all atoms (*.xyz)': 'xyz',
    'Z-matrix for Gaussian and ORCA (*.gzmt)': 'gzmt',
}
FIGURE_FILTERS = {'SVG figure (*.svg)': '.svg', 'PDF figure (*.pdf)': '.pdf',
                  'PNG image, 3× (*.png)': '.png', 'JPG image, 3× (*.jpg *.jpeg)': '.jpg'}


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(TITLE)
        self.setWindowIcon(QIcon(str(ICON)))
        self.settings = QSettings('ocellus', 'ocellus')
        self.theme = THEMES.get(self.settings.value('theme'), system_theme())
        self.ui_scale = float(self.settings.value('text_scale', 1.0))
        self.molecule = Molecule()
        self.canvas = Canvas(self.molecule)
        self.panel = Panel(self)
        splitter = QSplitter()
        splitter.addWidget(self.canvas)
        splitter.addWidget(self.panel)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([760, 560])
        self.setCentralWidget(splitter)
        self._build_toolbar()
        self.apply_theme(self.theme)
        self.molecule.listeners.append(self._molecule_changed)
        self.canvas.selectionChanged.connect(self.panel.show_selection)
        self.canvas.selectionChanged.connect(self.update_label_box)
        self.canvas.noteRaised.connect(lambda text: self.statusBar().showMessage(text, 4000))
        self.canvas.atomMenuRequested.connect(self.atom_menu)
        self._refresh_timer = QTimer(singleShot=True, interval=40)   # coalesces edits
        self._refresh_timer.timeout.connect(self.panel.refresh)
        self.resize(1360, 820)
        self.load_preset('CH3D (C3v ⊂ Td)')

    TEXT_SCALES = (0.7, 2.0)

    def scale_text(self, factor):
        """Scales all text and the canvas labels (Ctrl +/-); None resets."""
        scale = 1.0 if factor is None else self.ui_scale * factor
        self.ui_scale = float(np.clip(scale, *self.TEXT_SCALES))
        self.settings.setValue('text_scale', self.ui_scale)
        self.apply_theme(self.theme)

    def apply_theme(self, theme):
        self.theme = theme
        QApplication.instance().setPalette(palette(theme))
        self.setStyleSheet(stylesheet(theme, self.ui_scale))
        self.canvas.ui_scale = self.ui_scale
        self.canvas.set_theme(theme)
        self.lock_action.setIcon(QIcon(lock_pixmap(theme.ink, round(12 * self.ui_scale))))
        self.panel.refresh()

    def _toggle_dark(self, on):
        theme = DARK if on else THEMES['light']
        self.settings.setValue('theme', theme.name)
        self.apply_theme(theme)

    # ---------------------------------------------------------------- toolbar
    def _action(self, toolbar, text, tooltip, slot=None, checkable=False, shortcut=None,
                checked=False):
        action = QAction(text, self, checkable=checkable, checked=checked)
        action.setToolTip(tooltip + (f'  [{shortcut}]' if shortcut else ''))
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
        if slot:
            (action.toggled if checkable else action.triggered).connect(slot)
        toolbar.addAction(action)
        return action

    def _build_toolbar(self):
        bar = QToolBar('tools', movable=False)
        bar.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)     # only Lock has an icon
        self.addToolBar(Qt.TopToolBarArea, bar)
        self._add_tools(bar)
        bar.addSeparator()
        self._add_modes(bar)
        bar.addSeparator()
        bar.addWidget(self._view_button())
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        bar.addWidget(spacer)
        bar.addWidget(self._examples_button())
        self._action(bar, 'New', 'Start an empty molecule', self.new_molecule, shortcut='Ctrl+N')
        self._action(bar, 'Open', 'Open an xyz file or a Qray input', self.open_file,
                     shortcut='Ctrl+O')
        bar.addWidget(self._export_button())
        self._add_window_keys()

    def _add_tools(self, bar):
        tool_group = QActionGroup(self, exclusive=True)
        self.tool_actions = {}
        for key, (text, tooltip, shortcut) in TOOLS.items():
            action = self._action(bar, text, tooltip, checkable=True, shortcut=shortcut,
                                  checked=key == 'rotate')
            action.toggled.connect(lambda on, k=key: on and self._set_tool(k))
            tool_group.addAction(action)
            self.tool_actions[key] = action
        self.label_box = QComboBox(editable=True, fixedWidth=96,
                                   insertPolicy=QComboBox.NoInsert)
        self.label_box.addItems(BRUSH_LABELS)
        self.label_box.setCurrentText('C')
        self.label_box.lineEdit().setPlaceholderText('mixed')
        self.label_box.setToolTip('Atom to draw: C, N, H(2) or D, ghost H*\n'
                                  'Move, with atoms selected: their element; choose another, or '
                                  'type it and press Enter, to replace them')
        self.label_box.currentTextChanged.connect(self._set_brush)
        # typing passes through other elements (C, Cl), so atoms change only on Enter or a choice
        self.label_box.activated.connect(self._replace_selected)
        self.label_box.lineEdit().returnPressed.connect(self._replace_selected)
        self.label_box.lineEdit().editingFinished.connect(self.update_label_box)
        bar.addWidget(self.label_box)

    def _add_modes(self, bar):
        self.lock_action = self._action(
            bar, 'Lock', 'Build: edit the unique atoms, images follow. '
            'Displace: an atom moves with its orbit, inside its irrep', self._lock,
            checkable=True, shortcut='L')
        self.displace_action = self._action(
            bar, '⇢ Displace', 'Displacement mode: fix this geometry as the reference and '
            'displace atoms; leaving restores the reference', self._displace, checkable=True,
            shortcut='D')
        self.relax_action = self._action(
            bar, '≈ Relax', 'Pseudo-optimise under symmetry with rules of thumb: bonds by '
            'valence and bond order, ideal angles, flat double bonds; constraints, groups and '
            'fixed atoms are kept', self.relax,
            shortcut='X')

    def _examples_button(self):
        examples = QToolButton(text='Examples ▾', popupMode=QToolButton.InstantPopup)
        menu = QMenu(examples)
        for name in PRESETS:
            menu.addAction(name, lambda n=name: self.load_preset(n))
        examples.setMenu(menu)
        return examples

    def _add_window_keys(self):
        """Adds the keys that work everywhere but in text fields, which keep their own."""
        for text, shortcuts, slot in (
                ('Undo', ['Ctrl+Z'], self.molecule.undo),
                ('Redo', ['Ctrl+Shift+Z', 'Ctrl+Y'], self.molecule.redo),
                ('Select all', ['Ctrl+A'], self.canvas.select_all),
                ('Delete', ['Delete', 'Backspace'], self.canvas.delete_hovered_or_selected)):
            action = QAction(text, self)
            action.setShortcuts([QKeySequence(k) for k in shortcuts])
            action.triggered.connect(slot)
            self.addAction(action)

    def _menu_action(self, menu, text, slot, shortcut=None, checkable=False, checked=False,
                     on_trigger=False):
        """Adds a menu entry;
        a checkable one calls ``slot`` when toggled, unless ``on_trigger``
        (then also when the checked entry is chosen again)."""
        action = menu.addAction(text)
        action.setCheckable(checkable)
        action.setChecked(checked)
        (action.toggled if checkable and not on_trigger else action.triggered).connect(slot)
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
            self.addAction(action)          # the shortcut works with the menu closed
        return action

    def _view_button(self):
        button = QToolButton(text='View ▾', popupMode=QToolButton.InstantPopup)
        menu = QMenu(button)
        styles = QActionGroup(self, exclusive=True)
        style = self.settings.value('images', 'faded')
        style = style if style in IMAGE_STYLES else 'faded'
        self.canvas.show['images'] = style
        self.image_actions = {}
        self._shown_style = style if style != 'hidden' else 'faded'
        for key, text in IMAGE_STYLES.items():
            action = self._menu_action(  # 4 on the checked entry switches back
                menu, text, lambda _=False, k=key: self._image_style_chosen(k),
                IMAGE_SHORTCUTS.get(key), checkable=True, checked=key == style, on_trigger=True)
            styles.addAction(action)
            self.image_actions[key] = action
        menu.addSeparator()
        for key, (text, shortcut) in VIEW_TOGGLES.items():
            if key == 'hints':      # on by default, remembered
                self.canvas.show[key] = self.settings.value('hints', 'true') == 'true'
            self._menu_action(menu, text, lambda on, k=key: self._toggle_view(k, on), shortcut,
                              checkable=True, checked=self.canvas.show[key])
        menu.addSeparator()
        self._menu_action(menu, 'Next asymmetric unit', self.next_unit, '5')
        self.frame_action = self._menu_action(menu, 'Next orientation of the axes',
                                              self.molecule.next_frame)
        menu.aboutToShow.connect(self._enable_next_frame)
        self._menu_action(menu, 'Fit the molecule', self.canvas.fit, 'F')
        self._menu_action(menu, 'Dark mode', self._toggle_dark, 'Ctrl+D', checkable=True,
                          checked=self.theme is DARK)
        menu.addSeparator()
        larger = self._menu_action(menu, 'Larger text', lambda: self.scale_text(1.1), 'Ctrl++')
        larger.setShortcuts([QKeySequence('Ctrl++'), QKeySequence('Ctrl+=')])
        self._menu_action(menu, 'Smaller text', lambda: self.scale_text(1 / 1.1), 'Ctrl+-')
        self._menu_action(menu, 'Normal text size', lambda: self.scale_text(None), 'Ctrl+0')
        button.setMenu(menu)
        return button

    def _enable_next_frame(self):
        """Locked, the atoms are stored in the standard axes: no other orientation."""
        locked = self.molecule.locked_group and not self.molecule.displacing
        self.frame_action.setEnabled(not locked and self.molecule.analysis().frame_count > 1)

    def next_unit(self):
        number, count = self.molecule.next_unit()
        self.statusBar().showMessage(
            f'asymmetric unit {number} of {count}' if count > 1
            else 'there is only one asymmetric unit', 4000)

    def _image_style_chosen(self, style):
        """Handles a choice from the menu or a shortcut;
        the asymmetric unit (4) toggles back to the last style."""
        if style == 'hidden' and self.canvas.show['images'] == 'hidden':
            style = self._shown_style
        self._set_image_style(style)

    def _set_image_style(self, style):
        if style != 'hidden':
            self._shown_style = style
        if hasattr(self, 'image_actions'):
            self.image_actions[style].setChecked(True)
        self.canvas.show['images'] = style
        self.settings.setValue('images', style)
        self.canvas.update()

    def _export_button(self):
        button = QToolButton(text='Export ▾', popupMode=QToolButton.InstantPopup)
        menu = QMenu(button)
        self._menu_action(menu, 'Export…  (Qray block, xyz or Z-matrix)', self.export, 'Ctrl+E')
        self._menu_action(menu, 'Scan: reference + direction (along)…',
                          lambda: self.save_scan('along'))
        self._menu_action(menu, 'Scan: reference + end point (towards)…',
                          lambda: self.save_scan('towards'))
        menu.addSeparator()
        self._menu_action(menu, 'Figure…  (SVG, PDF, PNG or JPG of the view)', self.export_figure,
                          'Ctrl+Shift+E')
        save = QAction(self, shortcut=QKeySequence('Ctrl+S'))
        save.triggered.connect(self.export)
        self.addAction(save)
        self.scan_actions = menu.actions()[1:3]
        menu.aboutToShow.connect(self._enable_scan_export)
        button.setMenu(menu)
        return button

    def _enable_scan_export(self):
        molecule = self.molecule
        moved = molecule.displacing and np.abs(molecule.displacement).max() > 1e-6
        for action in self.scan_actions:
            action.setEnabled(bool(moved))
            action.setToolTip('' if moved else 'Displace atoms in displacement mode first')

    # ------------------------------------------------------------------ slots
    def _molecule_changed(self, reanalysed):
        self.canvas.update()
        if reanalysed:
            self._refresh_timer.start()
        molecule = self.molecule
        for action, on in ((self.lock_action, molecule.irrep_lock if molecule.displacing
                            else bool(molecule.locked_group)),
                           (self.displace_action, molecule.displacing)):
            action.blockSignals(True)
            action.setChecked(on)
            action.blockSignals(False)
        self.relax_action.setEnabled(not molecule.displacing)
        self.update_label_box()

    def relax(self):
        moved = self.molecule.relax()
        self.statusBar().showMessage(f'relaxed: atoms moved up to {moved:.3f} Å' if moved
                                     else 'nothing to relax', 5000)

    def atom_menu(self, atom, where):
        """Opens the right-click menu of an atom: arrows, group, fix.
        Group and fix act on the selection if the atom is in it, else on the atom;
        both with their groups."""
        molecule, canvas = self.molecule, self.canvas
        if atom not in canvas.selection:
            canvas.set_selection([atom])
        chosen = molecule.with_groups(canvas.selection)
        menu = QMenu(self)
        menu.addAction('Move along x, y, z (arrows)', lambda: canvas.show_arrows(atom))
        menu.addSeparator()
        if any(atom in g for g in molecule.groups):
            menu.addAction('Ungroup', lambda: molecule.ungroup([atom]))
        else:
            group = menu.addAction(f'Group the {len(chosen)} selected atoms (move as one)',
                                   lambda: molecule.group_atoms(chosen))
            group.setEnabled(len(chosen) > 1)
        if molecule.is_fixed(atom):
            menu.addAction('Unfix', lambda: molecule.fix_atoms(chosen + [atom], on=False))
        else:
            noun = 'atom' if len(chosen) == 1 else f'{len(chosen)} atoms'
            menu.addAction(f'Fix the {noun} for good (with orbits)',
                           lambda: molecule.fix_atoms(chosen))
        menu.popup(where.toPoint())
        return menu

    def _set_tool(self, tool):
        self.canvas.set_tool(tool)
        self.update_label_box()

    def _box_shows_selection(self):
        """Tells whether the label box stands for the selected atoms, not for the brush."""
        return self.canvas.tool == 'move' and bool(self.canvas.selection)

    def update_label_box(self):
        """Shows the label of the selected atoms (move tool; blank if they differ),
        else the brush."""
        box, label = self.label_box, self.canvas.brush.label
        if self._box_shows_selection():
            labels = {self.molecule.atoms[i].label for i in self.canvas.selection}
            label = labels.pop() if len(labels) == 1 else ''
        try:
            if Atom.from_label(box.currentText(), [0, 0, 0]).label == label:
                return           # says so already, perhaps as D for H(2), or is being typed
        except ValueError:
            pass
        box.blockSignals(True)
        box.setCurrentIndex(box.findText(label))
        box.setEditText(label)
        box.blockSignals(False)

    def _replace_selected(self):
        """Turns the selected atoms into the element of the label box (move tool)."""
        text = self.label_box.currentText()
        if not self._box_shows_selection() or not text.strip():
            return
        if self.molecule.displacing:
            self.statusBar().showMessage('leave displacement mode to replace atoms', 4000)
        else:
            try:
                self.molecule.set_labels(self.canvas.selection, *parse_label(text))
            except ValueError as ex:
                self.statusBar().showMessage(str(ex), 4000)
        self.update_label_box()
        self.canvas.setFocus()      # so that Del and the tool keys work again

    def _set_brush(self, text):
        if self._box_shows_selection():
            return               # _replace_selected waits for Enter
        try:
            self.canvas.brush = Atom.from_label(text, [0, 0, 0])
        except ValueError:
            return               # still typing
        self.tool_actions['draw'].setChecked(True)

    def _toggle_view(self, key, on):
        self.canvas.show[key] = on
        if key == 'hints':
            self.settings.setValue('hints', 'true' if on else 'false')
        self.canvas.update()

    def _displace(self, on):
        if not on:
            self.molecule.leave_displacement()
        elif not self.molecule.enter_displacement():
            self.statusBar().showMessage('displacement mode needs atoms that fit their group',
                                         4000)
            self.displace_action.setChecked(False)
            return
        else:
            self.tool_actions['move'].setChecked(True)
        self.canvas.update()

    def choose_group(self, name):
        """Applies a group from the group list:
        describe in a subgroup, or force a group (build mode)."""
        count = len(self.molecule.atoms)
        moved = self.molecule.choose_group(name)
        if self.molecule.locked_group == name and not self.molecule.displacing:
            atoms, unique = len(self.molecule.atoms), len(self.molecule.unique_atoms)
            message = f'{name}: {unique} unique atoms, {atoms} atoms'
            if atoms != count:
                message += f' (were {count})'
            if moved > 1e-6:
                message += f'; snapped up to {moved:.3f} Å onto symmetry elements'
            self.statusBar().showMessage(message, 6000)
            self.canvas.fit()

    def _lock(self, on):
        if not self.molecule.lock(on):
            self.statusBar().showMessage('cannot lock: the geometry does not fit the group', 4000)
            self.lock_action.setChecked(False)
        self.canvas.fit()

    def _show_new_molecule(self):
        self.canvas.set_selection([])
        self.canvas.fit()
        self.panel.refresh()

    def load_preset(self, name):
        self.molecule.set_atoms(PRESETS[name]())
        self._show_new_molecule()

    def new_molecule(self):
        self.molecule.set_atoms([])
        self._show_new_molecule()

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Open', '',
                                              'Molecules (*.xyz *.inp *.in *.qray *.txt);;All (*)')
        if path:
            self.load_path(path)

    def load_path(self, path):
        try:
            text = read_file(path)
            if re.search(r'\bgeometry\s*[{(]', text, re.I):
                geo = read_qray(text, base_dir=Path(path).parent)
                self.molecule.set_atoms(geo.atoms, locked_group=geo.group,
                                        electronic_group=geo.electronic_group)
            else:
                self.molecule.set_atoms(read_xyz(text))
        except (OSError, ValueError) as ex:
            QMessageBox.warning(self, 'Open', f'Could not read {path}:\n{ex}')
            return
        self._show_new_molecule()

    def export(self):
        """Exports the molecule through one dialog;
        the file type picks the format (the extension, else the filter)."""
        path, chosen = QFileDialog.getSaveFileName(self, 'Export', 'geometry.inp',
                                                   ';;'.join(EXPORT_FILTERS))
        if not path:
            return
        path = Path(path)
        by_suffix = {'.xyz': 'xyz', '.gzmt': 'gzmt'}
        kind = by_suffix.get(path.suffix.lower()) or EXPORT_FILTERS.get(chosen, 'qray')
        note = ''
        if kind == 'xyz':
            path = path.with_suffix('.xyz')
            group = self.molecule.analysis().description_group
            path.write_text(write_xyz(self.molecule.atoms, f'description group {group}'),
                            encoding='utf-8')
        elif kind == 'gzmt':
            path = path.with_suffix('.gzmt')
            try:
                text = write_zmatrix(self.molecule.atoms, self.molecule.bonds())
            except ValueError as ex:
                self.statusBar().showMessage(f'Z-matrix: {ex}', 8000)
                return
            path.write_text(text, encoding='utf-8')
            if any(a.isotope for a in self.molecule.atoms):
                note = ' (without the isotopes)'
        else:
            path.write_text(self.panel.qray_block.toPlainText(), encoding='utf-8')
        self.statusBar().showMessage(f'wrote {path.name}{note}', 4000)

    def export_figure(self):
        """Saves the view as a figure, cropped;
        the extension picks SVG, PDF, PNG or JPG."""
        path, chosen = QFileDialog.getSaveFileName(self, 'Figure', 'molecule.svg',
                                                   ';;'.join(FIGURE_FILTERS))
        if not path:
            return
        path = Path(path)
        if path.suffix.lower() not in ('.svg', '.pdf', '.png', '.jpg', '.jpeg'):
            path = path.with_suffix(FIGURE_FILTERS[chosen] if chosen in FIGURE_FILTERS
                                    else '.svg')
        save_figure(self.canvas, path)
        self.statusBar().showMessage(f'wrote {path.name}', 4000)

    def save_scan(self, kind):
        """Writes <name>.inp with a Qray scan block, <name>-at.xyz (the reference)
        and <name>-along.xyz (the displacement) or <name>-towards.xyz (the end
        point), all in the highest group the reference and the displaced
        geometry share, with the same atoms in the same order."""
        path, _ = QFileDialog.getSaveFileName(self, 'Export the scan', 'scan.inp',
                                              'Qray input (*.inp *.in *.txt)')
        if not path:
            return
        path = Path(path)
        group, labels, reference, d = self.molecule.scan_files()
        stem = path.with_suffix('')
        at, direction = Path(f'{stem}-at.xyz'), Path(f'{stem}-{kind}.xyz')
        second = d if kind == 'along' else reference + d
        atoms = [Atom.from_label(label, x) for label, x in zip(labels, reference)]
        at.write_text(write_xyz(atoms, f'reference geometry, {group} (shared with the scan)'),
                      encoding='utf-8')
        what = 'displacement vector (Å)' if kind == 'along' else 'end point'
        direction.write_text(write_xyz([a.moved_to(x) for a, x in zip(atoms, second)],
                                       f'{what}, same atoms and order as {at.name}'),
                             encoding='utf-8')
        path.write_text(scan_block(at.name, kind, direction.name, d), encoding='utf-8')
        self.statusBar().showMessage(f'wrote {path.name}, {at.name}, {direction.name}', 6000)

def main():
    app = QApplication(sys.argv)
    app.setApplicationName('Ocellus')
    app.setDesktopFileName('ocellus')     # Wayland takes the icon from ocellus.desktop
    window = MainWindow()
    if len(sys.argv) > 1:
        window.load_path(sys.argv[1])
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
