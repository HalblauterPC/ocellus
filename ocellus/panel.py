"""Right-hand panel: the groups, the atom table and the Qray block."""
from __future__ import annotations

import re

import numpy as np
from PySide6.QtCore import QEvent, QRegularExpression, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QGuiApplication, QRegularExpressionValidator
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from . import pointgroups as pg
from .elements import parse_label
from .io import read_qray, write_qray
from .theme import lock_pixmap

COLUMNS = ['#', 'Atom', 'x', 'y', 'z', 'Site', 'Γ (orbit)']
ATOM = Qt.UserRole              # item data: the atom index
PARAMETER = Qt.UserRole + 1     # item data per coordinate column: the free parameter's name
# QDoubleValidator would read '.' or ',' as a thousands separator, by locale
NUMBER = QRegularExpressionValidator(QRegularExpression(r'-?\d*[.,]?\d*'))
EDITABLE_COLUMNS = {1, 2, 3, 4}
COORDINATE_COLUMNS = {2, 3, 4}


def number(text):
    """Returns the finite number typed with a decimal point or comma, else ValueError."""
    value = float(text.replace(',', '.'))
    if not np.isfinite(value):
        raise ValueError(f'{text!r} is not a number')
    return value


def group_html(name):
    """Returns the HTML of a group name: 'C3v' -> 'C<sub>3v</sub>'."""
    match = re.match(r'^([A-Z])(.+)$', name or '')
    return f'{match.group(1)}<sub>{match.group(2)}</sub>' if match else name


def caption(text):
    return QLabel(text, objectName='caption')


class Panel(QWidget):
    # px, until the user drags the lines between the sections
    DEFAULT_HEIGHTS = {'table': 270, 'block': 200}
    MAX_FITTING_LISTED = 12              # longer lists stay in the family fly-outs
    def __init__(self, main_window):
        super().__init__(objectName='panel')
        self.main_window, self.molecule = main_window, main_window.molecule
        self.digits = 6                   # decimals in the Qray block
        self._items = {}                  # atom index -> its row in the tree
        self._expanded = set()            # orbits (unique atom) the user expanded
        self._updating = False            # True while the table is filled
        self._table_group = None          # group shown in the character table
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        layout.addWidget(self._group_card())
        self.sections = QSplitter(Qt.Vertical, objectName='sections', childrenCollapsible=False)
        self.sections.setHandleWidth(11)
        for section in (self._character_table_section(), self._atom_section(),
                        self._qray_section()):
            self.sections.addWidget(section)
        self.sections.setStretchFactor(1, 1)        # a taller window: a longer atom list
        self.sections.splitterMoved.connect(self._keep_heights)
        layout.addWidget(self.sections, 1)

    # ------------------------------------------------- sections and their heights
    def _section(self, *parts):
        """Returns a widget with ``parts`` (widgets and layouts) from top to bottom."""
        section = QWidget()
        layout = QVBoxLayout(section)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        for part in parts:
            layout.addWidget(part) if isinstance(part, QWidget) else layout.addLayout(part)
        return section

    def _atom_section(self):
        head = self._row(caption('ATOMS'), None, self._free_box(), self._expand_all_box())
        section = self._section(head, self._atom_tree(), self._measure_row(),
                                self._constraint_list())
        self.tree.setMinimumHeight(90)
        return section

    def _qray_section(self):
        copy = QPushButton('Copy')
        copy.clicked.connect(
            lambda: QGuiApplication.clipboard().setText(self.qray_block.toPlainText()))
        self.qray_block = QPlainTextEdit()
        self.qray_block.setToolTip('Edit the block and press Enter to apply it\n'
                                   'Shift+Enter: new line')
        self.qray_block.installEventFilter(self)
        self.qray_block.setMinimumHeight(60)
        return self._section(self._row(caption('QRAY INPUT (UNIQUE ATOMS)'), None, copy),
                             self.qray_block)

    def _height(self, key):
        return self.main_window.settings.value(f'{key}_height', self.DEFAULT_HEIGHTS[key],
                                               type=int)

    def _set_heights(self):
        """Sets the table and the Qray block as tall as the user left them
        (the table no taller than its rows);
        the atom list gets the rest."""
        table = self.sections.widget(0)
        full = self.table_toggle.sizeHint().height()
        if self.table_toggle.isChecked():
            full += table.layout().spacing() + self._table_height
        table.setMaximumHeight(full)
        self.sections.handle(1).setEnabled(self.table_toggle.isChecked())
        top, block = min(full, self._height('table')), self._height('block')
        room = self.sections.height() - 2 * self.sections.handleWidth()
        self.sections.setSizes([top, max(room - top - block, 0), block])

    def _keep_heights(self, _position, handle):
        """Remembers the height set by dragging a line
        (1: under the table, 2: above the Qray block)."""
        key, section = {1: ('table', 0), 2: ('block', 2)}[handle]
        if key == 'block' or self.table_toggle.isChecked():
            self.main_window.settings.setValue(f'{key}_height', self.sections.sizes()[section])

    def showEvent(self, event):
        super().showEvent(event)
        self._set_heights()

    @staticmethod
    def _row(*widgets):
        """Returns a horizontal layout; None is a stretch."""
        row = QHBoxLayout()
        for w in widgets:
            row.addStretch() if w is None else row.addWidget(w)
        return row

    def _group_card(self):
        card = QFrame(objectName='card')
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 8, 14, 10)
        self.lock_badge = caption('')
        self.lock_icon = QLabel()                 # a padlock
        layout.addLayout(self._row(caption('DESCRIPTION GROUP'), None, self.lock_icon,
                                   self.lock_badge))
        self.group_label = QLabel('C1', objectName='group', textFormat=Qt.RichText)
        self.details = QLabel('', objectName='sub', textFormat=Qt.RichText, wordWrap=True)
        layout.addWidget(self.group_label)
        layout.addWidget(self.details)
        self.group_button = QToolButton(objectName='groups', popupMode=QToolButton.InstantPopup,
                                        minimumWidth=90)
        self.group_button.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.group_button.setToolTip('The group the geometry is written in. '
                                     'On top: the subgroups that fit; below, by family: any '
                                     'group, to force the atoms into it (this locks)')
        self.group_menu = QMenu(self.group_button)
        self.group_button.setMenu(self.group_menu)
        self.frame_button = QPushButton('⟳ frame')
        self.frame_button.setToolTip('Next equivalent orientation of the standard frame  [5]')
        self.frame_button.clicked.connect(self.molecule.next_frame)
        self.tolerance = QDoubleSpinBox(decimals=3, minimum=0.001, maximum=0.8, singleStep=0.01)
        self.tolerance.setValue(self.molecule.tol)
        self.tolerance.setButtonSymbols(QAbstractSpinBox.NoButtons)    # wheel and arrows
        self.tolerance.setToolTip('Tolerance of the symmetry detection')
        self.tolerance.setKeyboardTracking(False)    # applied on Enter, not per keystroke
        self.tolerance.valueChanged.connect(self.molecule.set_tolerance)
        layout.addLayout(self._row(QLabel('describe in'), self.group_button, self.frame_button,
                                   None, QLabel('tol Å'), self.tolerance))
        return card

    def _character_table_section(self):
        """Builds a collapsible character table of the description group."""
        self.table_toggle = QToolButton(objectName='section', checkable=True)
        self.table_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.table_toggle.setToolTip('Classes (hover a header for its operations), '
                                     'characters, and the functions each irrep carries')
        self.character_table = QTableWidget(editTriggers=QAbstractItemView.NoEditTriggers,
                                            selectionMode=QAbstractItemView.NoSelection,
                                            objectName='characters')
        self.character_table.horizontalHeader().setMinimumSectionSize(24)
        self.character_table.verticalHeader().setDefaultSectionSize(22)
        self.character_table.setMinimumHeight(70)
        self._table_height = 0          # px, of all its rows
        is_open = self.main_window.settings.value('character_table', False, type=bool)
        self.table_toggle.setChecked(is_open)
        self.character_table.setVisible(is_open)
        self.table_toggle.setArrowType(Qt.DownArrow if is_open else Qt.RightArrow)
        self.table_toggle.toggled.connect(self._show_character_table)
        return self._section(self.table_toggle, self.character_table)

    def _show_character_table(self, on):
        self.character_table.setVisible(on)
        self.table_toggle.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self.main_window.settings.setValue('character_table', on)
        self._set_heights()

    def _fill_character_table(self, name):
        """Fills the character table.
        Rows: irreps;
        columns: classes in textbook order, then the functions."""
        self._table_group = name
        self.table_toggle.setText(f'CHARACTER TABLE  {name}')
        headers, rows = pg.character_table_rows(name)
        ops = pg.standard_operations(name)
        table = self.character_table
        table.clear()
        table.setColumnCount(len(headers) + 1)
        table.setRowCount(len(rows))
        table.setHorizontalHeaderLabels(headers + ['functions'])
        for column, (_, members) in enumerate(pg.labelled_classes(name)):
            table.horizontalHeaderItem(column).setToolTip(
                '\n'.join(pg.describe_operation(ops[i]) for i in members))
        table.setVerticalHeaderLabels([label for label, _, _ in rows])
        for row, (_, characters, functions) in enumerate(rows):
            for column, value in enumerate(characters):
                text = f'{round(value):d}' if abs(value - round(value)) < 1e-6 else f'{value:.3f}'
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                table.setItem(row, column, item)
            table.setItem(row, len(characters), QTableWidgetItem(functions))
        table.resizeColumnsToContents()
        table.horizontalHeader().setStretchLastSection(True)
        self._table_height = (table.horizontalHeader().sizeHint().height()
                              + table.verticalHeader().length() + 2 * table.frameWidth() + 2)
        self._set_heights()

    def _expand_all_box(self):
        self.expand_all = QCheckBox('expand all')
        self.expand_all.setToolTip('Show the symmetry images under each orbit')
        self.expand_all.toggled.connect(self._expand_all)
        return self.expand_all

    def _free_box(self):
        self.free_box = QCheckBox('free parameters', checked=True)
        self.free_box.setToolTip('Locked: each orbit shows only the coordinates it can change '
                                 'without leaving its site (axis: z; plane: two; r = distance '
                                 'from the axis); editing one moves the orbit')
        self.free_box.toggled.connect(lambda _: self.refresh())
        return self.free_box

    def _free_mode(self):
        """Returns whether the coordinate columns show free parameters (locked build mode)."""
        molecule = self.molecule
        return self.free_box.isChecked() and bool(molecule.locked_group) and not molecule.displacing

    def _expand_all(self, on):
        self.tree.expandAll() if on else self.tree.collapseAll()

    def _atom_tree(self):
        """Builds the atom tree:
        one row per orbit (its unique atom, ×n), the images folded underneath."""
        self.tree = QTreeWidget(columnCount=len(COLUMNS))
        self.tree.setHeaderLabels(COLUMNS)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tree.itemDoubleClicked.connect(self._edit)
        self.tree.setIndentation(14)
        self.tree.setUniformRowHeights(True)
        header = self.tree.header()
        for k in range(len(COLUMNS) - 1):
            header.setSectionResizeMode(k, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(len(COLUMNS) - 1, QHeaderView.Stretch)
        header.setStretchLastSection(True)
        self.tree.itemChanged.connect(self._cell_edited)
        self.tree.itemSelectionChanged.connect(self._tree_selection_changed)
        self.tree.itemExpanded.connect(lambda item: self._expanded.add(item.data(0, ATOM)))
        self.tree.itemCollapsed.connect(lambda item: self._expanded.discard(item.data(0, ATOM)))
        return self.tree

    # ---------------------------------------------------------------- refresh
    def refresh(self):
        molecule, result = self.molecule, self.molecule.analysis()
        locked = bool(molecule.locked_group)
        self._updating = True
        self.group_label.setText(group_html(result.description_group))
        self.details.setText(self._details_html(result))
        self._show_lock()
        self._fill_group_box(result)
        self.frame_button.setEnabled(not locked and result.frame_count > 1)
        if result.description_group != self._table_group:
            self._fill_character_table(result.description_group)
        self._fill_tree(result)
        self.update_measurement()
        self.update_constraints()
        self._fill_qray_block()
        self._updating = False

    def _details_html(self, result):
        """Returns the details:
        electronic and highest group, order, atom counts and any error."""
        molecule = self.molecule
        first = f'electronic group {group_html(result.electronic_group)}'
        if molecule.electronic_group:
            first += f' (forced: {group_html(molecule.electronic_group)})'
        if result.description_group != result.highest_description_group:
            first += (' · highest description group '
                      + group_html(result.highest_description_group))
        order = len(result.operations) if result.operations is not None else 1
        lines = [first, f'order {order} · {len(molecule.atoms)} atoms · '
                        f'{len(result.unique)} unique']
        if not result.valid:
            error = self.main_window.theme.error
            lines.append(f'<span style="color:{error}">{result.message}</span>')
        return '<br>'.join(lines)

    def _show_lock(self):
        """Sets the badge in the group card: locked, displaced or neither."""
        molecule, theme = self.molecule, self.main_window.theme
        self.lock_icon.clear()
        if molecule.displacing:
            self.lock_badge.setText(f'DISPLACED FROM {group_html(molecule.reference_group)}')
        elif molecule.locked_group:
            self.lock_badge.setText('LOCKED')
            size = round(12 * self.main_window.ui_scale)
            self.lock_icon.setPixmap(lock_pixmap(theme.muted, size))
        else:
            self.lock_badge.setText('')

    def _fill_group_box(self, result):
        """Fills the group menu: the subgroups that fit (describe in), then in build
        mode every group by family, as fly-outs (force)."""
        menu, molecule = self.group_menu, self.molecule
        for family_menu in menu.findChildren(QMenu):
            family_menu.deleteLater()       # clear() keeps submenus alive
        menu.clear()
        self.group_button.setText(f'{result.description_group}  ▾')
        fitting = list(result.group_choices)
        # a lone atom or a linear molecule fits dozens: the fly-outs tick them
        long_list = len(fitting) > self.MAX_FITTING_LISTED and not molecule.displacing
        self._menu_caption(menu, 'FITS THIS GEOMETRY' + ('  (✓ below)' if long_list else ''))
        for name in [result.description_group] if long_list else fitting:
            self._group_action(menu, name, current=name == result.description_group)
        if molecule.displacing:
            return
        menu.addSeparator()
        self._menu_caption(menu, 'FORCE INTO')
        for family, names in pg.group_families().items():
            sub = menu.addMenu(family)
            for name in names:
                self._group_action(sub, name, current=name == result.description_group,
                                   fits=name in fitting)

    @staticmethod
    def _menu_caption(menu, text):
        label = QLabel(text, objectName='caption')
        label.setContentsMargins(12, 4, 12, 2)
        action = QWidgetAction(menu)
        action.setDefaultWidget(label)
        menu.addAction(action)

    def _group_action(self, menu, name, current=False, fits=False):
        action = menu.addAction(name + ('   ✓ fits' if fits and not current else ''))
        action.setData(name)
        action.setCheckable(True)
        action.setChecked(current)
        action.triggered.connect(lambda _=False, n=name: self.main_window.choose_group(n))
        return action

    def _orbits(self, result):
        """Returns [(unique atom, images)] in atom order.
        In displacement mode the orbits are the reference's,
        so that each has one irrep drop-down."""
        if self.molecule.displacing:
            reference = self.molecule.reference_analysis()
            orbit, unique = reference.orbit, reference.unique
        else:
            orbit, unique = result.orbit, result.unique
        if orbit is None:
            return [(i, []) for i in range(len(self.molecule.atoms))]
        groups = []
        for u in sorted(unique, key=lambda i: orbit[i]):
            images = [int(j) for j in np.where(orbit == orbit[u])[0] if j != u]
            groups.append((int(u), images))
        return sorted(groups)

    def _fill_tree(self, result):
        tree = self.tree
        self._updating = True
        tree.clear()
        self._items = {}
        free = ['free', '', ''] if self._free_mode() else COLUMNS[2:5]
        tree.setHeaderLabels(COLUMNS[:2] + free + COLUMNS[5:])
        for u, images in self._orbits(result):
            top = self._atom_row(tree, u, result, count=1 + len(images))
            for j in images:
                self._atom_row(top, j, result)
            top.setExpanded(self.expand_all.isChecked() or u in self._expanded)
        if self.molecule.displacing:
            self._irrep_boxes()
        elif self.molecule.locked_group:
            self._site_buttons(result)
        self.show_selection(self.main_window.canvas.selection)

    def _atom_row(self, parent, i, result, count=None):
        """Builds the row of atom i;
        ``count``: its orbit's size if it is the unique atom."""
        unique = count is not None
        number = f'{i + 1}  ×{count}' if unique and count > 1 else f'{i + 1}'
        texts, names = self._coordinate_cells(i, unique)
        cells = [number, self.molecule.atoms[i].label, *texts,
                 result.site_group[i] if result.site_group else '',
                 result.orbit_irreps[i] if result.orbit_irreps else '']
        item = QTreeWidgetItem(parent, cells)
        item.setData(0, ATOM, i)
        for column, name in zip(sorted(COORDINATE_COLUMNS), names):
            item.setData(column, PARAMETER, name)
        item.setToolTip(len(cells) - 1, cells[-1])        # long Γ are elided
        item.setFlags(item.flags() | Qt.ItemIsEditable)
        muted = QColor(self.main_window.theme.muted)
        for column in range(len(cells)):
            font = item.font(column)
            if column in COORDINATE_COLUMNS:
                item.setTextAlignment(column, Qt.AlignRight | Qt.AlignVCenter)
                font = QFont('DejaVu Sans Mono', 10)
            if unique:
                font.setBold(True)
            else:
                item.setForeground(column, muted)
            item.setFont(column, font)
        self._items[i] = item
        return item

    def _coordinate_cells(self, i, unique):
        """Returns (texts, free parameter names) of atom i's three coordinate columns."""
        def text(value):
            return f'{value if abs(value) >= 5e-6 else 0.0:.5f}'

        if not self._free_mode():
            return [text(v) for v in self.molecule.atoms[i].position], [None] * 3
        if not unique:
            return [''] * 3, [None] * 3          # images follow
        params = self.molecule.free_parameters(i)
        padding = 3 - len(params)
        return ([f'{name} {text(value)}' for name, _, value in params] + [''] * padding,
                [name for name, _, _ in params] + [None] * padding)

    def _irrep_boxes(self):
        """Sets up the displacement mode: on each orbit's row a drop-down of the irreps its
        displacements contain;
        the images show the choice."""
        molecule = self.molecule
        reference = molecule.reference_analysis()
        column = len(COLUMNS) - 1
        for i, item in self._items.items():
            k = int(reference.orbit[i])
            chosen = molecule.chosen_irrep(k)
            if item.parent() is not None:
                item.setText(column, f'in {chosen or "—"}')
                continue
            box = QComboBox()
            labels = molecule.orbit_irrep_labels(k)
            box.addItems(labels)
            box.setToolTip(f'{reference.orbit_irreps[i]} ({molecule.reference_group}): with the '
                           'lock on, the orbit moves only in the chosen irrep')
            if chosen in labels:
                box.setCurrentIndex(labels.index(chosen))
            else:
                box.setCurrentIndex(-1)
                box.setPlaceholderText('fixed')
            box.activated.connect(
                lambda index, k=k, b=box: self.molecule.set_irrep(k, b.itemText(index)))
            item.setText(column, '')
            self.tree.setItemWidget(item, column, box)

    SITE_COLUMN = 5

    def _site_buttons(self, result):
        """Sets up the locked build mode: on each orbit's row a menu of the sites
        the orbit can take (centre, an axis, a plane, general) with their Γ;
        choosing one moves the unique atom there, and images appear or merge."""
        for i, item in self._items.items():
            if item.parent() is not None:
                continue
            button = QToolButton(objectName='site', popupMode=QToolButton.InstantPopup,
                                 text=f'{result.site_group[i]} ▾', autoRaise=True)
            button.setToolTip('Move the orbit to another kind of site')
            menu = QMenu(button)
            menu.aboutToShow.connect(lambda i=i, m=menu: self._fill_site_menu(i, m))
            button.setMenu(menu)
            item.setText(self.SITE_COLUMN, '')
            self.tree.setItemWidget(item, self.SITE_COLUMN, button)

    def _fill_site_menu(self, i, menu):
        menu.clear()
        self._menu_caption(menu, 'MOVE THE ORBIT TO A SITE')
        for site in self.molecule.site_choices(i):
            where = {'general': 'general position', 'centre': 'at the centre'}.get(
                site.element, f'on {site.element}')
            text = f'{site.site_group}  {where}   ×{site.count}     Γ = {site.irreps}'
            action = menu.addAction(text)
            action.setCheckable(True)
            action.setChecked(site.current)
            action.triggered.connect(lambda _=False, s=site: self._set_site(i, s))

    def _set_site(self, i, site):
        if site.current:
            return
        index = self.molecule.set_site(i, site)
        self.main_window.canvas.set_selection([index])

    # -------------------------------------------------------------- Qray block
    def _fill_qray_block(self):
        """Fills the block with the current geometry; text being edited is kept."""
        block = self.qray_block
        block.setReadOnly(self.molecule.displacing)     # applying would leave the mode
        if block.hasFocus() and block.document().isModified():
            return
        group, atoms = self.molecule.unique_atom_block()
        block.setPlainText(write_qray(group, atoms, self.digits,
                                     electronic_group=self.molecule.electronic_group))
        block.document().setModified(False)

    def eventFilter(self, watched, event):
        """Handles the keys of the Qray block:
        Enter applies it;
        Shift+Enter is a new line."""
        if (watched is self.qray_block and event.type() == QEvent.KeyPress
                and event.key() in (Qt.Key_Return, Qt.Key_Enter)
                and not event.modifiers() & Qt.ShiftModifier
                and not self.qray_block.isReadOnly()):
            self.apply_qray_block()
            return True
        return super().eventFilter(watched, event)

    def apply_qray_block(self):
        """Applies the edited block: with a group line the atoms are the
        unique ones (locked);
        without, all atoms.
        Errors keep the text."""
        try:
            geo = read_qray(self.qray_block.toPlainText())
        except ValueError as ex:
            self.main_window.statusBar().showMessage(f'Qray block: {ex}', 8000)
            return False
        self.qray_block.document().setModified(False)
        self.molecule.set_atoms(geo.atoms, locked_group=geo.group,
                                electronic_group=geo.electronic_group)
        self.main_window.statusBar().showMessage(
            f'applied: {len(self.molecule.atoms)} atoms in {geo.group or "detected group"}',
            4000)
        return True

    # ----------------------------------------------------------- measurement
    MEASURE_SYMBOLS = {'distance': 'r', 'angle': '∠', 'dihedral': 'τ'}

    def _measure_row(self):
        """Builds the measurement row: for 2, 3 or 4 selected atoms,
        their distance, angle or dihedral;
        typing a value moves the last-selected atom (locked: with its images)."""
        self.measure_row = QWidget()
        self.measure_name = QLabel('', objectName='sub')
        self.measure_value = QLineEdit(maximumWidth=110, alignment=Qt.AlignRight)
        self.measure_value.setValidator(NUMBER)
        self.measure_value.setToolTip('Type a value and press Enter: the last-selected atom\n'
                                      'moves; with the lock on, its images follow')
        self.measure_value.returnPressed.connect(self._set_measurement)
        self.measure_unit = QLabel('', minimumWidth=14)
        keep = QPushButton('+ Constraint')
        keep.setToolTip('Keep this measurement in the list below:\n'
                        'it stays shown and can be set again')
        keep.clicked.connect(self._add_constraint)
        row = self._row(caption('MEASURE'), self.measure_name, None, self.measure_value,
                        self.measure_unit, keep)
        row.setContentsMargins(0, 0, 0, 0)
        self.measure_row.setLayout(row)
        self.measure_row.setVisible(False)
        return self.measure_row

    def update_measurement(self):
        molecule = self.molecule
        selection = [i for i in self.main_window.canvas.selection if i < len(molecule.atoms)]
        measured = molecule.measurement(selection)
        self.measure_row.setVisible(measured is not None)
        if measured is None:
            return
        coordinate, value = measured
        self.measure_name.setText(self._measure_name(coordinate))
        self.measure_value.setText(self._measure_text(coordinate, value))
        self.measure_unit.setText(coordinate.unit)

    def _measure_name(self, coordinate):
        atoms = self.molecule.atoms
        names = '–'.join(f'{atoms[i].label}{i + 1}' for i in coordinate.atoms)
        return f'{self.MEASURE_SYMBOLS[coordinate.kind]}  {names}'

    @staticmethod
    def _measure_text(coordinate, value):
        return f'{value:.4f}' if coordinate.kind == 'distance' else f'{value:.2f}'

    def _set_measurement(self):
        self._apply_value(self.main_window.canvas.selection, self.measure_value)

    def _apply_value(self, atoms, field):
        """Sets the measurement of ``atoms`` to the value typed in ``field``."""
        try:
            value = number(field.text())
        except ValueError:
            return
        note = self.molecule.set_measurement(atoms, value)
        self.main_window.statusBar().showMessage(note or 'set', 6000 if note else 2000)
        self.update_measurement()
        self.update_constraints()

    def _constraint_list(self):
        """Builds the list of kept measurements: shown with their current values;
        Enter on one sets that one only."""
        self.constraint_box = QWidget()
        box = QVBoxLayout(self.constraint_box)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(2)
        box.addWidget(caption('CONSTRAINTS'))
        self.constraint_rows = QVBoxLayout()
        self.constraint_rows.setSpacing(2)
        box.addLayout(self.constraint_rows)
        self.constraint_box.setVisible(False)
        return self.constraint_box

    def _add_constraint(self):
        if self.molecule.add_constraint(self.main_window.canvas.selection):
            self.update_constraints()
            self.main_window.canvas.update()

    def _remove_constraint(self, k):
        self.molecule.remove_constraint(k)
        self.update_constraints()
        self.main_window.canvas.update()

    def update_constraints(self):
        while self.constraint_rows.count():
            row = self.constraint_rows.takeAt(0).widget()
            row.deleteLater()
        constraints = self.molecule.valid_constraints()
        self.constraint_box.setVisible(bool(constraints))
        for k, coordinate, value in constraints:
            row = QWidget()
            field = QLineEdit(self._measure_text(coordinate, value), maximumWidth=110,
                              alignment=Qt.AlignRight)
            field.setValidator(NUMBER)
            field.setToolTip('Type a value and press Enter: only this constraint is set')
            field.returnPressed.connect(
                lambda atoms=coordinate.atoms, f=field: self._apply_value(atoms, f))
            remove = QToolButton(text='×')
            remove.setToolTip('Remove the constraint (the atoms stay)')
            remove.clicked.connect(lambda _=False, k=k: self._remove_constraint(k))
            layout = self._row(QLabel(self._measure_name(coordinate), objectName='sub'), None,
                               field, QLabel(coordinate.unit, minimumWidth=14), remove)
            layout.setContentsMargins(0, 0, 0, 0)
            row.setLayout(layout)
            self.constraint_rows.addWidget(row)

    # -------------------------------------------------------------- selection
    def show_selection(self, indices):
        was_updating, self._updating = self._updating, True
        self.tree.clearSelection()
        for i in indices:
            if i in self._items:
                self._items[i].setSelected(True)
        if indices and indices[0] in self._items:
            self.tree.scrollToItem(self._items[indices[0]])
        self._updating = was_updating
        self.update_measurement()

    def _tree_selection_changed(self):
        if not self._updating:
            atoms = [item.data(0, ATOM) for item in self.tree.selectedItems()]
            self.main_window.canvas.set_selection(atoms, emit=False)
            self.main_window.update_label_box()
            self.update_measurement()

    def _edit(self, item, column):
        """Handles a double click: only the label and the coordinates are editable."""
        if column in COORDINATE_COLUMNS and self._free_mode() and not item.data(column, PARAMETER):
            return                       # fixed by symmetry
        if column in EDITABLE_COLUMNS:
            self.tree.editItem(item, column)

    def _cell_edited(self, item, column):
        if self._updating:
            return
        i, text = item.data(0, ATOM), item.text(column)
        try:
            if column == 1:
                self.molecule.set_labels([i], *parse_label(text))
            elif column in COORDINATE_COLUMNS and item.data(column, PARAMETER):
                name = item.data(column, PARAMETER)
                value = number(text.replace('=', ' ').split()[-1])      # "r 1.2", "r = 1.2", "1.2"
                self.molecule.set_free_parameter(i, name, value)
            elif column in COORDINATE_COLUMNS:
                position = self.molecule.atoms[i].position.copy()
                position[column - 2] = number(text)
                self.molecule.push_undo()
                self.molecule.move_atom(i, position)
        except ValueError as ex:
            self.main_window.statusBar().showMessage(str(ex), 4000)
            QTimer.singleShot(0, self.refresh)

