"""Start of the standalone app.

``--self-check DIR`` opens a molecule, finds its group and writes a figure of each kind to DIR:
a build that lacks a part of Qt or numpy fails here, not at the user.
"""
import sys
from pathlib import Path

from ocellus.app import MainWindow, main

WATER = '3\nwater\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n'


def self_check(folder):
    from PySide6.QtWidgets import QApplication

    from ocellus.app import ICON
    from ocellus.figure import save_figure

    app = QApplication(sys.argv[:1])
    window = MainWindow()
    window.show()
    xyz = folder / 'water.xyz'
    xyz.write_text(WATER)
    window.load_path(xyz)
    app.processEvents()
    group = window.molecule.analysis().electronic_group
    if group != 'C2v':
        raise RuntimeError(f'water is {group}, not C2v')
    if not ICON.is_file():
        raise RuntimeError(f'{ICON} is missing')
    for kind in ('svg', 'pdf', 'png', 'jpg'):
        save_figure(window.canvas, folder / f'water.{kind}')
    (folder / 'passed').write_text(app.platformName())


if __name__ == '__main__':
    if sys.argv[1:2] == ['--self-check']:
        self_check(Path(sys.argv[2]))
    else:
        main()
