"""Screenshots without a display:  QT_QPA_PLATFORM=offscreen python shot.py [file] [prefix]

Writes <prefix>_plain.png and <prefix>_symmetry.png (planes and axes shown).
"""
import sys

from PySide6.QtWidgets import QApplication

from ocellus.app import MainWindow


def snap(app, window, name):
    window.canvas.fit()
    window.panel.refresh()
    app.processEvents()
    window.grab().save(name)


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.resize(1360, 820)
    window.show()
    if len(sys.argv) > 1 and sys.argv[1]:
        window.load_path(sys.argv[1])
    prefix = sys.argv[2] if len(sys.argv) > 2 else 'shot'
    snap(app, window, f'{prefix}_plain.png')
    window.canvas.show.update(planes=True, axes=True)
    snap(app, window, f'{prefix}_symmetry.png')


if __name__ == '__main__':
    main()
