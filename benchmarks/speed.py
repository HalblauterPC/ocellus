"""How many unique atoms the window handles: the time of an edit until it is drawn.

    .venv/bin/python benchmarks/speed.py [--seed N] [--steps place,move] GROUP [GROUP ...]

For each group, locked, a compact C/H cluster of atoms in general positions grows until
one of three steps takes more than LIMIT seconds:

- place: preview and add one more unique atom
- move:  drag one atom by one mouse step and drop it
- relax: Relax, from the unrelaxed sketch

each including the drawing of view and panel.  The time of Relax depends on the sketch:
compare a few seeds.  Offscreen, with fresh settings.
"""
import argparse
import os
import signal
import sys
import tempfile
import time

import numpy as np

LIMIT = 5.0             # s
GIVE_UP = 5.5           # s: stop Relax here, it is over the limit
SPACING = 1.4           # Å, the least distance between two atoms of the sketch
STEPS = ('place', 'move', 'relax')


class TooSlowError(Exception):
    pass


def stop(*_):
    raise TooSlowError


class Sketch:
    """Unique atoms in general positions, each as close to the centre as there is room."""

    def __init__(self, operations, seed):
        self.operations = operations
        self.rng = np.random.default_rng(seed)
        self.unique, self.all = [], np.zeros((0, 3))
        self.radius = SPACING

    def positions(self, count):
        while len(self.unique) < count:
            p = self._next()
            self.unique.append(p)
            self.all = np.vstack([self.all, self.operations @ p])
        return self.unique[:count]

    def _next(self):
        while True:
            p = self.rng.normal(size=(400, 3))
            p /= np.linalg.norm(p, axis=1)[:, None]
            p *= self.radius * self.rng.random((400, 1)) ** (1 / 3)
            images = np.einsum('gij,cj->cgi', self.operations[1:], p)
            free = np.all(np.linalg.norm(images - p[:, None], axis=2) > SPACING, axis=1)
            p = p[free]
            if len(self.all) and len(p):
                p = p[np.linalg.norm(p[:, None] - self.all, axis=2).min(1) > SPACING]
            if len(p):
                return p[np.linalg.norm(p, axis=1).argmin()]
            self.radius *= 1.03


class Bench:
    def __init__(self, app, window, group, steps, seed):
        from ocellus import pointgroups as pg
        self.app, self.window, self.group, self.steps = app, window, group, steps
        self.sketch = Sketch(pg.standard_operations(group), seed)

    def drawn(self):
        """Draws what an edit left to draw: the view and, after its timer, the panel."""
        self.app.processEvents()
        timer = self.window._refresh_timer
        if timer.isActive():
            timer.stop()
            self.window.panel.refresh()
        self.app.processEvents()

    def timed(self, step):
        start = time.perf_counter()
        try:
            step()
        except TooSlowError:
            return np.inf
        self.drawn()
        return time.perf_counter() - start

    def relax(self):
        """Relaxes, up to GIVE_UP.  Only here: Qt crashes if a drawing is interrupted."""
        signal.setitimer(signal.ITIMER_REAL, GIVE_UP)
        try:
            self.window.relax()
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)

    def measure(self, count):
        """Returns the seconds of each step with ``count`` unique atoms, up to the first
        that is over the limit, and the number of atoms."""
        from PySide6.QtCore import Qt

        from ocellus import drags
        from ocellus.elements import Atom
        canvas, molecule = self.window.canvas, self.window.molecule
        atoms = [Atom('CH'[k % 2], position=p)
                 for k, p in enumerate(self.sketch.positions(count))]
        molecule.set_atoms(atoms[:-1], locked_group=self.group)
        canvas.set_selection([])
        canvas.fit()
        self.drawn()

        def place():
            molecule.preview(atoms[-1].position)
            canvas.set_selection([molecule.add_atom(atoms[-1])])

        def move():
            (x, y), = canvas.project(molecule.atoms[-1].position)[0]
            molecule.push_undo()
            drag = drags.MoveAtoms(canvas, x, y, len(molecule.atoms) - 1)
            drag.move(x + 3, y + 2, Qt.NoModifier)
            canvas.update()
            self.app.processEvents()
            drag.release(x + 3, y + 2, True, Qt.NoModifier)

        seconds = {}
        for name, step in zip(STEPS, (place, move, self.relax)):
            if name not in self.steps:
                continue
            seconds[name] = self.timed(step)
            if seconds[name] > LIMIT:
                break
        size = count * len(self.sketch.operations)
        print(f'{self.group:4} {count:5} unique {size:6} atoms  '
              + '  '.join(f'{k} {v:6.2f}' for k, v in seconds.items()), flush=True)
        return seconds

    def limit(self):
        """Returns the largest count within the limit, and the step that breaks the next one."""
        good, bad, count = 0, None, 1
        while bad is None or bad - good > 1:
            seconds = self.measure(count)
            slow = [k for k, v in seconds.items() if v > LIMIT]
            if slow:
                bad, step = count, slow[0]
            else:
                good = count
            count = (good + bad) // 2 if bad else max(count + 1, int(1.6 * count))
        return good, step


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('groups', nargs='+')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--steps', default=','.join(STEPS))
    options = parser.parse_args()
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    os.environ['XDG_CONFIG_HOME'] = tempfile.mkdtemp()          # fresh settings
    from PySide6.QtWidgets import QApplication

    from ocellus.app import MainWindow
    signal.signal(signal.SIGALRM, stop)
    app = QApplication(sys.argv[:1])
    window = MainWindow()
    window.show()
    for group in options.groups:
        bench = Bench(app, window, group, options.steps.split(','), options.seed)
        good, step = bench.limit()
        order = len(bench.sketch.operations)
        print(f'RESULT {group} order {order}: {good} unique atoms ({good * order} atoms), '
              f'then {step}', flush=True)


if __name__ == '__main__':
    main()
