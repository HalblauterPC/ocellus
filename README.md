# Ocellus: a symmetry-adapted molecule viewer

<img src="ocellus/icon.png" alt="Ocellus icon: a ray with a molecule on its back" width="160">

Ocellus (Latin "little eye"; also the eye-like spots on a ray's wings) is a
symmetry-adapted molecule viewer and builder for **Qray** (the driver of the Qray projects, `../Qray`).
Qray stores a geometry as its point group plus the symmetry-unique atoms, and its input takes the same form.
Ocellus makes that block: you draw or open a molecule, it finds the groups, and you copy the
result into a Qray input.

```
geometry {
  group C3v
  C           0  0        0
  H(2)        0  0     1.09
  H      1.0277  0  -0.3633
}
```

It follows Qray's decided conventions (`../Qray/Claude/plan.md`, questions 8–19) and origami's
standard orientation (D66). `Claude/qray-conventions.md` lists them with their tests.

- **Description group** (Qray's `group`): tells isotopes and ghost atoms apart.
  **Electronic group**: sees only positions and ghosts. CH₃D: C3v and Td.
- Atom labels `C`, `H(2)` (or `D`), ghost `H*`; xyz files carry them in the element column.
- Per atom: its site group and the irreps its orbit spans. A collapsible character table
  shows the description group's classes, characters and functions.

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[test]'
.venv/bin/ocellus [file.xyz | input.inp]
```

## Usage

**A symmetric molecule in a few clicks.** Force the empty molecule into D5d, then place
Fe, one C and one H with Ctrl-clicks onto the centre and a mirror plane; the images follow
(21 atoms from 3). Relax sets bond lengths and angles, keeping D5d.

![Ferrocene in a few clicks](docs/ferrocene.gif)

**A displacement in one irrep.** In Displace mode with the lock on, choose B2 for the
hydrogens and drag one: the other moves opposite, the asymmetric stretch (C2v → Cs). Export ▾
writes it as a Qray scan.

![The asymmetric stretch of water](docs/stretch.gif)

The clips are made by driving the real window: `.venv/bin/python docs/clips.py`.

### Tools and modes

Tools: **View** (R), **Move** (M), **Draw** (B; the atom in the box), **Erase** (E). Del deletes
the atom under the cursor, else the selection; Ctrl+A selects all. In View, drag rotates,
Ctrl-drag turns in the screen plane, Shift- or middle-drag pans, the wheel zooms. Hints in the
corner list the mouse commands of the current tool (View ▾, ?).

- **Build.** The group menu ("describe in") offers the subgroups that fit and, by family,
  every other group: choosing one forces the atoms into it and locks (an empty molecule just
  locks, ready for atoms). **Lock** (L): edit the unique atoms, the images follow, and an atom
  leaving its plane or axis gets more images; atoms closer than 0.5 Å merge. Drawing shows
  where the images will go; Ctrl snaps onto a plane, axis or the centre (Draw) or keeps an atom
  on its own element (Move). The **Site** drop-down moves an orbit onto another kind of site
  (axis, plane, general position). **⟳ frame** (5) picks an equivalent standard frame; the
  tolerance box (Enter) sets how far detection reaches.
- **Measure and constrain.** Select 2, 3 or 4 atoms: distance, angle or dihedral, in the panel
  and in the view. Typing a value moves the last-selected atom (with its orbit) there, keeping
  the symmetry; **+ Constraint** keeps it for later edits and Relax.
- **Relax** (X): a pseudo-optimisation by rules of thumb under the current symmetry: bonds by
  valence, bond orders (Pauling), ideal angles from the steric number, flat double bonds, a push
  between atoms far apart. Constraints, groups and fixed atoms are kept exactly; a second
  Relax moves nothing. A sketch tool, not a force field.
- **Right click on an atom**: x, y, z arrows to drag the selection along one axis; group the
  selection (it then moves as one); fix atoms for good (heavy rim).
- **Displace** (D). The geometry becomes the fixed reference (shadows, red arrows). Lock on
  (or Alt while dragging): an atom moves with its orbit, inside the irrep chosen in its Γ
  drop-down; the default, the totally symmetric one, keeps the group. Lock off: atoms move
  freely and the group drops. Leaving restores the reference.
- **Qray input**: the block in the panel is editable; Enter reads it back (Shift+Enter: new
  line).
- **Export ▾**: Export… (Ctrl+E; the file type picks the Qray geometry block or xyz), or a
  Qray scan (`at` + `along` or `towards` files, in the highest group the reference and the
  displaced geometry share), or a **Figure…** (Ctrl+Shift+E): the view as SVG or PDF (vector
  only) or PNG/JPG (3×, 288 dpi; PNG transparent), cropped to the drawing, without selection, hints or cube; what is shown (images,
  planes, axes, numbers) is what you get.
- **View ▾**: images faded (1), translucent (2), in full colour for figures (3) or hidden, the
  asymmetric unit only (4, again: back); planes (P), axes (A), inversion centre (I), atom
  numbers (N); Fit (F); dark mode (Ctrl+D); text size (Ctrl +, −, 0). The cube in the corner
  turns the view: click a face, an edge or a corner to look along it.
- The atom list shows one row per orbit (×n); expand it for the images. Selecting an atom rings
  its images in the view. Locked, with **free parameters** on, an orbit shows only the
  coordinates it can change without leaving its site (axis: z; σv(xz): x and z; a tilted plane:
  r, the distance from the axis, and z; at the centre: none); editing one moves the orbit.
  Together they are the totally symmetric coordinates (ferrocene: 4, its 4 A1g modes).

## Code

No Qt below the GUI: `elements` (atoms, labels, colours, radii up to Cm), `pointgroups`
(operations, standard frames, character tables), `symmetry` (detection, orbits, sites),
`displacement` (irrep bases), `analysis`, `internals` (distances, angles, dihedrals and the
constrained solver), `chemistry` (Relax's rules of thumb), `molecule` (undo, locked editing,
constraints), `io` (xyz, Qray); the GUI: `theme`, `canvas`, `panel`, `app`.

Tests: `pytest`. They check against PySCF's symmetry detection, origami's generators,
textbook character tables, finite differences and values derived by hand. Lint: `ruff check`.
Screenshots without a display: `QT_QPA_PLATFORM=offscreen python shot.py [file] [prefix]`.
