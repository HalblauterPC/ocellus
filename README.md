# Ocellus

Ocellus (Latin "little eye"; also the eyespots on a ray's wings) is a small
molecule builder for **Qray** (the driver of the Qray projects, `../Qray`). Qray stores a
geometry as its point group plus the symmetry-unique atoms, and its input takes the same form.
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

Tools: **View** (R), **Move** (M), **Draw** (B; the atom in the box), **Erase** (E). Del deletes
the atom under the cursor, else the selection; Ctrl+A selects all.

- **Build.** The group menu offers the subgroups that fit ("describe in") and, by family,
  every other group: choosing one forces the atoms into it and locks (an empty molecule just
  locks, ready for atoms). **Lock** (L): edit the unique atoms, the images follow, and an atom
  leaving its plane or axis gets more images. Drawing shows where the images will go; Ctrl
  snaps onto a plane or axis (Draw) or keeps an atom on its own (Move). **⟳ frame** picks
  an equivalent standard frame.
- **Displace** (D). The geometry becomes the fixed reference (shadows, red arrows). Lock on
  (or Alt while dragging): an atom moves with its orbit, inside the irrep chosen in its Γ
  drop-down; the default, the totally symmetric one, keeps the group. Lock off: atoms move
  freely and the group drops. Leaving restores the reference.
- **Export ▾**: Export… (Ctrl+E; the file type picks the Qray geometry block or xyz), or a
  Qray scan (`at` + `along` or `towards` files, in the highest group the reference and the
  displaced geometry share).
- **View ▾**: images faded, translucent or in full colour (for figures); planes (P), axes (A),
  inversion centre (I), atom numbers (N); Fit (F); dark mode (Ctrl+D); text size (Ctrl +, −, 0).
  The cube in the corner turns the view: click a face, an edge or a corner to look along it.
- The atom list shows one row per orbit (×n); expand it for the images. Selecting an atom rings
  its images in the view.

## Code

`elements` (atoms, labels, colours), `pointgroups` (operations, standard frames, character
tables), `symmetry` (detection, orbits), `analysis`, `molecule` (undo, locked editing; no Qt),
`io` (xyz, Qray), and the GUI: `theme`, `canvas`, `panel`, `app`.

Tests: `pytest`. They check against PySCF's symmetry detection, origami's generators and
textbook character tables. Lint: `ruff check`. Screenshots without a display:
`QT_QPA_PLATFORM=offscreen python shot.py [file] [prefix]`.
