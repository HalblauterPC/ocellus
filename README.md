# Ocellus: a symmetry-adapted molecule viewer

<img src="ocellus/icon.png" alt="Ocellus icon: a ray with a molecule on its back" width="160">

Ocellus (Latin "little eye", and the eye-like spots on a ray's wings) builds and displays molecules through their symmetry.
Draw a molecule and find its point group, or choose the group first and place only the symmetry-unique atoms.
The result is an xyz file, a figure, or an asymmetric geometry block for the quantum chemistry program **Qray** (coming soon), here e.g. CH₃D:

```
geometry {
  group C3v
  C           0  0        0
  H(2)        0  0     1.09
  H      1.0277  0  -0.3633
}
```

- Atoms are labelled `C`, isotopes `H(2)` or `D`, ghost atoms (basis functions only) `H*`.
- Ocellus also shows each atom's site group, the irreps its orbit spans, and the point group's character table.

## Usage

**A symmetric molecule in a few clicks.** Set the empty molecule into D5d, then place Fe, one C and one H with Ctrl-clicks onto the centre and a mirror plane; the images follow (21 atoms from 3).
Relax sets bond lengths and angles, keeping D5d.

![Ferrocene in a few clicks](docs/ferrocene.gif)

**A displacement in one irrep.** 
In Displace mode with the lock on, choose A2u for the hydrogens of ferrocene and drag one outwards: its ring follows and the hydrogens of the other ring move in, the asymmetric C–H stretch (D5d → C5v). 
Export ▾ writes it as a Qray scan/ displacement files.

![The asymmetric C–H stretch of ferrocene](docs/stretch.gif)

### Tools and modes

Tools: **View** (R), **Move** (M), **Draw** (B), **Erase** (E). The mouse commands of the current
tool are listed in the corner of the view.

- **Choose a group.** "describe in" lists the subgroups that fit; 
All other groups are listed by family; choosing one of those moves the atoms into it. 
**⟳ unit** (5) shows the next asymmetric unit (other images of the unique atoms); View ▾ → *Next orientation of the axes* switches between equivalent orientations; "tol" is the tolerance of the detection.
- **Draw on an atom**: the cursor's place on the ball picks the direction of the new bond. It snaps to symmetry axes, ideal bond angles (tetrahedral, trigonal, staggered, eclipsed) and whole fractions of a turn, with points in between where these are few; in the middle of the ball, Ocellus chooses.
Ctrl puts the new atom on the same kind of site, further out, so its orbit spans the same irreps; Alt puts it where the irreps differ. Dragging from the atom aims freely.
- **Lock** (L): edit one atom and its images follow. An atom that leaves its plane or axis gets more images; 
atoms closer than 0.5 Å merge. Ctrl snaps onto a symmetry element (Draw on empty space) or stays on it (Move). 
**Site** moves an atom to another kind of position.
- **Atom list**: one row per set of equivalent atoms (×n). 
With the symmetry lock and **free parameters** switched on, it shows only the coordinates that are free by symmetry.
- **Measure**: select 2, 3 or 4 atoms for a distance, angle or dihedral. Type a value to set it; Adding a **+ Constraint** keeps it, or lets you enforce a geometry change.
- **Relax** (X) tidies up bond lengths and angles by rules of thumb and keeps the symmetry and the constraints. 
*It is an empirical sketching aid, not a force field or quantum chemical calculation!*
- **Displace** (D) moves atoms away from a fixed reference: with the lock on, within the irrep chosen in the Γ column; with the lock off, freely. Leaving the mode restores the reference.
- **Replace atoms**: select them with Move and choose another element in the toolbar, or type it and press Enter. With the lock on, their images change too.
- **Right click on an atom**: move along x, y or z, group atoms, or fix them.
- **Qray input**: edit the block in the panel and press Enter to apply it.
- **Export ▾**: Qray geometry or xyz (Ctrl+E), a Qray scan along a displacement, or a figure (Ctrl+Shift+E) as SVG, PDF, PNG or JPG.
- **View ▾**: how images are drawn (1–4), mirror planes (P), axes (A), inversion centre (I), atom numbers (N), dark mode (Ctrl+D). Click the cube to look along a direction.

## Install and run

No programming needed: install Python, download Ocellus and copy three commands. It takes about 350 MB of disk space.

### 1. Install Python (3.10 or newer)

- **Windows, macOS**: run the installer from
  [python.org/downloads](https://www.python.org/downloads/) with its default settings.
- **Linux**: usually already there. On Debian and Ubuntu, also run `sudo apt install python3-venv`.

### 2. Download Ocellus

On this project's GitHub page, click the green **Code** button, then **Download ZIP**.
Unpack it (Windows: right click → *Extract All…*) and put the folder `ocellus-main` where you want to keep it. If you move it later, repeat step 4.

### 3. Open a terminal in that folder

Open the folder that contains the file `README.md`, then:

- **Windows**: click into the address bar, type `powershell` and press Enter.
- **macOS**: open the app *Terminal*, type `cd` and a space, drag the folder into the window and press Enter.
- **Linux**: right click into the folder → *Open Terminal Here* (the name varies).

### 4. Install and start

Copy the lines one at a time, pressing Enter after each. The second one downloads a few hundred MB; wait until you can type again.

Windows:

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install .
.venv\Scripts\ocellus
```

macOS and Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/ocellus
```

The last line opens Ocellus. Start with a molecule from **Examples ▾**, or **Open** your own `.xyz` file.

### Next time

Open a terminal in the folder (step 3) and type only the last line. On Windows you can also make a desktop shortcut to `ocellus.exe` in `.venv\Scripts`.

**Linux: add Ocellus to the applications menu.** Open a terminal in the folder (step 3) and paste this block once:

```bash
mkdir -p ~/.local/share/applications
cat > ~/.local/share/applications/ocellus.desktop <<EOF
[Desktop Entry]
Type=Application
Name=Ocellus
Comment=Symmetry-adapted molecule viewer
Exec="$PWD/.venv/bin/ocellus" %f
Icon=$PWD/ocellus/icon.png
Terminal=false
Categories=Education;Chemistry;
StartupWMClass=ocellus
EOF
```

Ocellus then appears when you search your applications, and can be pinned like any other. If you move the folder, paste the block again.

**macOS and Linux: start Ocellus from any terminal.** In the folder (step 3), type once:

```bash
mkdir -p ~/.local/bin
ln -sf "$PWD/.venv/bin/ocellus" ~/.local/bin/ocellus
```

Then `ocellus` or `ocellus file.xyz` works in every folder. If the command is not found, `~/.local/bin` is not in your `PATH`: add the line `export PATH="$HOME/.local/bin:$PATH"` to `~/.bashrc` (Linux) or `~/.zshrc` (macOS) and open a new terminal. If you move the folder, repeat the two lines.

**Update**: repeat steps 2 to 4. What is new is in the [changelog](CHANGELOG.md).

**Uninstall**: Simply delete the folder. If you added them, also delete the menu entry `~/.local/share/applications/ocellus.desktop` and the shortcut `~/.local/bin/ocellus`.

### If something goes wrong

| Message | What to do |
|---|---|
| `py` or `python3` is not found | Install Python (step 1), then open a new terminal. |
| `Directory '.' is not installable` | The terminal is in the wrong folder (step 3). |
| `ensurepip is not available` (Linux) | `sudo apt install python3-venv`, then start step 4 again. |
| `Could not load the Qt platform plugin "xcb"` (Linux) | `sudo apt install libxcb-cursor0` |

Ocellus is tested on Linux; Windows and macOS should work, but are not tested regularly.

### For developers

Editable, with the test tools (without PySCF on Macs with Apple chips, where it would have to be compiled; its tests are skipped there):

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[test]' ruff
.venv/bin/ocellus [file.xyz | input.inp]
```

`docs/clips.py` remakes the clips above.

## How it works

**A molecule** is a list of atoms, each with an element, an optional isotope, a position in Å and a ghost flag. Which data are primary depends on the mode:

- **Free**: all atoms are stored, and the symmetry is detected from them.
- **Locked**: only the point group and the unique atoms are stored, in the group's standard orientation. 
All other atoms are generated by applying the group's operations (3×3 matrices), so the symmetry is exact.
- **Displace**: a fixed reference geometry plus one displacement vector per atom, projected onto the chosen irrep when the lock is on.

Bonds are not stored; they follow from the distances, covalent radii and valences. Hydrogen bonds and
contacts of metal ions are drawn as dotted lines.

**The program** has three layers:

1. **Symmetry**: point groups and character tables (`pointgroups`), detection and equivalent atoms (`symmetry`, `analysis`), displacements by irrep (`displacement`).
2. **Molecule**: `molecule` holds the state described above, and every edit and undo goes through it. 
It uses `internals` for measurements and constraints `chemistry` for bonds and Relax, and `placement` for where a drawn atom goes; `io` reads and writes files.
3. **Window**: the 3D view (`canvas`) and the side panel (`panel`), put together in `app`.
They redraw whenever the molecule changes.

The first two layers also work without the window, from a Python script.

**Tests** (`.venv/bin/python -m pytest`) compare with independent references: PySCF, published character tables and hand calculations.

## Acknowledgement

This program was developed using Claude Code with Opus 5.5 and 5.6. The development process involved human code review and checks.
Original graphical design and all art work was done by me.

## Licence

[Apache 2.0](LICENSE): use, change and share Ocellus freely, and pass on the credit in [NOTICE](NOTICE).
If it helps your research, please cite it ([CITATION.cff](CITATION.cff)).
