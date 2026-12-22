# Changelog

## 0.1.0 (not yet released)

First public version.

- **Symmetry**: finds the point group of a molecule, with and without isotopes; character tables,
  site groups and the irreps of each set of equivalent atoms; mirror planes, axes and inversion
  centre in the view.
- **Building**: draw atoms and edit only the symmetry-unique ones, the images follow; describe a
  molecule in a subgroup or force it into any group.
- **Displacements** along a chosen irrep, starting from a fixed reference.
- **Measuring**: distances, angles and dihedrals can be read, set and kept as constraints; atoms
  can be grouped or fixed.
- **Relax**: tidies up bond lengths, angles and hydrogen bonds by rules of thumb and keeps the
  symmetry.
- **Files**: reads xyz files and Qray inputs; writes both, Z-matrices for Gaussian and ORCA, and
  Qray scans.
- **Figures** as SVG, PDF, PNG or JPG.

Known limits: tested by hand only on Linux. Relax is a sketching aid, not a force field, and
rearranges large disordered clusters strongly.
