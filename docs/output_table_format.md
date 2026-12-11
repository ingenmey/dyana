# Dyana Output Tables

Tables are UTF-8 `.csv` files. They have one `# ` column header and no metadata
lines. Data rows start with one space. Fields are separated by a semicolon and
two spaces; readers use `;` as the delimiter and ignore the padding.

```text
# r/Angstrom;  g(r);  N(r)
 0.005000000000;  0.000000000;  0.000000000
```

Integers are unpadded; floats use ten significant digits, and missing numeric
results use `nan`. Text containing semicolons or quotes is CSV-quoted. For
numeric tables, use `numpy.loadtxt(path, delimiter=";")`. To read named columns,
remove the header's `# ` before parsing it and use a semicolon CSV reader with
`skipinitialspace=True`.

The writer streams rows. CUBE volumes and XYZ structures and trajectories keep
their existing formats. PCCF event lists and the beta transfer analyses use the
same CSV format; the latter take the path to the event list as input.

See the [filename inventory and rotation policy](output_migration_plan.md) for
the names of individual outputs.
