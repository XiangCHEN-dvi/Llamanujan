# Llamanujan formal environment

This Lake project pins the Lean toolchain and mathlib dependency used by the
Python formal-verification boundary.

`LlamanujanFormal.Core` defines domain-independent formulas and typed equations.
`LlamanujanFormal.Transformations` contains theorems establishing the soundness of
formal search operations. New operations belong in this Lean layer before they are
exposed as formal transformations to the Python search engine.

Initialize the dependency and download its compiled cache:

```bash
cd formal
lake update
lake exe cache get
```

Build the trusted project root:

```bash
lake build
```

Commit `lake-manifest.json` after `lake update`; it records the exact mathlib
revision used by the project.
