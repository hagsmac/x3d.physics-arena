# Structures: X3D masterclasses as finite-element models

The pipeline behind the x3d.demo Structures Observatory (`docs/demos/structures/`): four X3D 4.0 engineering
masterclasses (Eiffel Tower, cable-stayed viaduct, observation wheel, tensegrity campus) turned into structural
models aligned with their scenes, solved by a small JavaScript kernel.

```
python3 -I extract.py <masterclass>/generate_eiffel_x3d.py models/eiffel.raw.json   # needs defusedxml
python3 build_models.py                      # models/<name>.json: load paths, sections, supports, connectors
node lib/test.mjs                            # the kernel against closed-form answers
node analyze.mjs [eiffel bridge ferris tensegrity]   # results/<name>.json: the receipts the pages start from
```

- `extract.py` imports a generator (its `__main__` never runs), records every `MeshBucket.add_beam` /
  `add_tapered_strut` call, lets it build its X3D, and walks that X3D (Transform, Group, Switch `whichChoice`,
  DEF/USE) to place each member in world coordinates. Generator output is parsed with defusedxml.
- `build_models.py` decides what carries load and what is only mass, assigns materials and sections (calibrated
  where the masterclass states a mass), supports, and stiff connectors where drawn members nearly meet; merges
  points closer than 1 mm with a neighbour-aware grid (plain rounding split the Ferris rim). Every assumption is
  written into the model and shown on the page.
- `lib/x3d-struct.mjs` frames, trusses and prestressed tension-only cables; skyline LDL^T on an RCM order; subspace
  iteration; Sturm-count bisection for buckling; Jacobi SVD for self-stress. `lib/analyses.mjs` holds the four
  structure-specific studies, shared with the browser worker.

The masterclass sources (four zips) are not part of this repository. Models and results here are the outputs of
2026-12-13; the pages re-solve live. Educational reconstructions, not for construction.
