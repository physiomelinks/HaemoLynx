# Coding conventions in full

Agent reference, linked from `CLAUDE.md`. Read the section you need.

## Coding conventions

- **Library code** lives under `src/haemolynx/`. Keep `examples/` thin — orchestration, CLI, presets.
- **Minimal diffs** — match existing naming, types, and import style in the touched module.
- **Settings** — every setting is declared exactly once, in `pipeline/schema.py`, and the examples
  add their own on top of it (`examples/*_schema.py`). A new ilastik path or flag goes there, with
  its `requires`, so `pipeline/checks.py` can check it and the config file and the CLI both grow a
  line for free. A `requires` entry is `name` (a bool on), `!name` (off), `name=value` (a choice
  holding one value) or `name!=value` (holding any other); read them through
  `parsers.parse_prerequisite` rather than by hand. A pipeline setting also needs its hover
  text in `gui/setting_tooltips.py`: a sentence or two for a new user (at most 35 words, no
  setting names, code, datasets or history), which `tests/test_gui_tooltips.py` holds it to; its
  `help` may say everything. A choice value renamed, or a setting folded
  into another, keeps old configs and saved runs loading through the setting's `value_aliases` /
  `replaces` (read by `Schema.upgrade`) rather than breaking them. Mark a setting `advanced=True` unless most runs
  change it: the panel then shows it behind an Advanced button under the row it depends on (see
  `gui/layout.py`), and `tests/test_gui_layout.py` fails if it lands nowhere. A setting a stage
  reads must not require another stage's skip toggle (`do_skeletonize`, `do_graph_building`):
  with the skeleton or graph loaded, later stages still read it (the thick-vessel split, post
  processing's edited vessels), and the panel would hide it.
  `tests/test_pipeline_schema_api.py` reads every stage function's settings to check it.
- **Generated configs** — `examples/*_config.yaml` are written by `examples/regenerate_configs.py`
  from the schemas, never hand-edited: they carry each setting's help text, units and prerequisites
  as comments. Path values are serialised with `PurePath(...).as_posix()`, so regenerating on
  Windows reproduces the committed files byte for byte instead of rewriting every path with
  backslashes.
- **Input contract** — pipeline expects **binary vessel masks** at skeletonization time. Masks may come from pre-existing files or from **ilastik inference** in this repo; classifier training is always manual.
- **Axis order** — arrays are canonical `(z, y, x)`: axis 0 is the stack axis that overlays and
  projections look through. Loaders take `axis_order` (`"zyx"` default, any permutation of `xyz`)
  and transpose the input to canonical order, so **that setting is how a user picks which axis is z**
  (the `image_axis_order` setting). See `io/axis_order.py`. **`"auto"`** reads each file in the
  order its own labels give (`stated_axis_order`: OME/ImageJ TIFF metadata, an HDF5's `axistags`),
  and a file with none in the segmented image's order, else `zyx`. A run hands its loaders
  `io.axis_order_for_run(settings)` (`"auto"`, or `"auto:<order>"` carrying the image's order),
  never the raw setting, and each loader resolves it against its file (`axis_order_for_file`);
  anything that transposes without a file needs a permutation and refuses `"auto"`. A TIFF page
  is a Y×X plane, so a resliced stack labelled `ZYX` still needs its order chosen by hand.
- **Voxel sizes** — two orders, never mix them. Image metadata is physical **`(x, y, z)`**
  (`voxel_size_xyz`, `io.voxel_validation.resolve_voxel_size_xyz`); anything that scales array
  indices takes per-array-axis spacing in **`(z, y, x)`** (`voxel_size_zyx`). Convert once at the
  loader boundary with `io.voxel_size_zyx_from_xyz`. Passing `xyz` where `zyx` is expected silently
  swaps the z and x spacings — invisible for isotropic voxels, wrong for every real stack
  (see `tests/test_anisotropic_voxel_size.py`). A TIFF's size is read from its OME header's
  `PhysicalSizeX/Y/Z` first (units converted), then, axis by axis, from the resolution tags and
  ImageJ's `spacing`, in ImageJ's `unit` or a centimetre ResolutionUnit, inches read as microns
  (`io/load.py`'s `_voxel_size_xyz_from_tiff`): tifffile writes one pixel per
  unit into the tags of a file given no resolution, so an OME-TIFF's tags say 1 µm whatever its
  voxels are. Masks and main image must align in shape and
  physical voxel units. **Drawing a run has the same split the other way round:** node `pos` and
  edge `voxels` are physical microns already, so a layer built from the graph takes `scale=(1,1,1)`,
  while `image`, `skeleton` and the masks are voxel-indexed and take `scale=voxel_size_zyx`
  (see `gui/results.py` and its registration test).
- **Boundary coordinates** — every `*_node_coordinates` and `*_node_volumes` setting is physical
  `(z, y, x)` microns, the same units as node `pos`. The `coordinates` method snaps to the
  *nearest* terminal, so a point in voxel indices never fails, it just selects the wrong node;
  `graph.BoundaryCoordinateWarning` reports a snap that went too far and names the voxel-index
  reading when that is what it looks like (`graph/boundaries.py`). The `node_ids` method instead
  takes exactly the nodes in `*_node_ids` -- any node, junctions included, since an
  arteriole/venule boundary usually is one -- and an ID the graph lacks stops the run: IDs name
  nodes of one build of the graph, and rebuilding it renumbers them. The Boundaries tab fills
  these lists by clicking nodes (`gui/boundary_picking.py`'s `toggle_node_id`).
- **Graph** — `nx.MultiGraph` with `pos` on nodes and `voxels` on edges, both in physical
  `(z, y, x)` microns; haemodynamics uses `branch_order` on edges.
- **Edge attributes & units** — `length` (µm), `resistance` (Pa·s/m³), `conductance` (m³/(Pa·s)).
  `length` is measured from `voxels`, and **centreline smoothing rewrites both** (see
  `graph/smoothing.py`), so it is the smoothed curve the haemodynamics and the exports agree on.
  `resistance` and `conductance` are always written together via
  `haemodynamics.poiseuille.set_edge_resistance`. **There is no `weight` attribute** — it used to
  mean physical length at build time and conductance after haemodynamics ran, so statistics read
  conductances back as microns. `graph.assert_no_forbidden_edge_attributes(G)` raises if it
  reappears; NetworkX algorithms must be passed an explicit `weight="length"` / `weight="resistance"`
  rather than relying on their `"weight"` default.
- **Open ends** — a dead end that leaves the image is open in the tissue; `open_end_model`
  chooses its boundary condition: `estimated` (**default**; Fry et al. 2012: pressures that keep
  the network near a target pressure and wall shear stress, so an open end may feed the network
  as well as drain it), `closed`, `terminal_resistance` (drains to the outlet pressure through k
  times its own vessel's resistance) or `outlet`. Like the viscosity law it moves every flow, so
  **flows are not comparable across open-end models**; perturbations may not override it and solve
  with the baseline's conditions (`G.graph["open_end_conditions"]`). See `haemodynamics/open_ends.py`
  below; the Stack A comparison is in `docs/notes/diameters_and_haemodynamics.md`.
- **Viscosity model** — selectable, and the choice changes every resistance a run produces, so
  **resistances are not comparable across laws or across diameter bases**. The graph records both
  in `G.graph["viscosity_law"]` / `["diameter_basis"]`. All of it is in
  `haemodynamics/viscosity.py`, and every form is pinned to its published equations in
  `tests/test_viscosity_laws.py`.
  - What decides the answer is **which diameter was measured**: `plasma_column` (the channel the
    fluid occupies, what a plasma stain images) or `endothelial` (wall to wall; `anatomical` still
    loads, `normalise_diameter_basis`). The run's basis is **what the segmented vessels are**:
    `segmentation_source` on the Input tab, read everywhere through `viscosity.run_diameter_basis`.
    A diameter read from the raw image carries the basis of *that* measurement on its edge
    (`poiseuille.EDGE_DIAMETER_BASIS`, by `MEASUREMENT_DIAMETER_BASIS`: FWHM and the raw section
    `plasma_column`, the endothelial fit `endothelial`), and `edge_diameter_basis` is read wherever
    a vessel's viscosity is computed. A perturbation may override neither (`INCOMPARABLE_OVERRIDES`).
  - `viscosity_law="pries"` (**default**): the basis picks the form, `plasma_column` the *in vitro*
    law (Pries, Neuhaus & Gaehtgens 1992) and `endothelial` the 1994 *in vivo* law, whose
    `(D/(D−1.1))²` factors stand for the ~1.1 µm endothelial surface layer (applied to a
    plasma-column diameter it counts that layer twice). `pries_viscosity_form` (behind the Advanced
    button under the law) holds every vessel to one form (`in_vivo_1994`, `in_vitro_1992`,
    `in_vivo_2005`) or `auto`; it resolves through `viscosity.run_viscosity_law`, so the graph's
    `viscosity_law` names the form that ran. Plasma is 1.2 mPa·s, with no red-cell-size scaling
    (unlike Secomb's NetFlow). Under the 1994 form, singular at 1.1 µm, a vessel narrower than
    3.3 µm has its viscosity read at 3.3 µm, its own width still in the d⁴
    (`viscosity.reads_in_vivo_1994`, `PoiseuilleModel.calculate_viscosity`).
  - `viscosity_law="capillary_power_law"` is the earlier law, kept for comparison (raises
    `haemodynamics.PlaceholderViscosityWarning` between 7 and 100 µm); `"constant"` is plasma
    everywhere, for separating geometry from viscosity.
  - The in vitro form was wrong until 2026-10-13 (it used the in vivo `μ₀.₄₅`): plasma-column runs
    before then overstate capillary resistance, 3.4× at 5 µm. The ratios between the laws are in
    `docs/notes/diameters_and_haemodynamics.md`.
- **Skeletonization** — use `skimage.morphology.skeletonize(..., method="lee")` via
  `preprocessing.skeletonize_volume`, not deprecated `skeletonize_3d`. Both loaders skeletonize
  through the one `io.load._skeletonize_loaded_volume` helper, which binarizes, skeletonizes **and
  fills holes**: the TIFF and H5 paths had drifted apart on that last step, so one volume saved in
  two formats produced two different graphs. Anything that adds a third loader calls the same helper.
- **Output units** — a column CSV carries each column's unit in its name (`_um`, `_pa`, `_m3_s`,
  `_pa_s_per_m3`: `pipeline/export_dictionary.UNIT_SUFFIXES`); a VTK array keeps its name and gets
  its unit in `visualization/vtk_io.ARRAY_UNITS`, written to the file's field data. A new output
  file, column or array needs its entry in `pipeline/export_dictionary.py`, and the page written
  again (`python -m haemolynx.pipeline.export_dictionary`).
- **Comments** — only for non-obvious domain logic; prefer self-explanatory code.
