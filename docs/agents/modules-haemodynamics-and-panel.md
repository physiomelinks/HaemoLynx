# Key modules: pipeline, haemodynamics, statistics, panel and batch runs

Agent reference, linked from `CLAUDE.md`. Read the section you need.

## Key modules (quick reference)

Each entry says what a module is for and the rules a change to it must keep. Why a rule or
default is what it is (grids, benchmarks, dataset numbers)
is in [`docs/notes/`](docs/notes/README.md), one file per area, named in each heading below.
**Keep entries here short:** a new measurement history goes in `docs/notes/` or the matching
`PLAN_*.md`, not in this file.


### Pipeline (`docs/notes/pipeline_and_post_processing.md`)

- **`pipeline/stages.py`** — one function per stage, each taking settings plus the previous
  stage's dataclass, so a caller can run them one at a time and intervene. `run_pipeline_stages`
  runs all ten and returns the graph; `start_from` / `resume` re-run from a stage on a saved run's
  state (`PipelineResume` carries every boundary list and the thick region), `stop_after` ends after
  a named stage. A resume handed no volume (a run loaded from a file) whose stages read no segmented
  image (`resumed_image_readers`; a new stage reading it must be named there) loads neither it nor
  the skeleton: `ImageNotRead` stands in, and `preflight(resume=)` asks for no `input_path` file.
  `post_process` measures only the vessels an edit marked
  (`assign_edge_diameters(edges=...)`), bridges them (`insert_thick_vessel_junction_nodes(edges=...)`),
  re-judges boundary nodes and dead ends at the touched nodes, assigns branch orders over the whole
  network, then `solve_post_processed`. `apply_network_handling(settings, model, boundaries, network)`
  is the Haemodynamics tab's "Network handling": `boundary_handling` acts on every vessel no
  inlet-to-outlet path runs along (`graph.inlet_to_outlet_vessels`; an open end `open_end_model`
  may open counts as both, `open_ends.open_ends_in_effect`) — `leave_unsolved` (default)
  marks them `FLOW_SOLVED=False`, `remove_disconnected` deletes them and joins the two vessels left
  where a branch hung (`graph.merge_pass_through`; not at boundary nodes, a bridge, or vessels whose
  mask tags differ), assigning branch orders again and measuring the joined vessels as post
  processing does an edit (`_orders_and_diameters_after_edit`; pass `schema=`) — and
  `haematocrit_junction_rule="split_junctions"` splits 4+ junctions on a copy. It runs at the start
  of the haemodynamics stage; a caller running stages by hand calls it between `assign_diameters`
  and `build_haemodynamic_model`. The diameter calibrations sample only the vessels it will keep
  (`edges_network_handling_keeps`).
- **`pipeline/progress.py`** — `STAGES`, the run's stages in order (one tab each, one progress bar
  over them): eleven entries for ten stage functions (`solve` shares **6. Haemodynamics**;
  **9. Additional measurements** has no function). `run_pipeline_stages(settings, schema, progress=callback)`
  hands the callback a `ProgressEvent` as each stage starts, finishes (with `seconds`) or fails, and
  one per topology step; `log_progress` is the console consumer. Nothing here imports a GUI.
  **7. Post processing** has no settings: its Review lists (`gui/post_processing.REVIEW_LISTS`) are
  `graph/network_review.py`'s read-only finders, one list per scan. Each decision is a
  `ReviewDecision` or `LoopReview`, matched by position rather than node ids, kept in the
  `.haemorun` and appended to `{stem}_{kind}_review.csv` with its measures, so a rule can be fitted
  to the marks later. Edits go through `graph/post_processing.py` and `graph/edit.py`; a `.haemorun`
  in the old stage order is reordered on load (`with_post_process_checkpoint`). "Show the raw image
  at the chosen item" (off until ticked) draws the chosen loop or item as the marked grids do: its
  own plane and the one across it, segmentation beside the run's raw image (`gui/raw_panel.py`,
  windows only).
- **`pipeline/provenance.py`** — every run writes `{stem}_run_manifest.json` and
  `{stem}_run_settings.yaml` (a config `--config` loads) into its output folder: the settings after
  `Schema.upgrade` as the run started, version, git commit and dirty paths, environment, each input
  file's size, mtime and sha256, each stage's times and peak RSS, and `checks`: what the run's
  read-only checks found (`RunProgress.checks`; `lumen_artefacts`, the counts graph building kept on
  the graph, null under the low-RAM option, which skips the report). A failed run writes one too
  (`status: "failed"`). Writing it never fails a run.
- **`pipeline/checks.py`** — `preflight(settings, schema)`, the pre-run checklist: the schema's own
  checks (`parsers/checks.py`) plus what only this pipeline knows — the artefact a skipped stage
  must have left behind, whether the ilastik executable can be found, and whether every output
  path fits Windows' limit while long paths are off (`batch.check_output_path_lengths`, for any
  run). The examples call it before doing any work and exit if it fails.

### Diameters and haemodynamics (`docs/notes/diameters_and_haemodynamics.md`)

- **`haemodynamics/fwhm_diameter.py`** — FWHM vessel-**diameter** measurement from the raw image
  (`measure_edge_diameters_fwhm_from_raw_tiff`, `build_graph_branch_label_volume`; neither is
  re-exported, so import them from the module). The diameter chain is
  FWHM → raw section (`raw_section.py`, `use_raw_section_fallback`, off) → mask (`edt_diameter.py`,
  reading the run's segmented input) → class median (`diameter_class_median_min_edges`) → table
  (`stamp_edge_diameters`). For an endothelial stain `endothelial.py` takes FWHM's place
  (endothelium → mask → class median → table), and its edges carry `diameter_basis="endothelial"`.
  FWHM's guards: `fwhm_min_accepted_samples`, the decoy check (`fwhm_decoys.py`,
  `fwhm_decoy_check`), demotion of flagged widths (`fwhm_demote_flagged_edges`), blur held at the
  image PSF (`fwhm_fix_blur_to_image_psf`); `fwhm_planted.py` scores accuracy for the FWHM
  optimiser. `sections.py`'s `run_edge_tasks` spreads per-edge work over workers reading one
  memory-mapped volume.
- **`haemodynamics/constriction.py`** — the constriction model: diameter profile around a site,
  the resistance integral, and `apply_constriction_sites`, the only place a constricted edge's
  resistance is computed. A strategy supplies *where* the sites are (`ConstrictionSites`);
  `pericyte_mask.py` takes them from a segmented mask, `probability.py` places them periodically
  and activates each with a probability. Its viscosity is the configured law from
  `viscosity.py`, and its resistances are in Pa·s/m³, so a constricted edge is directly
  comparable with `poiseuille.py`'s uniform one — an edge with no sites on it is *exactly*
  `PoiseuilleModel.resistance_of_uniform_segment`, which `tests/test_constriction.py` pins as an
  equality.
- **`haemodynamics/constriction_strategy.py`** — `set_resistances_for_constriction_strategy`, the
  single place the settings pick a strategy, and `constriction_strategy_kwargs`, the single place
  its arguments are read from settings. Used by `apply.py`, `pericyte_comparison.py`, both
  pericyte perturbation branches in `pipeline/stages.py`, `pericyte_sweep.py` and
  `pericyte_geometry_sweep.py` — build the arguments with the helper rather than by hand, or the
  callers drift apart (they did: the mask assignment limits were silently dropped in two of them).
- **`haemodynamics/apply.py`** — high-level Poiseuille application used by examples and tutorial.
  Every resistance computation ends with `apply_final_resistance_overrides`: `custom_edges` at
  their fixed diameter, then negligible resistance on thick-vessel bridges (`IS_ZERO_RESISTANCE`
  edges from `graph/thick_vessel_junctions.py`). **Anything that recomputes resistances must end
  the same way** (perturbations and sweeps call it through `pericyte_sweep.apply_baseline_overrides`),
  or those edges revert to full vessels and the change is reported as the perturbation's effect.
- **`haemodynamics/viscosity.py`** / **`haematocrit_distribution.py`** — the viscosity laws (see
  *Viscosity model* above) and, with `haematocrit_model="distributed_iterative"`, a per-edge
  discharge haematocrit from Pries & Secomb's phase-separation law, iterated with the flow solve
  and under-relaxed each pass. `haematocrit_junction_rule` decides every junction that is not one
  vessel dividing in two: `no_separation` (default), `sequential_bifurcations` or
  `split_junctions`. The default `"fixed"` uses one `haematocrit` everywhere. The solve stage records
  which ran in `G.graph["haematocrit_model"]`, and the VTK writes it to its field data
  (`vtk_io.RUN_FIELD_DATA`). The loop ends with one
  more solve (`final_solve=True`), so a vessel's flow is its drop over its reported resistance; a
  caller that re-solves itself passes `final_solve=False`.
- **`haemodynamics/resistance.py`** — the flow solve and the two-point resistance.
  `haemodynamics_solver` (`sparse` default, or `dense`) is how *every* flow solve holds the network
  (`build_conductance_matrix_from_graph(solver=)`); `equivalent_resistance_solver`
  (`sparse` default, `inf` between unconnected nodes, or `eigendecomposition`). A dense solver is
  warned about when its estimate passes half the free memory (`warn_about_dense_solver_memory`,
  from `build_network` and `solve`), and a synthetic network's or surround's by preflight before
  it is drawn, on the nodes it is planned with (`generate.BedPlan.nodes`,
  `dense_solver_memory_warnings(planned=True)`, the solvers from `stages.solvers_run`). The per-N²
  memory figures are pinned in `tests/test_flow_solvers.py`, so a solve that gains an N × N copy
  fails there.
  `Solution.network_resistance` is the drop over total inflow; perturbation summaries'
  `equivalent_resistance` is that, not the two-point one.
- **`haemodynamics/perturbations.py`** — a perturbation is a named, typed settings override
  (`PerturbationSpec`) that `run_perturbations` re-solves a copy of the solved network for, written
  into `{name}_{type}` under `perturbation_output_dir`. `PERTURBATION_TYPES` lists them;
  `SETTINGS_FOR_TYPE` says which settings each reads (an override outside it is reported unused and
  not applied); `INCOMPARABLE_OVERRIDES` (viscosity law, raw stain, haematocrit, haematocrit model)
  are refused. The capillary blocks (`CAPILLARY_BLOCK_TYPES`, `is_capillary_block`; including
  `capillary_block_mask`, `haemodynamics/capillary_block_mask.py`) zero the stopped vessels' flows
  after every re-solve (`capillary_block.zero_stopped_vessel_flows`). A sweep writes its grid CSV
  and curves and keeps per-point flows (`sweep_flows.py`) instead of N graph copies. A perturbation
  reading a mask of objects (a pericyte type with `use_pericyte_mask_constriction`, or
  `capillary_block_mask`) also writes `{name}_mask_distribution.csv`,
  `{name}_mask_density_by_branch_order.csv` and `{name}_mask_objects.csv` (each object with its
  vessel's length, width and branch angle; `haemodynamics/mask_distribution.py`), counting each
  object where the perturbation placed it (`pericyte_mask.place_pericytes`, `MaskBlock.main_branch_id`).
  The angle is the branch statistics' emergence angle, one per vessel
  (`statistics.bifurcation.emergence_angle_by_edge`).
- **`haemodynamics/red_cells.py`** — tube haematocrit, red-cell velocity, flux and spacing on each
  vessel carrying flow, *predicted* from the flow and the discharge haematocrit by the Fahraeus
  relation (Pries et al. 1990) and red-cell conservation, with `red_cell_volume_fl` the mean cell
  volume. Predictions, never measurements: they carry every error of the flow.
- **`haemodynamics/pericyte_measurements.py`** — `measure_pericytes` (Additional measurements'
  Pericyte measurements box, off): each pericyte placed as `place_pericytes` places it (nearest
  capillary, assignment distance, size), then its vessel's diameter every
  `pericyte_profile_step_um` each way to `pericyte_profile_reach_um` or the vessel's end (the
  mask-diameter reader, `edt_diameter.mask_diameters_at_points`; or with `pericyte_profile_reading:
  raw_image_fwhm` the raw image's FWHM there, the run's own fit through
  `apply.measure_fwhm_diameters(at_positions=)`), its distance to the vessel's
  nearer end that is a junction (3+ vessels, or a bridge into a thick vessel), and each branch's
  resistance uniform and narrowed as measured: the run's diameter times reading over the
  branch's whole-length median width, by `constriction.profile_resistance`. Writes
  `{stem}_pericytes.csv`, `{stem}_pericyte_branches.csv` and one profile CSV per pericyte. The
  `pericyte_measured_constriction` perturbation scales each such branch's baseline resistance by
  that ratio and re-solves. Its pericyte mask row and the box's fill each other in the panel
  (`gui/pericyte_mask_search.py`); a batch's pericyte folder fills both. Not checked on a marked grid.

### Statistics (`docs/notes/statistics.md`)

- **Network analyses** (`statistics/inlet_outlet_routes.py`, `transit_time.py`,
  `flux_heterogeneity.py`, `territories.py`, `capillary_bed_joins.py`, `capillary_paths.py`, `current_flow.py`,
  `occlusion.py`, `loops.py`, `strahler.py`, `spectral.py`) — each a `statistics_*` toggle in the
  schema's *Connectivity/Network Analysis* section, run inside
  `compute_comprehensive_vessel_statistics`. They add rows to the statistics CSV, and per-vessel
  edge attributes offered as colour options must be declared in `gui/results.py`'s
  `OPTIONAL_EDGE_COLUMNS`. An analysis that cannot run writes nothing. `statistics_route_weighting`
  picks the conductance model the Laplacian-based ones share through `_flow_system.py`.
  "Carrying flow" is one definition: `vessel_classes.carries_flow` above `CARRYING_FLOOR_FRACTION`
  of the largest flow.
- **Exact betweenness** (`statistics/exact_betweenness.py`) — every exact
  `betweenness_centrality` goes through `exact_betweenness_centrality`, which spreads the
  per-source searches over workers from `PARALLEL_BETWEENNESS_MIN_NODES` nodes and gives
  networkx's floats bit for bit. The unweighted, undirected pass without endpoints (the one the
  statistics make) is a batched numpy search over many sources at once (`_BATCHED_PASS`), every
  addition in networkx's order, so each source's increments are networkx's bits; weighted,
  endpoint and directed passes keep networkx's loop. Never sampling (`k`) or another library.
- **Vascular communities** (`graph/communities.py`) — the `compute_vascular_communities` toggle,
  independent of Statistics; when Statistics also runs, the two share one partition
  (`pipeline/stages.py`'s `shared_vascular_community_partition`) instead of computing it twice.
- **`statistics/three_dim_distances.py`** — cell-to-vessel distances (`measurement_3d_to_cell_mask`,
  run last in `export_results`): the gap between voxelised volumes, so a cell touching a vessel is
  0 µm from it, with `vessel_contact`. The vessels are `measurement_3d_vessel_mask_path` if set,
  else the run's segmentation, else the graph's tubes; the vessel named is the one whose lumen the
  nearest vessel point lies in, never a bridge. Preflight checks shape and voxel size
  (`checks.check_cell_mask_measurement`). An optional path of this kind is `Setting.optional_path`
  (unset falls back, set must exist).
- **`statistics/layout.py`** — three measures, each its own `statistics_*` toggle (on): the
  junction shape (the three angles at every junction of three, each vessel read
  `JUNCTION_DIRECTION_REACH_UM` along its centreline; acute below `ACUTE_JUNCTION_DEG`), tissue
  coverage (distance from a probe grid through the image box to the nearest centreline) and vessel
  columns (vessels within 30 degrees of z: length share, density, Clark-Evans spread). The synthetic
  template reads them (`synthetic.template.read_layout`, measured off the graph for a report saved
  before them) and the comparison bands them.
- **`statistics/tissue_volume.py`** — `measure_tissue_volume` (Additional measurements tab, off by
  default): the tissue in the raw image (`tissue_raw_tiff_path`, else `raw_image_path`) as a closed
  surface mesh, so vessel density can divide by tissue rather than the bounding box. Measured once
  per network (`stages.tissue_measurement`, cached on `VesselNetwork.tissue`) so perturbations
  divide by the same tissue as the baseline; writes `{stem}_tissue_volume.csv` and
  `{stem}_tissue_surface.vtp`.

### Optimisation, exports and the panel (`docs/notes/gui.md`)

- **`optimisation/`** — the panel's **Optimise settings**: a sequential, image-informed search
  over segmentation cleanup, Skeletonise and Graph settings (`search.py`) and, separately, the
  FWHM diameter settings (`fwhm_search.py`; a trial measures through the run's own call, inside
  the whole vessel graph). Candidates come from the image itself
  (`candidates.py`), trials are scored by pure functions (`metrics.py`), and the result is a
  config file plus a readable report (`report.py`). **A trial skeletonises as the run does**
  (`PLAN_optimisers.md`): the panel hands the search the run's grid
  (`stages.load_volume_on_run_grid`), its whole settings, voxel counts on that grid
  (`skeleton_voxel_settings_on_grid` in, `_from_grid` out) and its thick-vessel restriction
  (`stages.thick_vessel_restriction_mask`); plain trials go through
  `io.load._skeletonize_loaded_volume`. Every step's arguments come from the pipeline's own
  builders (`stages.segmentation_cleanup_arguments`, `skeleton_cleanup_arguments`,
  `thick_region_settings` + `thick_vessel_refinement_arguments`, `graph_build_arguments`,
  `centreline_smoothing_arguments`), so a setting a stage starts reading reaches the trials with
  no change here; a setting a caller leaves out is read as its schema default. **A trial's graph
  is the run's**: built through `stages.network_context` and finished by
  `stages.finish_network_graph`, as `build_network` does, so a step added to the finish reaches
  the optimiser for free; the scorecard marks dead ends with `stages.mark_dead_end_kinds` and
  counts them by kind, measures only (no kind is better until a marked grid says so).
  `tests/test_optimisation_search.py` pins a trial's skeleton `==` `skeletonise`'s, its graph `==`
  `build_network`'s edge for edge, and each step's arguments `==` the run's. The search's own
  coarser grid is reduced by block max, not import's majority, and its report says so (D2).
  **Optimise endothelial settings** (`endothelial_search.py`,
  shown instead of the FWHM button when the raw image stains the wall) sweeps the ring fit's
  contrast gate, and its blur and wall only where the image's rings will not calibrate them or the
  settings fix them (then the image's own values, fixed; Harvey's rule); a trial reads
  through `apply.measure_endothelial_diameters` with the run's config, each blur's calibration
  fits made once (`apply.endothelial_calibration_fits`), scored on planted hollow vessels
  (`haemodynamics/endothelial_planted.py`), the sample and decoys. **Check segmented image** is
  `preprocessing/segmentation_quality.py` + `segmentation_raw_comparison.py`.
- **`visualization/geometry.py`** — `edge_polyline`: an edge's `voxels` (or its two node positions)
  turned into a polyline that runs `u`→`v` and touches both nodes. The VTK export, the pericyte
  point derivation and two plotly writers each answered that separately, and drew vessels in
  slightly different places; this is the one answer.
- **`gui/boundary_picking.py`** — the four boundary roles' coordinate and volume settings as napari
  Points and Shapes layers, and back. Pure, like the rest of `gui/` bar the modules that
  touch Qt (`_widget.py`, `log_view.py`, `help_view.py`, `canvas_illumination.py`, `rotation_movie.py`, and
  only inside functions): settings in,
  layer specs out, layer data in, settings out, nothing importing napari. `rectangle_from_box` and
  `box_from_rectangle` are exact inverses, which is what lets an edited layer *be* the setting.
- **`gui/run_snapshot.py`** / **`gui/stage_checkpoints.py`** — save a finished run to a `.haemorun`
  and load it back; keep per-stage snapshots so a tab can re-run from its stage. Save captures on
  the GUI thread and writes on a worker (`save_run_file(background=True)`), gzip level 1
  (`COMPRESS_LEVEL`) into a `.part` file moved over the name once complete.
- **`gui/layout.py`** — where each row sits on its tab: one box per schema section, or grouped by
  hand (`TAB_BOXES`). Every `advanced` setting goes behind an Advanced button anchored on the
  innermost ordinary row it needs, so buttons nest as the settings do. The panel follows each row's
  whole prerequisite chain (`form.prerequisite_chain`). Tests open every button with
  `panel._haemolynx_expand_advanced()`.
- **Statistics tab** (`gui/statistics_view.py`, `_widget.py`'s `_StatisticsPanel`) —
  `export_results` leaves what it measured on the graph as
  `G.graph[pipeline.stages.STATISTICS_REPORT]` (`{"mode", "csv", "sections"}`, one section per
  measure, from `statistics.compute_vessel_statistics_by_measure`); the tab draws a button per
  section. `run_pipeline_stages` drops the report from a resumed network.
- **`gui/layer_sets.py`** — what the view panel's "Showing" menu swaps: the baseline network or
  one perturbation's, every other hidden. A perturbation's `LayerSpec`s carry `layer_set=<its name>`
  (stored in the layer's `OURS` tag); the baseline's are `None`. Sweep sliders sit in the view
  panel's Sweep box. "Colour by", "Colour range" and the "Show" checkboxes (`VIEW_TOGGLES`) act on
  the shown network through the same paths as the layer controls, and a box mirrors its layer's
  `visible` rather than fighting the eye icon.
- **`gui/vessel_tubes.py`** — the vessel tube mesh, display only (the graph and its diameters are
  untouched): `vessel_tube_mesh(vectors, features)` is what `_sync_vessel_tubes` calls. A
  zero-resistance bridge is not vessel and is drawn so (dashed lines, `dash_polyline`; thin flat
  dashes among the tubes). Render quality and the tube-diameter choice (`per_vessel` or `uniform`)
  are session-wide.

### Batch runs and synthetic networks (`docs/notes/batch_run.md`, `synthetic.md`)

- **Batch run** (`PLAN_batch_run.md`) — the pipeline once per segmented image in a folder, or,
  with `use_ilastik_segmentation` on, per raw image (`BatchFolders(from_raw=True)`,
  `batch_from_raw`), each named `{raw stem}_segmented` after the segmentation ilastik makes
  (`io.ilastik.ilastik_segmented_stem`, the one naming rule). `io/batch_matching.py`'s
  `match_batch` pairs each image with its raw image, masks and the other files the run reads
  (`FILE_ROLES`: pericyte, cell, 3D-distance vessel, tissue, blocks; a folder each, matched only
  while read, `batch_file_roles`) by name; ties are named, never guessed. A folder given turns on
  what reads its files, in the window and on the command line (`settings_reading_folders`: the
  switches over the row; a mask of blocks adds a `capillary_block_mask` perturbation); nothing is
  turned off. `pipeline/batch.py`:
  `item_settings` (each image's files, its perturbations' too, and its own output folder),
  `check_batch(settings, schema, folders, match)` (refuses what cannot be per-image: inlets and
  outlets its large vessel masks do not choose, whatever the Inlet/Outlet method, a large tier
  method other than `mask_stump`, vessel boundaries by node IDs, coordinates or volume, judged on
  the image's own masks (the panel's mask rows are empty in a batch); synthetic; one `FILE_ROLES`
  file read for every image), `batch_preflight`. ilastik's vessel masks read each
  image's own raw image.
  `gui/batch_run.py`'s `run_batch` runs
  them in turn with fresh state each, records a failure and goes on, rewrites `batch_summary.csv`
  after every image; every image passes its checks or nothing runs. Headless:
  `python -m haemolynx.gui.batch_run` (`batch_run_cli.py`). Conditions and the batch's statistics
  (`statistics/batch_comparison.py`): independent images (Mann-Whitney, Benjamini-Hochberg) or
  paired by subject (Wilcoxon), with `--exclude-section`. In the panel, a set batch is panel state
  (`batch_mode.setup`), not settings. Each image's checks refuse an output path past Windows'
  limit while long paths are off (`check_output_path_lengths`, in every run's preflight). A set batch greys what acts on one
  image (Check segmented image, the optimisers, Run from this stage) and reads the rows it fills
  as set for greying (`BatchSetup.gates`); Load run leaves it, and is refused while a batch runs.
  The Batch run button greys under a synthetic network and while one image runs, never while a
  batch is set or running (`batch_button_greyed`, `RunState.on_change`). Each image's on-disk caches (its decompressed input, checkpoint
  pickles) are deleted once it ends (`batch_run.clear_image_caches`); its thick-vessel region stays,
  as a later run loading its skeleton would find it again.
- **`synthetic/`** — a network drawn to a previous run (see *A synthetic network* above).
  `template.py`'s `NetworkTemplate` (from the saved statistics report or the graph), `generate.py`
  (+ `trees.py`, `bed.py`, `polylines.py`) draws it, `compare.py` scores it per characteristic,
  every band from its one `TOLERANCES` table. The large tier is a trunk handing side branches to
  the bed at its orders' own widths (Murray's law in the Art/Ven tier only), grown in the cells
  the template's trees of that side occupy (`trees.TreeLayer`), ending as often per order as the
  template's (its side branches, `organisation.tree_leaves_by_order`) and keeping to their
  course (`trees.TRUNK_PERSISTENCE`), the side's trees kept of several grown that reach nearest the
  template's (`generate._grow_side_to_reach`); the bed's vertices (a Voronoi bed's seeds) are the
  template's capillary vertices moved by their spacing (`bed.template_vertices`; a scaled box: laid
  cell by cell to its density, `bed.density_vertices`), it runs the way its capillaries run (each
  direction judged against its own chord length, `bed.class_chord_ratios`: Stack A's columns) and its
  vessels curve as theirs do (`polylines.lobes`; each capillary its chord times a tortuosity drawn
  from the template's, `generate._capillary_lengths_by_tortuosity`; each tree vessel's turn drawn
  from the template's own tree vessels, read at 10 um steps, and a fine wobble bringing its turn read
  at 2 um to the template's, `generate._with_fine_wobble`), all read by `synthetic/organisation.py` and
  scored in the comparison (a layout only where the template has one, `compare.dispersion`), along
  Delaunay edges or, with `synthetic_bed_model=voronoi`, a Voronoi tessellation's cell edges, its
  corners moved rank for rank onto the template's junction depths
  (`organisation.capillary_junction_depths_rel`, `bed.depths_like_template`): a tessellation puts
  its corners above and below a sheet of seeds, not in it.
  The network is closed by default (`synthetic_open_ends=closed`: no vessel leaves the box, all
  flow in at the inlets and out at the outlets, shown in the viewer; `template` cuts the
  template's count at the faces) without interior dead ends (`synthetic_interior_dead_ends`, off):
  the template's dead ends not drawn are joined in pairs, a capillary fewer and a loop more each
  (`generate.dead_end_pairs_joined`; those rows are judged against what the pairs make), and the
  comparison reports what was not drawn (`compare.not_drawn`, `not_held`). The template's layout
  (`NetworkTemplate.layout`, `statistics/layout.py`) is drawn to where it can be: the bed's fill
  penalises a vessel leaving a vertex within 45 degrees of another, scaled by how far below the
  fill's own acute share the template's lies (`bed.acute_weight_for`), and trades edge ends after
  (`_Fill.relax_junctions`: degrees and pieces kept); the capillaries' tortuosity tail follows the
  template's median and 90th percentile. Its holes are not drawn to (`docs/notes/synthetic.md`).
  `PLAN_synthetic_physiology.md` has what is still open. **A batch's condition as the template**
  (`PLAN_batch_templates.md`): every batch run writes `{condition}.haemobatch` (`batch.haemobatch`
  with none; `gui/batch_run.write_batch_templates`), and `load_template` reads one as its runs
  averaged (`synthetic/average.py`, `batch_template.py`); its comparison reports each row's range
  over the runs beside the band. `validate_synthetic_graph` pins the graph contract
  (int ids, `pos`/`voxels` in µm, `length` the polyline's, `diameter_source="synthetic"` and, given
  the template, its `diameter_basis`, no degree-2 node, `dead_end_kind` on every dead end,
  connected). A width drawn from a lognormal (a capillary's, a tree's first vessel's) stays within
  `trees.DIAMETER_CLIP` of its median and above `trees.MIN_DIAMETER_UM`, twice the surface layer
  the in vivo law is singular at (`trees.clip_drawn_diameters`).
- **Presets** (`pipeline/presets.py`) — `PRESETS`, named partial configs: the panel's Preset menu
  under Load config... sets the rows a preset names and nothing else, and keeps no state (a config
  or run loaded afterwards puts the menu back to None). Switches and choices only, never a file or
  a threshold. The `USAGE_PRESETS` between them name every setting any of them sets, so one chosen
  after another gives the same run (`tests/test_pipeline_presets.py`); the rest add to a usage.
  `examples/pipeline_presets.py` offers them on `--preset` beside its own (which name files), and
  checks every one against the schema at import. The override engine is `parsers/cli.py`.
  **Saved presets** (`pipeline/saved_presets.py`): the menu's "Save these settings as a preset..."
  writes the panel's settings, those away from their defaults, to one YAML file per preset in the
  user's settings folder (`saved_preset_dir`, `HAEMOLYNX_PRESET_DIR`; the tests point it at an
  empty folder). `held_by_saved_presets` is the one rule for what a preset leaves out: files and
  folders, one image's channels, labels, voxel size, axis order, every crop setting, nodes and vessels, and
  the switches reusing cached outputs. Loading one is a whole set: what it names, every other
  setting it holds back to its default, the rest left as they are.
  **Saved perturbations** (`pipeline/saved_perturbations.py`): each perturbation's "Save for later
  runs" writes its entry (name, type, the overrides its type reads, less what
  `held_by_saved_presets` leaves out: masks, H5 datasets, vessels by ID) to one YAML file in
  `saved_perturbation_dir` (`HAEMOLYNX_PERTURBATION_DIR`, beside the presets' folder). The menu under
  "+ Add a perturbation" adds one to the end of the run's list (`add_saved_entry`, renamed if its
  name is taken), never replacing the list as a preset does; it re-reads the folder as it opens.
  Read back through `Schema.upgrade`; what a run cannot take is passed over and named.
