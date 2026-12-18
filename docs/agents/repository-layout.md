# Repository layout

Agent reference, linked from `CLAUDE.md`. Read the section you need.

## Repository layout

```
haemolynx/
├── src/haemolynx/          # Installable package (setuptools; pytest's pythonpath is src and scripts)
│   ├── geometry.py         # Polyline arc length, shared by haemodynamics and visualization
│   ├── classifier/         # HaemoLynx's own pixel classifier (ilastik's way, in the panel):
│   │                       #   features.py (the filter bank, exact in any box), forest.py
│   │                       #   (the forest as plain arrays, its own walk), model.py (the
│   │                       #   .haemoclf file), apply.py (a raw image segmented in one pass
│   │                       #   for every classifier), preview.py (the part of the plane on
│   │                       #   screen, as labels are painted), lazy.py (a TIFF read where it
│   │                       #   is looked at), sparse.py (labels holding only what is painted),
│   │                       #   slabs.py (masks kept a slab at a time: a stopped segmentation
│   │                       #   taken up), familiar.py (an image unlike the training images,
│   │                       #   warned of), ilastik_labels.py (an .ilp's labels read as strokes),
│   │                       #   memory.py (reads larger than memory refused)
│   ├── io/                 # load.py (TIFF/H5 -> skeleton), load_2d.py (a 2D image as a
│   │                       #   z=1 volume), crop.py (crop on import: one box of voxels cut
│   │                       #   from the image and every volume read alongside it, the box
│   │                       #   kept on the graph), downsample.py (downsample on import: the
│   │                       #   segmented image read onto a coarser grid after the crop, every
│   │                       #   mask reduced by the same blocks and the raw image brought onto
│   │                       #   that grid; the record kept on the graph), ilastik.py, voxel_validation.py, axis_order.py,
│   │                       #   raw_volume_cache.py (reuse a memmapped raw volume across runs),
│   │                       #   channels.py (a composite's channels, named as Fiji names them),
│   │                       #   vessel_masks.py (mask loading/validation),
│   │                       #   vessel_mask_split.py (the large masks cut by width into large
│   │                       #   and small ones, when no small masks are given),
│   │                       #   vessel_mask_discovery.py (the masks beside the input image,
│   │                       #   found by file name), batch_matching.py (a batch run's
│   │                       #   images matched to their raw images, masks and other files by name)
│   ├── preprocessing/      # skeleton.py — skeletonize, bridge, clean, bundle refinement;
│   │                       #   thick_vessels.py (thickness-gated skeletonisation of fat
│   │                       #   vessels) + thick_vessel_braid_guard.py + thick_vessel_region_cache.py
│   │                       #   (the region, kept beside the skeleton between runs) +
│   │                       #   thick_vessel_tree.py (the large-stack centreline tree, a low-RAM
│   │                       #   toggle: no per-voxel graph, no arm cap); segmentation_cleanup.py
│   │                       #   (pre-skeleton mask cleanup), segmentation_quality.py and
│   │                       #   segmentation_raw_comparison.py ("Check segmented image");
│   │                       #   raw_stain.py (whether the raw image stains the lumen or
│   │                       #   the wall round it: raw_image_stain's auto);
│   │                       #   raw_evidence.py (RawEvidence: the raw image read in windows
│   │                       #   where the mask is silent, calibrated once a build and kept
│   │                       #   on the graph; measures only, no rule reads it);
│   │                       #   skeleton_consistency.py (skeleton vs mask), memmap_support.py
│   │                       #   (disk-backed volumes, the low-RAM option), pointwise_distance.py,
│   │                       #   blockwise_edt.py (a distance transform's exact answers, a padded
│   │                       #   block at a time) and slab_labels.py (components labelled a slab
│   │                       #   of planes at a time), the low-RAM option's thick-vessel steps,
│   │                       #   bridge_mask_support.py (whether a bridge path stays in the mask
│   │                       #   and off a vessel already in the same lumen),
│   │                       #   shared_volume_tasks.py (per-item work over one volume, shared
│   │                       #   out to worker processes that read one memmapped copy)
│   ├── graph/              # assemble.py (orchestrator) + build, reconnect, optimise, degree2,
│   │                       #   prune, collapse (+ direction_aware_collapse, persistence_collapse,
│   │                       #   cartwheel_guard), branch_order, boundaries, boundary_node_fallback,
│   │                       #   large_vessels, large_vessel_network, cut_at_large_vessel_volumes,
│   │                       #   confidence_vessel_assignment, mask_component_volume,
│   │                       #   mask_continuity (small-mask bridging), small_vessel_redefinition
│   │                       #   (tangential / sandwiched small-mask relabelling),
│   │                       #   diagnostics, validate, _helpers, _platform,
│   │                       #   smoothing.py (centreline smoothing — rewrites `length`),
│   │                       #   thick_vessel_junctions.py (IS_ZERO_RESISTANCE bridges),
│   │                       #   thick_vessel_bridge_shapes.py (what shape each bridge came out),
│   │                       #   junction_bridges.py (a narrow vessel's stretch inside a wider
│   │                       #   one's lumen, a zero-resistance bridge; opt-in),
│   │                       #   communities.py (vascular communities), edit.py (the panel's
│   │                       #   graph edits), post_processing.py (4+ junctions: delete
│   │                       #   vessels / split with a connector; Add vessel's click-by-click
│   │                       #   A* traces through mask or raw data), terminal_node_assignment.py
│   │                       #   (terminal-node assignment), mask_recovery.py (segmented vessels
│   │                       #   the graph lost, traced and joined back through the mask),
│   │                       #   lumen_loops.py (loops lying inside one lumen: Lee rings, broken),
│   │                       #   doubled_stretches.py (centreline doubled beside another in one
│   │                       #   lumen, rewired), connectivity.py (the connectivity CSV: one row
│   │                       #   per vessel, oriented away from the inlets),
│   │                       #   facing_ends.py (two dead ends heading for each other across a
│   │                       #   gap in the segmentation, joined), network_review.py (what the
│   │                       #   Post processing tab's review lists find, one finder per list),
│   │                       #   dead_ends.py (what each dead end is: the one definition),
│   │                       #   dead_end_extension.py (dead ends drawn on to the face, traced
│   │                       #   on through the mask, joined to the vessel ahead; opt-in),
│   │                       #   skeleton_retrace.py (skeleton the clean-up took round a wide
│   │                       #   hole, drawn back after it), vessel_size_classes.py (vessels
│   │                       #   classed by measured width against stated thresholds: the
│   │                       #   size convention, the masks' alternative), crop.py (a network
│   │                       #   cut to a box as an image of it would have it)
│   ├── haemodynamics/      # poiseuille, viscosity (the laws), resistance, apply,
│   │                       #   fwhm_diameter.py (FWHM diameters), raw_section.py (the raw
│   │                       #   cross-section fitted where FWHM fails, opt-in), edt_diameter.py
│   │                       #   (mask diameters), endothelial.py (internal diameter inside an
│   │                       #   endothelial stain's wall, FWHM's alternative), sections.py (the
│   │                       #   cross-section sampler/models/worker pool both share),
│   │                       #   fwhm_decoys.py (FWHM where there is no vessel), fwhm_planted.py
│   │                       #   (vessels of known width planted in the raw image, which the
│   │                       #   FWHM optimiser scores accuracy by), endothelial_planted.py
│   │                       #   (the same for the ring fit: hollow vessels of known lumen),
│   │                       #   haematocrit_distribution.py (Pries-Secomb phase
│   │                       #   separation), red_cells.py (tube haematocrit by the Fahraeus
│   │                       #   relation, red-cell velocity, flux and spacing, read off the
│   │                       #   solve), constriction (the one constriction model) + its
│   │                       #   site-choosing strategies: probability, pericyte_mask;
│   │                       #   constriction_strategy (which strategy a run uses),
│   │                       #   pericyte_comparison; perturbations.py (typed settings overrides
│   │                       #   to re-solve for) and what they run: arteriole, capillary,
│   │                       #   capillary_block (+ capillary_block_mask: the vessels a mask's
│   │                       #   blobs sit in), pericyte_sweep, pericyte_geometry_sweep,
│   │                       #   sweep_flows (per-grid-point flows for the viewer),
│   │                       #   mask_distribution (a pericyte or block mask's objects: density
│   │                       #   by branch order and per mm of capillary, their vessels' length,
│   │                       #   width and angle, depth in the image);
│   │                       #   pericyte_measurements.py (around each pericyte of a mask: its
│   │                       #   vessel's diameter profile, its nearest junction, its branch's
│   │                       #   resistance uniform and narrowed as measured; the
│   │                       #   pericyte_measured_constriction perturbation re-solves with it);
│   │                       #   open_ends.py (the boundary condition on vessels leaving
│   │                       #   the image, open_end_model)
│   ├── statistics/         # comprehensive.py (compute_comprehensive_vessel_statistics,
│   │                       #   the orchestrator; compute_vessel_statistics_by_measure, the
│   │                       #   same rows a section per measure), topology.py, shape.py, bifurcation.py
│   │                       #   (junction morphometry + per-branch-order aggregation, which
│   │                       #   share the parent/daughter edge classification),
│   │                       #   network_measures.py (betweenness + communities),
│   │                       #   exact_betweenness.py (exact betweenness in worker processes,
│   │                       #   a batch of sources at once, networkx's to the bit),
│   │                       #   network analyses: inlet_outlet_routes (bottlenecks, shunts),
│   │                       #   transit_time, flux_heterogeneity (the CV of flow and velocity
│   │                       #   over the vessels carrying flow, the flowing volume; before and
│   │                       #   after in the block comparison), territories, capillary_bed_joins (the B order
│   │                       #   each feed's capillary bed joins another's, Kaplan-Meier),
│   │                       #   capillary_paths (the capillary orders between arteriole
│   │                       #   and venule: per capillary draining into a venule, the
│   │                       #   fewest capillaries back to an arteriole, and the
│   │                       #   shortest such route in microns, beside the straight
│   │                       #   line between its ends),
│   │                       #   current_flow, occlusion, loops,
│   │                       #   strahler, spectral, over _route_graph.py / _flow_system.py;
│   │                       #   _contracted.py (the network as the statistics measure it:
│   │                       #   each bridge's two ends one node, each vessel spanning its
│   │                       #   own ends); csv_export.py, _sampling.py (one shared seed constant),
│   │                       #   three_dim_distances.py (cell-to-vessel distances),
│   │                       #   layout.py (how the vessels lie: junction shape, tissue
│   │                       #   coverage, vessel columns along z),
│   │                       #   tissue_volume.py (the tissue's volume and surface mesh
│   │                       #   from the raw image, what vessel density divides by),
│   │                       #   dead_ends.py (the statistics CSV's Dead Ends section),
│   │                       #   vessel_classes.py (its Vessel Classes section: the same
│   │                       #   measures per class -- large/small arterioles, capillaries,
│   │                       #   small/large venules, or a global run's large/small vessels),
│   │                       #   batch_comparison.py (a batch's statistics side by side:
│   │                       #   each image, each condition's summary, two conditions tested),
│   │                       #   glossary.py (every statistic's definition and unit: the CSVs'
│   │                       #   Unit/Notes, docs/statistics_glossary.md; a new statistic needs a term)
│   ├── optimisation/       # "Optimise settings": search.py (segmentation cleanup,
│   │                       #   Skeletonise and Graph settings), fwhm_search.py (FWHM
│   │                       #   settings), endothelial_search.py (the ring fit's blur, wall
│   │                       #   and gate), candidates/metrics (+ fwhm_ variants), report,
│   │                       #   progress, trial_cache (a trial asked for again is not rerun),
│   │                       #   scorecard (the starting settings against the chosen ones)
│   ├── gui/                # napari plugin: form.py (schema -> form rows, pure),
│   │                       #   tabs.py (one tab per stage), layout.py (each tab's
│   │                       #   boxes and nested Advanced buttons, pure),
│   │                       #   progress.py (what the
│   │                       #   progress bars read, pure), results.py (what each
│   │                       #   stage puts in the viewer, pure), layers.py (an open
│   │                       #   layer -> run settings, pure), boundary_picking.py
│   │                       #   (boundary settings <-> napari Points/Shapes, pure),
│   │                       #   view_snap.py (XY/XZ/YZ plane -> dims order / camera
│   │                       #   directions, pure), canvas_illumination.py (the view
│   │                       #   window's surface lamp), rotation_movie.py (the view
│   │                       #   window's 360° movie about z: tilt, speed, a Rotate preview,
│   │                       #   MP4/GIF), layer_sets.py (baseline/perturbation
│   │                       #   network swap for the view panel's "Showing" menu, pure),
│   │                       #   statistics_view.py (the left panel's Statistics tab: a
│   │                       #   button per measure the last run's statistics found, pure),
│   │                       #   perturbation_editing.py, graph_click.py
│   │                       #   (a click -> the vessel under it), post_processing.py
│   │                       #   (what the "7. Post processing" tab draws, pure), raw_panel.py
│   │                       #   (its chosen item in its own plane, segmentation beside the
│   │                       #   raw image, pure), branch_hover.py,
│   │                       #   vessel_tubes.py, run_state.py, run_log.py + log_view.py,
│   │                       #   run_snapshot.py (.haemorun save/load), stage_checkpoints.py
│   │                       #   (re-run from a tab), optimise_progress.py, optimise_review.py
│   │                       #   (an optimiser's proposal before Apply, pure), chrome_tooltips.py
│   │                       #   (hover text for non-setting controls), setting_tooltips.py
│   │                       #   (each setting's hover text, short and for a new user;
│   │                       #   `help` stays the config comment), stage_help.py
│   │                       #   (one help page per tab; the text is human-written),
│   │                       #   help_view.py (the ? window: directory and text),
│   │                       #   vessel_mask_search.py (when the panel looks for vessel
│   │                       #   masks and which rows it fills, pure),
│   │                       #   pericyte_mask_search.py (the pericyte mask rows filled from
│   │                       #   beside the input image and kept naming one mask, pure),
│   │                       #   template_basis.py (Segmentation source set to a picked
│   │                       #   synthetic template's diameter basis, pure),
│   │                       #   batch_run.py (a batch: one run and .haemorun per image,
│   │                       #   no Qt; `python -m haemolynx.gui.batch_run`) + batch_run_cli.py
│   │                       #   (its command line: the one gui module allowed to print),
│   │                       #   _widget.py (the panel), napari.yaml (npe2 manifest)
│   ├── visualization/      # plot.py, vtk_io.py, pipeline_artifacts.py,
│   │                       #   geometry.py (an edge -> a drawable polyline),
│   │                       #   secomb_io.py (a solved network as Secomb's Network.dat,
│   │                       #   for NetFlow and FlowEstimate, and their output read back),
│   │                       #   connectivity_map.py (a 2D map drawn from the connectivity CSV),
│   │                       #   dilation_curves.py, perturbation_plots.py, flow_direction.py,
│   │                       #   large_vessel_assignment.py, _helpers.py
│   ├── parsers/            # schema.py, config.py, cli.py, checks.py — the settings machinery
│   ├── synthetic/          # network_source=synthetic: template.py (what a run's .haemorun
│   │                       #   says its network is like, by its statistics or its graph),
│   │                       #   generate.py + trees.py + bed.py + polylines.py (a new network
│   │                       #   drawn to it), compare.py (how close it came, per characteristic),
│   │                       #   draft.py (the network while it is drawn), organisation.py (where
│   │                       #   a template's vessels lie and which way they run), average.py +
│   │                       #   batch_template.py (a batch condition's runs as one template:
│   │                       #   the .haemobatch file), surround.py + hole.py (a network drawn
│   │                       #   round an image's own: its open ends, the box left empty, the
│   │                       #   two joined; PLAN_synthetic_surround.md)
│   └── pipeline/           # A package, not a module: schema.py (the pipeline's 500+ settings),
│                           #   settings.py, checks.py (preflight), stages.py (one
│                           #   function per stage + run_pipeline_stages), progress.py
│                           #   (the ordered STAGES + the progress callback), citations.py
│                           #   (what a run used, and how to cite it), provenance.py (the
│                           #   run manifest beside every run's outputs), naming.py (the
│                           #   one stem a run's outputs carry, run_stem, and the one folder
│                           #   they go in, output_dir: run_output_dir), batch.py (one
│                           #   image's settings in a batch, and the batch checks),
│                           #   export_dictionary.py (every output file's columns, arrays and
│                           #   units: docs/export_dictionary.md; a new output column needs an
│                           #   entry), presets.py (the panel's Preset menu: named sets of
│                           #   switches to start from, also offered by --preset),
│                           #   saved_presets.py (the panel's settings saved as a user's own
│                           #   preset on this machine, less one image's files and details),
│                           #   saved_perturbations.py (one perturbation saved on this machine,
│                           #   added to a later run's list); public:
│                           #   default_schema, write_default_config, preflight
├── examples/               # Runnable pipelines and settings (not the core library API surface)
│   ├── resistance_network_pipeline.py        # Main example: config + CLI over haemolynx.pipeline
│   ├── brain_network_pipeline.py             # Whole-brain run: pipeline + pericyte dilation sweep
│   ├── carotid_image_to_model.py             # Carotid dataset: the same pipeline, its own config
│   ├── simple_network_haemodynamics.py       # Hand-built graph: the haemodynamics API on its own
│   ├── *_schema.py / *_config.yaml           # Settings an example adds on top of
│   │                                         #   haemolynx.pipeline.schema; configs are generated
│   ├── pipeline_presets.py                   # The panel's presets + the examples' own, for --preset
│   └── regenerate_configs.py                 # Rewrite every *_config.yaml from its schema
├── docs/
│   ├── export_dictionary.md       # Every output file's columns and units (generated, see
│   │                              #   pipeline/export_dictionary.py)
│   ├── statistics_glossary.md     # Every statistic's definition (generated, statistics/glossary.py)
│   └── notes/                     # Design notes and measurement history, one file per area
├── tutorials/
│   ├── README.md                  # The user guide the main README points to
│   ├── dev_README.md              # Tests, branch comparison, adding a setting, releasing
│   ├── pipeline_tutorial.ipynb   # **Source of truth** for the step-by-step tutorial
│   ├── pipeline_tutorial.py       # Auto-generated from the notebook (do not edit by hand)
│   ├── tutorial_plots.py          # Inline plot helpers for the notebook
│   └── export_notebook.py         # nbconvert export used by integration tests
├── scripts/                # Developer tools, not part of the package
│   ├── compare_branches.py # Run the pipeline on this branch and on a reference
│   │                       #   ref, and diff the numbers (never runs in CI)
│   ├── branch_comparison/  # metrics/report (pure, unit-tested) + runner
│   ├── graph_artefacts.py  # Rebuild a run's graph step by step and measure its lumen
│   │                       #   artefacts and dead ends (graph_artefacts/: report,
│   │                       #   dead_end_census: by kind, place, depth, step, flow coverage)
│   ├── dead_end_review/    # The marked grids dead ends are calibrated on: G1-G3 (build_grids.py),
│   │                       #   G4 (build_g4.py: segmentation, dextran and claudin-5 side by side),
│   │                       #   DR1 (build_dr1.py: does the vessel go on past the tip?),
│   │                       #   DR2 (build_dr2.py: and does E4's route follow it?)
│   ├── *_review/           # The other marked grids' builders and mark fitters (see Marked
│   │                       #   example grids): bridge_review (M), doubled_run_review (H, H2),
│   │                       #   loop_review (I), stub_protrusion_review (S), thick_bridge_review,
│   │                       #   thick_junction_review, uncovered_review (UR1),
│   │                       #   vessel_class_review (AV1, SZ1, SZ2, SZR)
│   ├── release_review.py   # The release review's scorer, package release_review/ (TEMPORARY:
│   │                       #   see Release review)
│   ├── open_end_sensitivity.py # One solved network under every open_end_model
│   ├── surround_check.py   # Every open_end_model, and the surround, against a known beyond:
│   │                       #   a box cut from a larger synthetic network, scored vessel by
│   │                       #   vessel; the report ends with the surround's kill criterion
│   │                       #   (--truth-roots z_faces: trees rooted inside the image, D5's
│   │                       #   harder truth)
│   ├── stats_cross_check.py # The statistics against skan, maskel and VesselVio on one mask
│   │                       #   (stats.8a), and a ledger of which HaemoLynx step makes each
│   │                       #   difference (stats_cross_check/; VesselVio, GPL, run as a program)
│   ├── secomb_comparison.py # The flow solve against Secomb's NetFlow and FlowEstimate
│   │                       #   (flow.8a): builds them from clones kept outside the repo
│   └── install_git_hooks.py # git_hooks/ into this clone: post-checkout/post-merge bring
│                           #   back the local-only files a pull, rebase or checkout deleted
├── tests/                  # Unit + integration tests (see Testing below)
│   ├── conftest.py         # Shared fixtures; matplotlib Agg backend
│   └── integration/        # Full-pipeline and tutorial tests (@pytest.mark.integration)
└── tests/data/             # Small TIFF/H5 fixtures for tests and tutorial input
```
