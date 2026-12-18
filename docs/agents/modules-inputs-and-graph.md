# Key modules: inputs, vessel masks and graph building

Agent reference, linked from `CLAUDE.md`. Read the section you need.

## Key modules (quick reference)

Each entry says what a module is for and the rules a change to it must keep. Why a rule or
default is what it is (the marked grids it was fitted on, benchmarks, Stack A and Stack E numbers)
is in [`docs/notes/`](docs/notes/README.md), one file per area, named in each heading below.
**Keep entries here short:** a new measurement history goes in `docs/notes/` or the matching
`PLAN_*.md`, not in this file.


### Inputs and vessel masks (`docs/notes/vessel_masks_and_boundaries.md`, `downsample_and_crop.md`)

- **`io/axis_order.py`** — canonical `(z, y, x)` convention: `normalize_axis_order`, `apply_axis_order`
  (transposes an input volume to canonical order), `voxel_size_zyx_from_xyz` / `voxel_size_xyz_from_zyx`.
- **`io/ilastik.py`** — `run_ilastik_headless_segmentation` (subprocess call to user-installed ilastik + `.ilp` project).
- **`io/vessel_masks.py`** — mask **loading & validation**: `load_large_vessel_masks`,
  `load_and_validate_vessel_masks` (includes the ilastik path for large/small masks). A mask with
  no voxel spacing of its own (an ilastik export) takes the main image's under the `auto` policy.
  The masks loaded last are cached per role, packed one bit a voxel and keyed on the files and
  every cleanup setting (`_LOADED_MASKS`, `clear_vessel_mask_cache`); each read gets a fresh array.
  - **Global masks**: a role given its arteriole/global mask and no venule mask loads as one mask
    of every vessel of that size, `(mask, None, voxel size, None)`. `vessel_masks_are_global(settings)`
    is the one test. Once any role is global the run classes vessels by size alone: no inlets,
    outlets, Large tier or small boundaries from the masks, vessels tagged `graph.GLOBAL_MASK_CLASS`
    by overlap, and `Unknown_Large` / `Unknown_Small` / `Unknown_Cap` in place of branch orders
    (`graph.assign_unknown_vessel_classes`). Statistics class them `large_vessel` / `small_vessel`
    (`GLOBAL_MASK_CATEGORIES`), on neither side. Preflight: `check_global_vessel_masks`.
  - **Masks found by file name** (`io/vessel_mask_discovery.py`'s `find_vessel_masks`, driven by
    `gui/vessel_mask_search.py`): ticking a mask switch, or changing the image paths while one is
    on, fills the role's rows from files beside the images, read by whole words (`large`/`small`,
    arteriole/venule synonyms). Ties are named, never guessed; a row holding a file the user
    chose keeps its role; loading a config or `.haemorun` never searches; nothing searches
    outside the panel.
- **Vessel classes by size** (`graph/vessel_size_classes.py`, `classify_vessels_by_size`, Harvey's
  convention 2026-10-27; `docs/notes/vessel_masks_and_boundaries.md`) — with no masks, each vessel
  is classed wide, mid or narrow by its measured width against two thresholds the run states (no
  default). It rides on the global masks' tags and `Unknown_*` labels, so every capillary reader acts
  on the narrow class, but every output names the classes by their widths (`size_class_title`,
  `statistics.vessel_class_title`), never as arterioles, venules or capillaries. `assign_diameters`
  measures, then classes and assigns branch orders, then fills in class medians and the table
  (`assign_edge_diameters(before_fallbacks=)`); post processing re-classes edits by the thresholds the
  graph records (`size_convention_of`). `graph.vessel_classes_by_size(settings)` is the one test.
  Preflight: `check_vessel_size_classes`; batches refuse it. No sides yet (waits on Mason's masks).
- **`graph/terminal_node_assignment.py`** — graph **terminal-node assignment** from masks:
  `select_terminal_nodes_from_large_vessel_masks`, `infer_boundary_nodes_from_small_vessel_masks`.
  A terminal the large-vessel cut made carries `CUT_FROM_LARGE_VESSEL` and every selector counts
  it as inside that mask. The progressive dilation (`small_vessel_mask_dilation_microns`) labels each edge at
  the first step that reaches it and re-judges unlabelled ones at every step.
- **`graph/large_vessel_network.py`** — the `mask_stump` method: inlets/outlets where a large mask
  is cut by an image face, one per place a component leaves a face: its footprints the component
  joins only deeper than `STUMP_CONTACT_DEPTH_UM` are a contact each (`_face_contacts`). A component
  under `large_vessel_stump_min_component_fraction` of the largest, a contact under that share of
  its component's largest on the face (a graze), or a contact wider than
  `STUMP_MAX_FOOTPRINT_CROSS_SECTIONS` (a vessel lying along the face) is no stump. Each stump snaps
  to the end of its own vessel at its face (`_own_face_end`: the end whose vessel runs most along
  the stump's mask, then the nearest), only to ends within its radius and `STUMP_SNAP_OFFSET_UM` of
  its contact, off the face and across it (`_near_contact`), each contact only to ends nearer it
  than its component's other contacts there (`_own_candidates`). Given the run's segmentation (`assign_boundaries` passes
  `network.volume.image` read as the run binarises it, a box at a time: `stages._SegmentationBoxes`;
  an ilastik export's background 2 is not vessel), an end must fill the mask it runs in (`_fills_its_mask`: half inside it,
  `STUMP_SNAP_MIN_FILL` times as wide there as the mask is deep), so a capillary ending in a large
  vessel's mask is no stump's end. A stump with no end of its own takes no node while another of the
  mask's stumps has one, else falls back to the nearest of its ends near the contact, then to the
  nearest terminal in the mask, with a `BoundaryCoordinateWarning`. Checked on Stack A only (Harvey's
  marks on four ends), not a marked grid.
- **`graph/boundary_node_fallback.py`** — `seed_nodes_without_mask_coverage`, read through
  `voxel_size_zyx` (edge voxels are microns, masks voxel-indexed). The large mask of the class
  counts as coverage when large vessels stay in the network, and
  `small_vessel_boundary_fallback_to_hop_distance` *adds* hop neighbours of uncovered seeds to the
  masks' boundary nodes; it never replaces the list.
- **Vessel-mask switches** (`graph/boundaries.py`'s `vessel_masks_in_use`,
  `inlets_outlets_from_vessel_masks`, `assigns_large_vessel_branch_orders`) — the one answer to
  whether a role's masks are used. A switch hidden under one the user unticked keeps its value, so
  mask loading, `assign_boundaries`, a resumed network, preflight, the citations and the panel's
  greying all ask these, **never the raw flags** (`tests/test_vessel_mask_switches.py`). What reads
  a role's own files (loading, ilastik, the file checks, batch matching, the panel's mask search)
  asks `vessel_mask_files_in_use` instead: the split below puts the small masks in use with no files.
- **Large masks split by width** (`io/vessel_mask_split.py`, Harvey's request 2026-11-02) — with
  only large masks given, `split_large_vessel_masks_by_diameter` (shown only while the small-mask
  switch is off; `graph.small_vessel_masks_split_from_large`) cuts each into the part where a ball
  `large_vessel_mask_split_diameter_um` wide fits **in the run's segmentation**, centred in the
  same mask (read with half the coarsest voxel spacing of slack), kept large, and the rest, the
  small mask of its side; a global mask splits into a global pair. The mask gives only the side: a
  classifier's mask may be far thinner than the vessel (Stack A's). Every caller hands
  `stages._split_large_vessel_masks` the segmentation (`_SegmentationBoxes`, or the skeletonise
  stage's binary image). Done after the large masks load, the wide part reaching the load-time
  dilation past the balls; no default width (preflight:
  `check_large_vessel_mask_split`). The small-mask assignment settings stay hidden at their
  values. `VesselNetwork.mask_split_diameter_um` lets a run resumed on the Boundaries tab cut
  again when the width changes, and `mask_sources` load a role again when its files, load-time
  clean-up or global reading change (`stages._vessel_masks_now_in_use`). Not checked on a marked grid.
- **Branch-order tiers** (`graph/branch_order.py`) — the Large_Art/Large_Ven tier is the vessels
  tagged in a large mask (`graph.LARGE_MASK_VESSEL_TYPE`) that connect to an inlet/outlet through
  tagged vessels. Art/Ven start at the hand-off nodes where a vessel leaves that tier, and run on
  along vessels tagged in their own small mask (`graph.SMALL_MASK_VESSEL_TYPE`,
  `_run_on_along_small_mask`), never across a capillary. A capillary leaving a large vessel is B,
  counted from it. With large masks alone the tiers still run (`assign_large_tier_branch_orders`,
  mode `large_tier`). `capillary_start_nodes(..., graph=G)` adds the Large_Art/B and Large_Ven/B
  hand-offs to the feeds and drains. An empty tier or boundary list the run expected warns
  (`MissingLargeVesselTierWarning`, `MissingSmallVesselAssignmentWarning`). The small-mask tiers
  have only been measured on stand-in masks. **B is counted through the vessels outside every
  tier alone** (`_capillary_branch_orders`); a capillary the arterial side reaches only through a
  vein is counted from the venous side and marked `graph.BRANCH_ORDER_BASIS`. Without a Large
  tier, Art and Ven stop at the bed's far side, and a tier that reaches it warns
  (`BranchOrderLeakWarning`; strict raises; Post processing's Boundary nodes list shows where).
  **An order steps only at a junction**: a node where two vessels meet (`_passing_nodes`, read on
  the whole graph, so a tier's hand-offs still step) is no step, so a fixture's chain of edges
  is one vessel of one order. **`branch_order_steps`** (`graph.BRANCH_ORDER_STEPS`, recorded on
  the graph): `every_junction` (default) steps a tier at every junction it passes, side branches
  included; `tier_branchings` only where three or more of its own vessels meet
  (`_tier_passing_nodes`). B is the same under both. Synthetic networks are always
  `every_junction` (`stages.branch_order_steps_in_effect`): the generator reads each tier order as
  one segment, so `check_template_run` refuses a template numbered `tier_branchings`, and
  preflight warns of a per-order diameter table under it (`check_branch_order_steps`). After every
  solve, a capillary an open end feeding through an image face reaches in fewer steps than any
  feed of its B count is marked `open_end_nearer` (`graph.mark_capillaries_nearer_open_end_feeds`,
  from `stages.solve`; perturbations keep the baseline's), its order unchanged; both
  `branch_order_basis` marks reach the VTK, the connectivity CSV's notes and the branch statistics'
  counts. The viewer's signed colour counts each vessel's generations from the bed in its own
  tree (`branch_order_generations`); the flow-against review stays on the labels. What is still
  open: `PLAN_branch_orders.md`; history in `docs/notes/vessel_masks_and_boundaries.md`.
- **Boundary nodes after hand edits** — `post_process` tags the vessels an edit made by the same
  overlap rules (`tag_edges_in_large_vessel_masks`, `tag_edges_in_small_vessel_masks`) and
  re-judges boundary nodes only at the nodes the edits touched (`graph.touched_nodes`,
  `post_processing.TOUCHED`), through `_reassign_large_vessel_boundaries` /
  `_reassign_small_vessel_boundaries`. A list is never emptied. The masks reach a Regenerate through
  `PipelineResume`, and the lists post processing leaves are on its checkpoint.
- **Downsample on import** (`io/downsample.py`) — `segmented_image_downsample` and
  `raw_image_downsample` (`none`/`2x`/`4x`/`8x`/`16x`). The segmented image is reduced after the crop,
  binarised first, by block **majority**, with blocks per axis from the voxel size
  (`axis_downsample_factors`, also the optimiser's). The record is `G.graph["downsample_on_import"]`,
  and every volume read beside the image is placed on that grid by it: vessel masks by majority,
  pericyte/cell masks by max (`mask_volume_like_graph`), the raw image by mean
  (`raw_volume_like_graph`). **The raw image must lie on the segmentation's grid**: a finer raw
  factor is read at the segmented one, a coarser one spread back (`spread_onto_grid`), and preflight
  warns either way. The skeleton clean-up's voxel counts keep their physical size
  (`skeleton_voxel_settings_on_grid`). A saved skeleton at another factor is refused.
- **Crop on import** (`io/crop.py`) — the box and every volume read beside the image are cut to it,
  and the box is kept on the graph. Which value is vessel is decided from the *whole file*
  (`io.load.mask_binarization_rule`, applied by `crop_volume(binarise=)`), never from the box. A
  file holding one value is read explicitly, with a warning: 0 and 2 (ilastik background) are
  empty, any other value is vessel (`tests/test_crop_on_import.py`).

### Graph building (`docs/notes/graph_building.md`, `low_ram.md`)

- **`graph/assemble.py`** — `build_graph_from_skeleton`; optional `step_callback(G, label)` after
  each topology step, one per label in `STEP_LABELS` (thirteen of them); with `debug` and a mask,
  the lumen-artefact report is logged after each step too. The last,
  `consolidate_lumen`, repeats until a round changes nothing (at most `lumen_cleanup_max_rounds`):
  degree-2 merging, the second of two edges through one lumen
  (`lumen_loops.remove_parallel_edges_in_lumen`: with `lumen_cleanup_rewire_pairs`, on, taken out
  by `doubled_stretches.rewire_pair`, its stretch beside the other cut out and what is left joined
  where it parts, deleted whole only when nothing is left to join; off, deleted whole as before;
  never where that cuts vessels off), loops inside one lumen, short loops, doubled stretches
  (`graph/doubled_stretches.py`: rewired, never deleted whole, bridges never touched; with
  `lumen_cleanup_guard_rejoins`, on, a rejoin makes no join that would close a loop inside one
  lumen, as the pair rewire never does: `_join_closes_loop_in_one_lumen`). Harvey turned both on
  (2026-10-26) though they failed `PLAN_clean_graph.md`'s kill criteria on Stack A (more loops round
  holes over 10 um, a few more dead ends); off is the clean-up as it was. Then dangling bridges,
  the stub prune. What only the wider
  of two vessels sees as doubled is listed, not resolved ("Stretches doubled in one lumen",
  `network_review.find_doubled_stretches`). `lumen_cleanup` builds
  what it reads from the build's own settings; `keep_apart=` takes a caller's evidence beyond the
  mask, and `along_thick_centreline=` makes the rules keep the strand on a thick vessel's
  centreline tree unless the other is a vessel of its own beside it (`_vessel_beside`).
  `build_network` runs the clean-up again after smoothing and after the thick-vessel split:
  nothing is the last step, but for the skeleton re-trace and `smooth_straight_steps` after it, and
  `post_process` runs none (Harvey, 2026-10-26). The lumen-artefact report on the graph it hands on
  is logged (a warning when it finds a pair in one lumen, a loop inside one or a tip in another
  lumen) and kept (`graph.lumen_artefact_counts` on `G.graph[graph.LUMEN_ARTEFACT_COUNTS]`, and the
  manifest's `checks`), never a reason to stop a run; the tests hold the Nerve fixture and the dense
  capillary bed to it. Rounds after the first re-judge only what changed
  (`diagnose_parallel_duplicates_in_lumen(memo=)`, `FeatureDistance(remember=)`) and must give the
  same graph as judging everything.
- **Mask-supported bridging** (`preprocessing/bridge_mask_support.py`, `bridge_require_mask_support`,
  on by default) — with the segmented mask, nothing that joins pieces of skeleton or graph
  (closing and `bridge_gaps`, bundle hub links, `connect_skeleton_components`, `graph/reconnect.py`'s
  `MaskBridges`) is drawn across background. A bridge follows a route through the mask
  (`route_through_mask`) crossing at most `bridge_max_background_gap_um` in one run, with
  `bridge_min_mask_fraction` of it in the mask, and never beside a vessel already in the same lumen
  (`MaskSupport.shadows`). The reconnects judge their turn, and the skeleton bridges their facing
  (`_SkeletonBridgeGate._turns_back`), on the path drawn, not the chord. Background is read in pieces
  that divide every axis's half spacing where a step within four times the lookups does
  (`_sample_step`), so a dropout reads exactly. A mask not the skeleton's shape raises (`check_mask_shape`). Graph bridges record `bridge_kind` and
  `bridge_background_um`. Skeleton thinned away entirely by closing is put back. The stub prunes
  judge a dead end as its whole chain to its junction and read the mask
  (`prune.prune_vascular_stubs`, `min_stub_length_radius_multiple`).
- **`graph/mask_recovery.py`** — `recover_uncovered_mask_vessels` (on by default; after the orphan
  reconnect): mask no centreline's lumen covers (`uncovered_mask_voxels`, the cross-section reach
  `CROSS_SECTION_REACH_RADII`), in pieces of at least `recovery_min_region_volume_um3`, is traced
  along the run's own skeleton and joined to the network through the mask. Never an island, never
  across background, never beside an existing vessel, never a loop inside one lumen
  (`lumen_loops.loop_inside_one_lumen`). `coverage_reach_radii=` and `two_ended=` serve
  `remove_interior_dead_ends`. Its worker processes, packed reads and indexes must leave the
  result identical, and so must the order edges come in: a voxel is judged by its 4 nearest
  samples and every sample tied with the 4th (a junction holds one per edge at one point).
  Direction-aware collapse likewise takes tied pairs and groups in node-position order.
- **`graph/facing_ends.py`** — `join_facing_dead_ends` (after mask recovery,
  `facing_dead_end_max_gap_um`, 0 off): two dead ends heading for each other within
  `FACING_MAX_TURN_DEG`, across one stretch of background only, are joined though the gap is more
  than a dropout. Background between two mask voxels that touch is no stretch (`_background`,
  which the `broken` kind reads too).
- **`graph/lumen_loops.py`** — `remove_loops_inside_one_lumen`, each round of `consolidate_lumen`
  with a mask: a loop whose antipodal chords mostly cross no more than a dropout loses its arc
  nearest the wall; a loop round tissue stays however short. **Short loops**
  (`remove_short_loops`, `remove_short_loops_under_um`, 200 µm, on): every loop that short loses
  its arc nearest the wall whatever the mask says, except round a hole wider than
  `short_loop_keep_hole_over_um` (10 µm; `loop_hole_um`). 0 leaves every short loop to the review
  list. `preprocessing/raw_evidence.py` (`RawEvidence`) ships no rule: no raw measure came near
  90 %, and most did no better than marking all one way (grids H, H2, M, M2, I, I2, and UR1/UR2
  on what mask recovery draws; `PLAN_raw_confirmation.md`).
- **`graph/skeleton_retrace.py`** — `retrace_lost_skeleton` (on; inert while
  `short_loop_keep_hole_over_um` is 0): after the last clean-up, skeleton the graph lost that would
  close a loop round a hole wider than `short_loop_keep_hole_over_um` is drawn back along its own
  skeleton, joined by splitting the nearest vessel (never a bridge), marked `retraced` /
  `retraced_join`. `judge_lost_skeleton` says read-only what it would do with each piece and why;
  what it leaves is Post processing's "Skeleton the graph does not follow" list
  (`network_review.find_lost_skeleton`, the run's skeleton layer; Draw along the skeleton adds the
  route the re-trace would draw). `scripts/graph_artefacts.py --by-place` reports the reach by
  place and why each lost piece is left.
- **`graph/smoothing.py`** — `smooth_graph_centrelines` takes the voxel staircase out of each
  centreline and **re-measures `length`**, which moves every resistance. It is *not* one of the
  `STEP_LABELS`: it runs in `build_network` before the graph is pickled, so a caller assembling a
  graph by hand gets no smoothing unless it asks. A smoothed path must stay within `max_deviation`
  of a skeleton voxel (or of the path it came from, where that is off the skeleton) and be no
  longer; each edge records `smoothed` / `relaxed` / `kept_raw` / `too_short`. A bridge is never
  merged with a vessel at a degree-2 node.
- **One reader of the mask a run** — `build_network` makes one `preprocessing.MaskSupport` and
  hands it to graph building (`mask_support=`), both clean-ups, the thick-vessel split
  (`MaskSupport.limited_to`) and the dead-end marks; a new step reading the mask there takes it
  rather than packing its own. Under `use_memmap_loading` (the low-RAM option) no step makes a
  whole-volume copy: components through `slab_labels.ForegroundLabels` and slab components,
  distances through `FeatureDistance(by_block=True)` tiles or `blockwise_edt`, unions through
  `memmap_support.MaskUnion`, scratch arrays through `new_memmap_array` (its files are deleted once
  unreferenced). Every such path gives the in-RAM result **bit for bit**
  (`tests/test_low_ram_volume_copies.py`, `test_low_ram_*.py`); coordinates standing in for
  `np.argwhere` keep its Fortran layout, since BLAS rounds by layout. Routing workers start with
  one OpenMP/BLAS thread (`reconnect._routing_environment`).

### Dead ends and open ends (`docs/notes/dead_ends_and_open_ends.md`, `PLAN_dead_ends.md`)

- **`graph/dead_ends.py`** — the one definition of what each dead end (degree-1 node) is, judged
  as its whole chain (`chain_to_junction`): `leaves_image`, `island_end`, `artefact`,
  `thick_wall` (within reach of a thick vessel's lumen, off its centreline, not joined: the wall
  join's candidates it left; in place of the three below, never of an artefact), `stops_short`,
  `broken`, `blind` (a person's mark: `set_dead_end_kind`, kept through
  reclassifying) or `unknown`. Every module asks it. `build_network` writes `dead_end_kind` on each
  dead end, and `image_extent_um` and the thick centreline tree (`record_thick_centreline`,
  `G.graph["thick_centreline"]`) on the graph, so stages without the mask read the same answer
  (`node_leaves_image`, `open_end_nodes`); `post_process` reclassifies only the touched nodes
  (`reclassify_dead_ends`). Post processing lists `thick_wall` ends apart ("Dead ends at thick
  vessels", `network_review.find_dead_ends_at_thick_walls`), each with where a join lands. No rule reached 90% on Harvey's grids, so the kinds only label and
  list, and every repair in `graph/dead_end_extension.py` stays off. `remove_pieces_without_junction`
  and `remove_interior_dead_ends` (Graph tab) are off by default, as is
  `remove_interior_dead_ends_and_merge` (`dead_ends.remove_interior_dead_ends_and_merge`: no recovery,
  and every junction the removal leaves with two vessels merged, beside a junction of four too, which the
  build's own merge, `max_degree` 4, leaves); Post processing's Dead ends list removes its listed interior
  dead ends the same way (`gui.post_processing.remove_listed_interior_dead_ends`). The fresh grids G1'-G3'
  (`scripts/dead_end_review/build_grids.py --fresh`, rules fixed in `fit_marks.FRESH_RULES`),
  marked by Harvey, confirmed no rule either. `vessels_cut_by_image_faces`: the vessels on a leaving dead end's chain,
  whose lengths are censored (decision D5): flagged in the VTK (`cut_by_image_face`) and the
  connectivity CSV, and given apart in the statistics' Dead Ends section.
- **The raw image at dead ends** (`PLAN_dead_ends_raw.md`) — `RawEvidenceEndothelial.ring_along`
  (E1: a wall ring round the chain, and whose), `inside_walls` (E2: walls enclosing a point, a
  lumen shared with another centreline), `walls_ahead` (E3: the walls running on past the tip)
  and `route_ahead` (E4: the walls followed round the vessel's turns, a tracker) measure only, a
  window at a time. Nothing reads them, not even the census or the review lists: Harvey's grids
  DR1 and DR2 gave none at 90% (the marks follow shape, not the stain), and he closed the plan
  without carrying them further (2026-10-25).
- **Flow states** — the solve writes `graph.FLOW_STATE` (`solved`, `blind_end`, `closed_end`,
  `no_boundary`) beside `FLOW_SOLVED`. `blind_end` and `closed_end` flows and drops are exactly 0:
  **call `graph.zero_flows_behind_dead_ends` after any new `set_edge_flows` on a marked graph.**
  Only `no_boundary` flows are blanked in exports (`graph.flow_is_undefined`). What is blanked is
  one list, `graph.SOLVE_DERIVED_EDGE_ATTRIBUTES`: the VTK, a perturbation's edges and blocked-vessels
  CSVs (`stages._solve_value`) and the viewer's `gui/results.SOLVED_FLOW_COLUMNS` all read it. The viewer draws no
  flow arrow at or below `visualization.flow_direction.flow_arrow_floor`.
- **Pieces cut off by an edit** — `graph.branch_order.assign_branch_orders` pops `branch_order`
  from an edge the search from the inlets does not reach.
- **`haemodynamics/open_ends.py`** — `open_end_conditions(model, G, ...)`: every model becomes
  conductances to two ghost nodes at the inlet and outlet pressure (`augment`), never added to the
  graph; `estimated` reproduces its estimate exactly. The baseline keeps its conditions on the
  graph, and **every solver path augments with them** (the solve stage, the haematocrit loop,
  `_solve_network`, `solve_sweep_point`). `scripts/open_end_sensitivity.py` compares the models.
  `open_end_directions(G)`: which open ends feed the network and which drain it, by their solved
  flow. The network analyses take them as inlets and outlets beside the designated ones
  (`statistics._route_graph._resolve_terminals`, the one place they ask), and the VTK names
  them (`boundary_role`). Flow statistics read `flow_state`, never `== 0`; with
  `statistics_flow_face_margin_um` the per-vessel flow rows leave the vessels by the faces out.

### Thick vessels (`docs/notes/thick_vessels.md`, `PLAN_thick_vessel_bridges.md`)

- **`preprocessing/thick_vessels.py`** — `use_thick_vessel_skeletonisation`: the fat region (an
  inscribed-radius gate) gets a centreline *tree* instead of Lee's medial sheet, and the thin arms
  fused to it are joined onto it (`_join_thin_arms_to_fat_ridge`: each arm aims at the tree as it
  was before any arm joined). `thick_vessel_braid_guard.py` flags braids left. The region is cached
  beside the saved skeleton, one bit a voxel, keyed on a digest of the mask and the settings that
  decide it (`thick_vessel_region_cache.py`). Under the low-RAM option it matches the in-RAM
  skeleton bit for bit, with one set of workers shared across its passes
  (`shared_volume_tasks.kept_workers`). `skeleton_thick_vessel_large_stack_tree`
  (`thick_vessel_tree.py`, off, low-RAM only) builds the tree without the per-voxel graph; it draws
  the same arms, so it does not keep a network's narrower vessels (waiting on a grid).
  `preprocessing.diagnose_centreline_dropped_by_thick_gate` measures the centreline plain Lee
  would draw that the gate drops (a census for `scripts/graph_artefacts.py --by-place`, not a run
  log line: grid P called most of it the large vessel itself).
- **`graph/thick_vessel_junctions.py`** (`build_network`'s last step; `post_process` for edited
  vessels) — Harvey's rules: a thick vessel is its centreline alone, and every vessel opening into
  it is joined by one `IS_ZERO_RESISTANCE` bridge, straight from where it leaves the thick region
  to the centreline. A bridge is never a dead end nor attached to one, nothing is ever cut off,
  and a thick vessel's own end at an image face is never dropped (`_at_image_face`).
  The centreline is the tree found again from the region; a graph centreline is on it within
  `thick_bridge_centreline_tolerance_um` (1.5 um, unfitted) or 30% of the lumen radius, for the
  split and for every clean-up keeping the strand on it (`stages.thick_bridge_centreline_tolerance_um`).
  Bridges ending within one lumen radius of each other share one node (`_share_centreline_nodes`),
  and one whose straight line would leave the segmentation keeps the way its vessel ran
  (`DRAWN_BRIDGE`). `graph/thick_vessel_bridge_shapes.py`'s `diagnose_thick_vessel_bridges` (read-only;
  logged by `build_network`, a warning for a shape the split never means to make, and in
  `scripts/graph_artefacts.py`) names each bridge's shape. Around that: gaps in the graph's thick
  centreline are drawn from the tree (`thick_vessel_fill_centreline_gaps`, on), dead ends at the
  wall are drawn on to it (`join_dead_ends_at_walls`), forks are bridged (`bridge_forks`), centreline ends are
  extended through the segmentation (`thick_vessel_extend_centreline_ends`, on, not yet checked on
  a fresh grid), and blind vessels beyond a bridge the stub prune would take go with it. A vessel
  carrying on from a thick centreline's end is bridged like any other: the taper rule that left it
  as vessel failed its fresh grid P (Harvey, 2026-10-25) and was dropped (Stack A: 12 more bridges,
  network resistance -10%); the wall join and the fork
  rule beat marking all one way there (`docs/notes/thick_vessels.md`). The clean-up still leaves an
  edge marked `THICK_TAPER` (a graph saved before) alone as it does a bridge. Bridges
  are not measured (the widest diameter at their ends, `diameter_source="bridge"`), get no branch
  order, and statistics contract them (`contract_bridges`).
- **`graph/junction_bridges.py`** (`junction_bridges`, off; Harvey's request 2026-11-04) — at every
  junction no bridge meets and no recorded thick lumen holds, each vessel under `NARROWER_THAN`
  (0.8) of the widest there is cut as far along it as the widest's radius, the stretch an
  `IS_ZERO_RESISTANCE` bridge marked `JUNCTION_BRIDGE` that keeps its vessel's mask tags. Drawn from
  the measured widths at the end of `assign_diameters`, which first puts back any an earlier run
  drew; re-judged where post processing and the network handling change junctions
  (`stages._junction_bridges_after_edit`). The branch-order search crosses one as its vessel
  (`branch_order._is_step_free_bridge`), so every order is unchanged. Not checked on a marked grid.
