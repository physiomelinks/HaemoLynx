# Segmentation (ilastik) and the end-to-end pipeline

Agent reference, linked from `CLAUDE.md`. Read the section you need.

## Segmentation (ilastik)

| In scope (this repo) | Out of scope (manual, upstream) |
|----------------------|----------------------------------|
| Headless ilastik inference via `io.run_ilastik_headless_segmentation` | Training / labelling in ilastik GUI |
| Wiring in `pipeline/stages.py` (`segment` for the main mask, `build_network` for the large/small vessel masks via `io.load_and_validate_vessel_masks`), driven by `use_ilastik_segmentation` and the large/small vessel ilastik flags | Choosing features, labels, or project hyperparameters |
| Loading ilastik-produced masks into the rest of the pipeline | Installing ilastik itself on the user machine |

**Three ilastik hooks** in the main pipeline (all optional):

1. **Main vessel mask** — `use_ilastik_segmentation=True` segments the run's raw image before skeletonization (`raw_image_path` and `raw_image_channel`, `ilastik_classifier_path`, `ilastik_executable`).
2. **Large arteriole/venule masks** — `use_ilastik_large_vessel_segmentation` (requires `use_large_vessel_masks=True`).
3. **Small arteriole/venule masks** — `use_ilastik_small_vessel_segmentation` (requires `use_small_vessel_masks_for_boundary_assignment=True`).

**The vessel masks are segmented from the run's raw image** (2026-10-24, Harvey;
`PLAN_batch_run.md`). Each classifier gets its own channels of it -- `ilastik_arteriole_channels`,
`ilastik_venule_channels` and the two `ilastik_small_*_channels`, counting from 0 like
`raw_image_channel` -- kept separate, or the whole file when unset.
- `io.ilastik.write_ilastik_channels` writes them, plane by plane, to
  `{ilastik_output_dir}/channels/{output stem}_input.tif` for as long as ilastik runs. It keeps
  the file's axes, its kind (ImageJ or OME) and its voxel size, and the file is deleted afterwards.
- The output's provenance record names the channels, so other channels segment again.
- Preflight checks them against the raw image (`checks.check_ilastik_vessel_mask_channels`).
- The separate input files these replace (`ilastik_unsegmented_*_image_path`) still load through
  `migrates`, warning when one was another file than the raw image.

Shared settings: `ilastik_output_dir`, `ilastik_output_suffix`. Every one of them is declared in `pipeline/schema.py`, with its prerequisites; `pipeline/checks.py` (`haemolynx.pipeline.preflight`) is what tells a user which required paths are missing before any work starts. Outputs are named `{image stem}_segmented` for the main image and `{image stem}_{large|small}_{arteriole|venule}_segmented` for the masks: the arteriole and venule classifiers are usually run on the one raw stack, and with one name the venule run overwrote the arteriole's (or, reusing existing output, read it back as its own).

**The vessel label is named, and reuse is by provenance** (2026-10-22, `PLAN_dale_review_fixes.md`
item 4, `io/ilastik.py`). Simple Segmentation numbers the labels 1 to N, so a two-label output is
`{1, 2}` whichever is the vessel; it used to be read with its minority as vessel (inside out where
vessels are the majority) and a one-class output as solid vessel. Each classifier now has its own
label setting -- `ilastik_vessel_label`, `ilastik_arteriole_vessel_label`,
`ilastik_venule_vessel_label`, `ilastik_small_arteriole_vessel_label`,
`ilastik_small_venule_vessel_label` -- a label name or number, **no default**: preflight
(`checks.check_ilastik_vessel_labels`) reads the project's `PixelClassification/LabelNames` and
refuses an unset or unknown label, listing the labels. `run_ilastik_headless_segmentation(vessel_label=)`
rewrites the output in place as 0/1 at that label (`binarise_ilastik_output`; a one-class output
raises and is left as written), so every reader of a segmented image reads it alike, and writes
`{output}.haemolynx.json` beside it: the project's SHA-256, the input's path, size and
modification time, the label, the output's size and time. `ilastik_reuse_existing_output` reuses
an output only when that record matches (`ilastik_output_is_current`); file times alone reused
outputs of a different project copied in with an older time. An output with no record (made
before this) is segmented again once. ilastik is run `--readonly` with `--output_format` from the
suffix (without it ilastik writes the project's saved format, HDF5 by default), and it names a
multipage TIFF `.tiff` whatever it is asked for, which is where the runner looks: in a folder of
its own (`io.ilastik.export_folder`), since the export is named after its input and, in the raw
image's folder, was the raw image. Checked by hand
on Windows with ilastik 1.4.1rc2 and Harvey's claudin project (2026-10-22). The generic loader
still guesses the minority for a user-supplied mask of two labels, now with a warning once per
label set (`io.load._warn_minority_guess`).

Users may also supply **pre-segmented** masks only (no ilastik call) — typical for tutorial data and many tests.

**The HaemoLynx classifier** (`haemolynx.classifier`, Harvey's request 2026-11-04) is the in-repo
alternative to ilastik, trained in the panel: each classifier row's "Train..." opens
`_widget._ClassifierTrainingWindow` (pure parts: `gui/classifier_training.py`), where painted labels
train a random forest and only the plane in view is classified (`classifier.preview.LiveClassifier`).
Its switches (`use_pixel_classifier_segmentation`, `use_pixel_classifier_{large,small}_vessel_segmentation`,
`use_pixel_classifier_{pericyte,block,cell,3d_vessel}_segmentation`; the first three and ilastik's
grey each other, saying why: `gui/form.EXCLUSIVE_SWITCHES`; the pericyte and block masks' rows are
hosted where their mask is read, the Perturbations tab or the pericyte measurements, as the shared
ilastik rows are: `form.HOSTED_CLASSIFIER_ROWS`, `hosted_classifier_host`) segment the run's raw image into
`output_dir` (`{raw stem}_segmented.tif`,
`..._{role}_{class}_segmented.tif`, `..._{pericytes,blocks,cells,vessels_3d}_segmented.tif`), reused by
their `.haemolynx.json` record; "segmented from raw" is asked through `naming.segments_raw_image` /
`graph.vessel_masks_segmented_from_raw`, never the raw switches. Every mask a run's classifiers make
is made in one pass at the start of the Segment stage (`stages.segment_with_run_classifiers`,
`classifier.segment_with_classifiers`): the image streamed in z-slabs, the classifiers' shared
features computed once and only those some tree reads, masks written compressed plane by plane. A
combined classifier (`vessels_and_classes`: Background, Capillary, Arteriole, Venule; a file saved
when Capillary was "Vessel" reads through `RENAMED_LABELS`) makes the main mask of every vessel
label and the arteriole/venule masks; one telling large from small (`vessels_and_sized_classes`)
makes each role its own (`model.role_class_masks`). Either, chosen in the main image's row or saved
there, fills the Boundaries tab's roles and turns their masks on
(`gui/classifier_training.vessel_mask_settings_for`; never while a config or run loads). The rows
a classifier makes the mask of (the segmented image, each role's arteriole/global and venule masks,
the pericyte, block, cell and 3D-vessel masks) stay in view, greyed and filled with the file it writes
(`form.CLASSIFIER_FILLED_ROWS`, `classifier_training.classifier_filled_rows`; not while a batch is
set), in a perturbation entry too, never as its override (`_widget.entry_row_in_view`). Under the low-RAM option the raw image is
read lazily (`classifier.lazy.LazyTiffChannel`: an uncompressed TIFF mapped, a compressed one decoded
a page at a time) and the window paints `classifier.sparse.SparseLabels` and classifies only the part
of the plane on screen, so nothing image-sized is held. Rules a change must keep: a voxel's features
are the whole volume's in any box (`feature_halo`), the forest votes as scikit-learn's did (float32
thresholds rounded down), the numba walk and the NumPy walk give the same labels, and a segmentation
is bit for bit the same in RAM or low-RAM, lazily or not, with any workers, slab or box size, and
whatever other classifiers share its pass (`tests/test_pixel_classifier.py`,
`test_classifier_scale.py`). A new classifier smooths its wide scales on a coarse grid
(`FeatureSpec.coarse`, `features.coarse_factors`: block means aligned to the whole image,
interpolated back), computed once per 1024-voxel tile of a slab and shared by its boxes; one saved
before records none and reads every scale on the image's grid, as it was trained. A large image
read lazily is classified on worker processes (`apply.classify_slabs(processes=)`, from
`PROCESS_MIN_VOXELS`): threads stop at about 4x. `pixel_classifier_downsample` (off) classifies on a
coarser grid (`lazy.BlockMeanVolume`) and writes the masks back at full size, recording the grid;
it hangs under the main classifier's switch and is read only while that is on, for every classifier
pass (`apply.classifier_downsample`, the one reader).
Each mask is kept a slab at a time in `{output}.slabs/` beside it, keyed by the output's own record
(`classifier/slabs.py`): a segmentation stopped part-way (Stop, a crash) is taken up at the first
plane every mask of its pass lacks, bit for bit the same, and the folder goes once the mask is
whole. `segment_with_classifiers(progress=)` hears a `SegmentProgress` (tiles, time left), which
the Segment stage's step bar (`StageProgress.fraction`) and the window's status show; the window's
Segment button stops it. Each training image keeps its intensity profile (`TrainingImage.profile`,
percentiles on its own range); an image whose profile lies over `familiar.UNFAMILIAR_DISTANCE`
(0.2, unfitted) from every one is warned of by preflight, the run log and the window, never
refused. The window imports an ilastik project's painted labels as strokes
(`classifier/ilastik_labels.py`: the image by file name, its shape checked, each label mapped by
name or the run's ilastik vessel label, else asked). Guards against an image larger than memory
(`classifier/memory.py`): without the low-RAM option the window and Segment whole image refuse to
read one whole past `OPEN_SHARE` of the memory free, and preflight refuses a classifier pass past
the machine's memory (warns past that share of the free); the lazy readers refuse any single read
past the memory free; while the window's lazily read layers are open, napari's layer update on a
3D switch is held and the view put back in 2D (napari runs its own callbacks first, and 3D reads a
whole volume). The window's layers carry the panel's `OURS` tag, so the panel never takes its image
for one dropped in.
Only training needs scikit-learn (`dev` and `napari` extras); a `.haemoclf` holds no pickle.

**One raw image per run.** The Input tab's `raw_image_path`, `raw_image_channel` and
`raw_image_stain` are the only raw image a run reads: ilastik segments it (the vessel masks'
classifiers too, by their own channels), the Diameters stage
measures from it (`measure_diameters_from_raw_image`), Check segmented image and the optimisers
compare against it, and the tissue volume falls back to it. `raw_image_stain` is `auto`,
`plasma_column` (a lumen label such as dextran) or `endothelial` (the wall, such as claudin-5). Auto
is read once, by `preprocessing/raw_stain.py`'s `read_raw_stain` in `build_network`, and recorded as
`G.graph["raw_image_stain"]` for the Diameters stage. The stain picks the diameter method: FWHM for
a plasma column, the endothelial ring fit for a wall. A raw image that is set is read whatever
else is on, so preflight treats a missing one, or a composite without `raw_image_channel`, as an
error.
**The raw image is optional**: with none entered, every setting that reads it is out of effect
whatever its switch says (`stages.raw_image_is_set`, `ilastik_segments`,
`measures_diameters_from_raw_image`), and preflight warns rather than fails. Those settings declare
`requires=("raw_image_path",)`: a `requires` entry may name a path setting (set / unset,
`parsers.schema.PREREQUISITE_GATE_KINDS`). The panel **greys** a row whose own path gate is unset
rather than hiding it (`gui/form.py`'s `hidden_by`), and a `!gate` rule holds while the gate is out
of effect (`form.unmet_chain`, `Schema._prerequisite_in_effect`). The settings it replaced still
load, through `Setting.migrates` / `Schema.upgrade`. History: `docs/notes/inputs.md`.

---

## End-to-end pipeline (conceptual)

0. **Segmentation (optional)** — ilastik headless on raw TIFF/H5 → binary mask; or skip if input is already segmented  
1. **Load & skeletonize** — `io.load_and_skeletonize_3d_tif` / `_h5`; `preprocessing.preprocess_skeleton_for_graph`  
2. **Vessel masks (optional)** — `io.load_and_validate_vessel_masks` (large/small arteriole/venule; from disk or ilastik)  
3. **Graph build** — `graph.build_graph_from_skeleton` (thirteen topology steps in `graph/assemble.py`), then `graph.smooth_graph_centrelines`  
4. **Boundary & branch order** — manual volume/coordinates or mask-based assignment; `graph.assign_vessel_branch_orders` / hierarchical orders  
5. **Haemodynamics** — `haemodynamics.apply_poiseuille_haemodynamics`, conductance matrix, two-point resistance, flow solve (optionally iterating a distributed haematocrit, `haematocrit_model="distributed_iterative"`), with the boundary condition `open_end_model` puts on vessels leaving the image (`haemodynamics/open_ends.py`)  
6. **Post processing (hand edits)** — on the *solved* network: `post_process` brings vessels edited by hand in the panel (`graph/post_processing.py`) in line with the rest: lengths, mask tags and the boundary nodes they give where the edits touched, branch orders over the whole network, the kinds of the dead ends the edits left, diameters of the edited vessels only (by the run's own methods), zero-resistance bridges into thick vessels. It also records how each drawn vessel sits in the segmentation (`graph.record_drawn_vessel_support`: `drawn_mask_fraction`, `drawn_background_run_um`, `drawn_beside_vessel`), a diagnostic only: Harvey draws vessels where the segmentation is missing, so nothing is refused. Bridges made or taken away by hand (Add bridge / Remove bridge, the Bridging vessels list) carry `graph.BRIDGE_SET_BY_HAND`, which no later regenerate's thick split or junction bridges undo. Then `solve_post_processed` reruns the haemodynamics on the edited network. A no-op on an unedited network, which is not solved again. With `mid_run_postprocessing` on, a panel run pauses before it (`run_pipeline_stages(stop_after="solve")`) and Continue resumes at it. Details: `docs/notes/pipeline_and_post_processing.md`.  
7. **Perturbations (optional)** — `run_perturbations` re-solves copies of the solved network, once per configured entry in `perturbations` (see `haemodynamics/perturbations.py`)  
8. **Export & stats** — `visualization.graph_to_vtk`, the tissue volume from the raw image (`measure_tissue_volume`, optional), `statistics.compute_comprehensive_vessel_statistics` (with the selected network analyses), vascular communities

`pipeline/stages.py` runs these as ten stage functions: `segment`, `skeletonise`, `build_network`,
`assign_boundaries`, `assign_diameters`, `build_haemodynamic_model`, `solve`, `post_process`,
`run_perturbations`, `export_results`. The vessel masks (step 2) are loaded at the start of `build_network`, and the
statistics, network analyses and communities (step 8) all run inside `export_results`.

**A synthetic network instead of an image** (`network_source=synthetic`, `PLAN_synthetic_network.md`):
the Input tab's `Input` choice draws a network matched to a previous image run's `.haemorun`
(`synthetic_template_path`; `synthetic_template_source`: its saved statistics report, or
distributions off its graph). `segment` reads and checks the template (`synthetic.load_template`; a
template missing a needed statistic is refused, naming the `statistics_*` toggle), `skeletonise`
returns an empty `SkeletonisedVolume(synthetic=True)`, `build_network` draws the graph
(`synthetic.generate_network`), `assign_boundaries` takes the roles the generator marked, the drawn
widths are kept (`diameter_source="synthetic"`) on the template's diameter basis (each edge's
`diameter_basis` is `NetworkTemplate.diameter_basis`, the one most of the template's vessels were
read on; the panel sets `segmentation_source` to it when the template is picked, never on a config
or run load (`gui/template_basis.py`), and preflight warns when they differ), and everything from Diameters on runs
as for an image. Every image-only Input row requires `network_source=segmented_image`, every mask switch reads
as off, `raw_image_is_set` is False, and every output is named `{template stem}_synthetic`
(`pipeline/naming.py`'s `run_stem`, the one answer). Export writes `{stem}_template_comparison.csv`
and a `synthetic_comparison` report section. A synthetic run's `.haemorun` is refused as a template.
`network_source=synthetic_surround` draws that network *round* the template run's own instead
(`synthetic.surround_network`, `PLAN_synthetic_surround.md`; `graph.network_surrounds_image` is the
one test, and `network_is_synthetic` answers yes for both): the run's graph (`surround.load_image_run`)
in the middle of a box `synthetic_scale` (above 1) times its own, joined at its open ends, its
vessels keeping the run's widths (`diameter_source="image_run"`) and labels (`image_branch_order`;
branch orders run over the whole network). Outputs are named `{template stem}_surrounded`, carry
`network_part`, and add `{stem}_image_flows.csv`; preflight: `check_synthetic_surround`. Round the
image the template's layout is mirrored across its faces, not stretched over the box
(`Organisation.mirrored_to`, applied by `generate.drawn_template` wherever a hole is given: D6).
Preflight plans the shell's bed with the generator's own arithmetic (`generate.planned_bed`,
`surround.planned_surround_bed`): no bed vertex refuses the run, fewer than one per join warns. A
connector from an image vessel's tip to its face keeps the vessel's mask tags
(`surround.CONNECTOR_KEEPS`), or the large tier stops at it.

The production-style entry point is `examples/resistance_network_pipeline.py` (`image_to_model_pipeline`). The tutorial (`tutorials/pipeline_tutorial.ipynb`) documents segmentation as a prerequisite stage and runs on pre-segmented fixture data by default.
