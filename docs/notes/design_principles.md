# Design principles

Harvey's principles for HaemoLynx, from his message relayed by Finbar on 2026-12-19. They say why
the pipeline is built as it is. Weigh any change, review or proposal against them, and each area's
notes against the principle it serves.

## 1. Rubbish in, rubbish out: the segmentation must be near perfect

A rough segmentation can be corrected only so far, and months of testing found no way past that
limit. So the segmentation is where quality is won, and it must be quick to correct. That is why
segmentation and classification are built into the software (`haemolynx.classifier`, the training
window; ilastik headless): a user fixes a poor mask at its source rather than asking the graph
stages to make up for it.

For testing and review: judge a result against the segmentation it was given. A network broken
into pieces by a broken mask is the mask's fault first (`inputs.md`).

## 2. Skeletonisation has known faults, and each has a remedy

Lee thinning is best for small vessels but always braids large ones (knots of spurious loops).

- **Large vessels**
  - Braiding: a second skeletonisation, for vessels above a size threshold, draws one centreline
    tree instead (`preprocessing/thick_vessels.py`, `thick_vessel_braid_guard.py`;
    `thick_vessels.md`).
  - A large vessel's width would count as part of the length of the vessels leaving it, so that
    stretch is a negligible-resistance bridge, left out of branch-order assignment
    (`graph/thick_vessel_junctions.py`, `IS_ZERO_RESISTANCE`).
- **Small vessels**
  1. Spurious loops: removed by the checks for loops inside one lumen (`graph/lumen_loops.py`;
     `graph_building.md`).
  2. Close vessels merged artificially: prevented by several guards (mask-supported bridging,
     `MaskSupport.shadows`, the parallel-duplicate and doubled-stretch rules).
  3. Interior dead ends (dead ends inside the tissue, not at an image face): caused by gaps in the
     segmentation and by guards elsewhere that are too strict and stop a vessel forming. Partly
     resolved by bridging the gap between two dead ends that lie close together and end at similar
     angles (`graph/facing_ends.py`; `dead_ends_and_open_ends.md`).

There are other such faults; these are the most troublesome. None may be fully solvable on every
dataset (they were on the tested ones), so **every common fault is searchable in the Post
processing tab** (`graph/network_review.py`, `gui/post_processing.py`), where a user finds and
fixes it by hand, which matters most in a large dataset (`pipeline_and_post_processing.md`).

## 3. Correct at the graph step, not the skeletonisation step

Skeletonisation uses fixed algorithms, so there is only so much to adjust there (small-object
removal, the thick-vessel alternative). The graph is where corrections are easier, so a new
correction belongs in graph building or post processing (`graph_building.md`).

## 4. Everything is visible and obvious to the user

Every parameter can be seen in the canvas or through Post processing, so that a biologist can
diagnose and fix a problem cleanly (`gui.md`). A new measure, rule or fault class needs a way to
show it.

## 5. Keep the panel lean; modular for advanced users

Settings that seldom need changing are nested and hidden (`advanced=True`, the Advanced buttons of
`gui/layout.py`) to cut bloat. Most users will run the software from the panel to make the simple
models it handles, so the GUI is built for them, with modularity (the stage functions, the
examples, the settings files) for advanced users.
