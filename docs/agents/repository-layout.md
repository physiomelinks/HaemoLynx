# Repository layout

Agent reference, linked from `CLAUDE.md`. Read the section you need.

## Repository layout

```
haemolynx/
├── src/haemolynx/          # Installable package (setuptools; pytest's pythonpath is src and scripts)
│   ├── geometry.py         # Polyline arc length, shared by haemodynamics and visualization
│   ├── classifier/         # HaemoLynx's own pixel classifier, trained in the panel (an alternative to ilastik)
│   ├── io/                 # Loading TIFF/H5 and everything read beside the image
│   │                       #   crop.py, downsample.py: crop / downsample on import
│   │                       #   vessel_masks.py: mask loading and validation
│   │                       #   batch_matching.py: a batch's images matched to their files by name
│   ├── preprocessing/      # Skeletonising, mask clean-up, thick vessels, low-RAM (memmap) volume helpers
│   ├── graph/              # Skeleton -> NetworkX graph
│   │                       #   assemble.py: the orchestrator (the thirteen build steps)
│   │                       #   dead_ends.py: the one definition of what each dead end is
│   │                       #   smoothing.py: centreline smoothing, rewrites `length`
│   │                       #   post_processing.py, edit.py: the panel's hand edits
│   │                       #   vessel_size_classes.py: vessels classed by width, the masks' alternative
│   ├── haemodynamics/      # Viscosity laws, resistance and flow solve, diameter measurement
│   │                       #   (FWHM, raw section, mask, endothelial), perturbations and what they run
│   │                       #   apply.py: the high-level Poiseuille application
│   │                       #   open_ends.py: the boundary condition on vessels leaving the image
│   ├── statistics/         # comprehensive.py: the orchestrator; one module per network analysis
│   │                       #   _contracted.py: the network as the statistics measure it (bridges contracted)
│   │                       #   glossary.py: every statistic's definition and unit (a new statistic needs a term)
│   ├── optimisation/       # "Optimise settings": segmentation/graph search, FWHM search, ring-fit search
│   ├── gui/                # napari plugin. Most modules are pure (settings in, layer specs out, no napari)
│   │                       #   _widget.py (the panel), log_view.py, help_view.py, canvas_illumination.py and
│   │                       #   rotation_movie.py touch Qt, only inside functions
│   │                       #   batch_run.py: a batch, no Qt; batch_run_cli.py: the one gui module allowed to print
│   │                       #   setting_tooltips.py, chrome_tooltips.py: hover text
│   │                       #   stage_help.py: one help page per tab (human-written)
│   │                       #   run_snapshot.py, stage_checkpoints.py: .haemorun save/load, re-run from a tab
│   │                       #   napari.yaml: npe2 manifest
│   ├── visualization/      # Plots, VTK export (vtk_io.py), Secomb Network.dat export (secomb_io.py)
│   │                       #   geometry.py: the one answer for an edge -> a drawable polyline
│   ├── parsers/            # The settings machinery: schema, config, cli, checks
│   ├── synthetic/          # network_source=synthetic and synthetic_surround: a network drawn to a template
│   └── pipeline/           # A package, not a module
│                           #   schema.py: every setting, declared once
│                           #   stages.py: one function per stage + run_pipeline_stages
│                           #   checks.py: preflight
│                           #   progress.py: the ordered STAGES + the progress callback
│                           #   naming.py: the one stem and folder a run's outputs carry
│                           #   provenance.py: the run manifest beside every run's outputs
│                           #   export_dictionary.py: every output's columns and units (a new column needs an entry)
│                           #   batch.py, presets.py, saved_presets.py, saved_perturbations.py, citations.py
├── examples/               # Runnable pipelines and their settings (thin: orchestration, CLI, presets)
│   ├── *_schema.py / *_config.yaml  # Settings an example adds to pipeline.schema; configs are generated
│   └── regenerate_configs.py        # Rewrites every *_config.yaml from its schema
├── docs/
│   ├── export_dictionary.md   # Generated from pipeline/export_dictionary.py
│   ├── statistics_glossary.md # Generated from statistics/glossary.py
│   ├── notes/                 # Design notes and measurement history, one file per area
│   └── agents/                # These agent references
├── tutorials/
│   ├── README.md, dev_README.md   # The user guide; tests, branch comparison, adding a setting, releasing
│   ├── pipeline_tutorial.ipynb    # Source of truth for the tutorial
│   ├── pipeline_tutorial.py       # Auto-generated from the notebook (do not edit by hand)
│   └── tutorial_plots.py, export_notebook.py
├── scripts/                # Developer tools, not part of the package
│   ├── compare_branches.py # Runs the pipeline on this branch and a reference ref and diffs the numbers (never runs in CI)
│   ├── graph_artefacts.py  # Rebuilds a run's graph step by step and measures its lumen artefacts and dead ends
│   ├── *_review/           # The marked example grids' builders and mark fitters (see Marked example grids)
│   ├── release_review.py   # The release review's scorer (TEMPORARY: see Release review)
│   ├── open_end_sensitivity.py, surround_check.py, stats_cross_check.py, secomb_comparison.py  # Comparisons against known answers and other tools
│   └── install_git_hooks.py # Installs git_hooks/: bring back local-only files a pull or checkout deleted
├── tests/                  # See docs/agents/testing.md
│   ├── conftest.py         # Shared fixtures; matplotlib Agg backend
│   └── integration/        # Full-pipeline and tutorial tests (@pytest.mark.integration)
└── tests/data/             # Small TIFF/H5 fixtures for tests and tutorial input
```
