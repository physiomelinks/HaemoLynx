# Where to put tests, and CI

Agent reference, linked from `CLAUDE.md`. Read the section you need.

### Where to put tests

Most modules have a test file named after them (`gui/run_snapshot.py` → `tests/test_gui_run_snapshot.py`,
`haemodynamics/capillary_block.py` → `tests/test_capillary_block.py`); check for one before adding a new file.
Fixture modules sit in `tests/` beside the tests: `dead_end_fixtures.py`, `lumen_artefact_fixtures.py`,
`vessel_class_fixtures.py`, `synthetic_fixtures.py`, `dense_capillary_fixtures.py`, `endothelial_fixtures.py`,
`hover_text_scan.py`. Add a case to the matching one rather than building a new fixture.

Tests the naming rule does not find:

- **Equality tests.** Low-RAM, lazy, multi-worker and resumed paths must equal the plain path bit for bit.
  They live in `test_low_ram_*.py`, `test_memmap_*.py`, `test_pixel_classifier.py`, `test_classifier_scale.py`,
  `test_classifier_resume.py` and `test_exact_betweenness.py` (parallel `==` networkx); a trial's skeleton and
  graph `==` the run's in `test_optimisation_search.py`.
- **One module, several files.** `classifier/` is `test_pixel_classifier.py` plus `test_classifier_*.py`;
  `io/` masks are `test_load_and_validate_vessel_masks.py`, `test_global_vessel_masks.py`,
  `test_vessel_mask_split.py`, `test_vessel_mask_discovery.py`, `test_ilastik_vessel_mask_channels.py`;
  the preprocessing thick-vessel steps are `test_thick_vessel_*.py`; synthetic networks are
  `test_synthetic_*.py`, `test_surround_check.py` and `test_pipeline_naming.py`.
- **Named for a behaviour.** Graph clean-up: `test_lumen_loops.py`, `test_doubled_stretches.py`,
  `test_parallel_duplicates.py`, `test_consolidate_lumen.py`, `test_facing_ends.py`, `test_mask_recovery.py`.
  Perturbations: `test_perturbations.py`, `test_perturbation_stage.py`, `test_perturbation_outputs.py`,
  `test_*_sweep.py`, `test_capillary_*.py`, `test_arteriole_scaling.py`. Statistics: `test_network_analyses.py`,
  `test_capillary_paths.py`, `test_batch_comparison.py` (hand-computed values). Pipeline: `test_*_stage.py`,
  `test_pipeline_*.py`, `test_batch_settings.py`, `test_saved_presets.py`, `test_saved_perturbations.py`.
- **Generated pages.** `test_export_dictionary.py` and `test_statistics_glossary.py` fail while
  `docs/export_dictionary.md` or `docs/statistics_glossary.md` is out of date, and check every output column
  and statistic has an entry.
- **Settings.** `test_pipeline_schema_api.py` reads every stage function's settings; `test_prefixed_settings.py`
  checks every `fwhm_`, `skeleton_` and `segmentation_cleanup_` setting is a parameter of its function or read
  by name; `test_example_configs.py` checks the generated configs.
- **GUI.** `test_gui_<module>.py` for the pure modules. `test_gui_*_widget.py`, `test_gui_widget.py` and
  `test_gui_view_panel.py` build the real panel (marker `gui`, offscreen). `test_gui_tooltips.py` holds every
  setting's hover text to one voice (35 words at most, no setting names, code or history);
  `test_gui_hover_text_widget.py` scans the built panel and its windows for a control with none
  (`tests/hover_text_scan.py`, shared with the Batch run window's scan).
- **Public API and packaging.** `test_public_api.py` star-imports every subpackage's `__all__`;
  `test_installed_package.py`, `test_packaging_metadata.py` and `test_napari_manifest.py` cover the wheel.
- **Integration.** `tests/integration/` holds the full-pipeline and tutorial tests.
- **Tutorial notebook.** Edit `tutorials/pipeline_tutorial.ipynb` only; `tests/integration/test_pipeline_tutorial.py`
  exports it to `pipeline_tutorial.py`, then runs it.

### CI

GitHub Actions (`.github/workflows/pytest-pr.yml`) runs on pull requests, on pushes to `main` and
`Devel_GUI_improvements_HD`, and weekly (Mondays). A newer push to a branch or pull request cancels
the run still going for an older commit (`concurrency`), so only the newest commit is reported; a
push never cancels the weekly run. Seven jobs:

- **`lint`** — `ruff check .`, rules `F` and `E9` only (`[tool.ruff]` in `pyproject.toml`). There is
  no formatter: `ruff format` would rewrite most of the codebase, which is Harvey's decision.
  `tutorials/pipeline_tutorial.py` and the notebook are excluded; `__init__.py` re-exports are
  exempt from `F401`.
- **`pytest`** — `pip install -e .[dev]` and `pytest` across a Python 3.10 / 3.11 / 3.12 matrix
  (`fail-fast: false`, so one version failing still reports the others). The 3.11 run measures
  line coverage of `src/haemolynx` without `gui/` (`[tool.coverage]`, no threshold) into the job
  summary and a `coverage-xml` artifact.
- **`windows`** — `windows-latest`, Python 3.11, `pytest -m "not slow and not gui" -n auto`.
- **`release-review`** (temporary, with the release review) — `scripts/release_review.py --tree .`:
  the review's quick tier on the checkout, its score table in the job summary; `continue-on-error`,
  so it reports and never fails the run.
- **`installed-package`** — builds the wheel, installs it into an empty environment and runs
  `tests/installed_package_smoke.py` from outside the repository, then `tests/test_installed_package.py`.
- **`dependency-floors`** — the suite against the oldest supported versions (`constraints-floor.txt`).
- **`napari-gui`** — Python 3.11 with the `napari` extra and `pytest-qt`: `npe2 validate HaemoLynx`,
  then `xvfb-run -a pytest -m gui`.

The slow and GUI tests, and macOS, are not covered on Windows. Locally, `pytest-xdist` is in `dev`:
`pytest -m "not slow and not gui" -n 10` runs the fast suite in parallel; mind the RAM, each worker holds its own volumes.
