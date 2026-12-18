# The release review and its scorer (TEMPORARY: delete with the review)

Agent reference, linked from `CLAUDE.md`. Read the section you need.

**`RELEASE_REVIEW.md`** scores every aspect of the software **out of 10**, as sixteen aspects:
graph, diameter and haemodynamic accuracy; statistics; inputs and segmentation; speed; memory;
usability; visualisation; exports; documentation and help; robustness; reproducibility; testing
and CI; packaging; and maintainability. For each one it lists the checks that hold the score
where it is, so it doubles as the list of what to do before release. **`scripts/release_review.py`**
(package `scripts/release_review/`, planned in the local `PLAN_release_review.md`, steps R1–R8) is
the scorer: it re-measures the checks a script can decide from a `git archive` of the commit
(`--quick`, the default: static facts; `--fixtures`: the committed fixtures, the edge-case suite,
the identity runs, the export read-back and the phantoms; `--full`: the reference datasets named in
the main checkout's git-ignored `release_review_datasets.yaml`), reads the testers' marks from
`scripts/release_review/human_checks.yaml`, carries every other check from its row, flags rows whose
cited evidence no longer exists, and writes `outputs/release_review/<date>_<sha>/scorecard.md` in
the main checkout. It never edits the review: copy what changed by hand. Its tests are
`tests/test_release_review_*.py`. Delete the review, the plan, the scorer and this section once the
release gate in `RELEASE_REVIEW.md` is met. First scoring: 2026-10-10 at `9c6a15a`, lowest score 3,
mean 3.8. Last full re-score: 2026-10-26 at `2ef161ad`, lowest 3 (testing), mean 4.7; with the whole
suite passing at `80891af9` the same night (`tests.4c`), lowest 4, mean 4.9.
