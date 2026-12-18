# Marked example grids

Agent reference, linked from `CLAUDE.md`. Read the section you need.

## Marked example grids (required where relevant)

When a rule has to decide what a structure *is* (a vessel loop or a Lee ring, a sprout or a
spur, one lumen or two touching vessels, a real dead end or a broken vessel), or where a threshold
for such a call should sit, do not choose the measure or the threshold by assumption. Calibrate it
against the user's own judgement:

1. **Show a grid of about 30 numbered examples** (IDs 1, 2, 3 …) from the user's real data, and
   send it to them as an image. The user replies with a mark per ID (for example `1 F, 2 C …`).
2. **Draw what the code sees.** For graph-building rules that is the segmentation mask, not the
   raw image. Show each case in its own plane, with the element being judged highlighted, the
   nearby centrelines, a scale bar, and its voxel position so it can be checked in napari.
3. **Spread the examples across the candidate measure, then shuffle them**, so an ID gives away
   nothing about the answer. Put the question, and what each mark means, in the image header
   (e.g. CORRECT = keep, FALSE = remove).
4. **Keep a key** next to the image under `outputs/<topic>_review/` (git-ignored): a CSV mapping
   each ID to every candidate measure, its position and its graph elements. Leave the measures
   off the image itself.
5. **Fit the rule to the marks and report it honestly**: how many examples it gets right,
   compared with marking everything one way, and which IDs it still gets wrong. If the marks
   contradict the measure you assumed, say so and change the measure, not the marks.
6. **Before relying on a rule, check it on a fresh grid** it was not fitted on. Turn each kind of
   case the marks revealed into a synthetic fixture, so the tests pin it.

The first grid was the Stack A loop review (`outputs/loop_review/`, 2026-10-08). Hole size, the
measure assumed, did not separate the user's marks. Whether a gap lies inside the loop and the
loop runs through the mask did.
