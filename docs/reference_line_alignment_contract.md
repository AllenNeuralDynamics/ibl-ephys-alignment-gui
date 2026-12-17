# Reference Line Alignment Contract

This contract defines the coordinate and interaction rules for reference lines
and fits. See the [alignment workflow](architecture.md#trace-a-workflow) for
the relevant command, geometry, and renderer tests.

## Spaces

The alignment editor has three depth coordinate concepts:

- Feature space: electrophysiology feature depth, shown by the image, line, and
  probe plots.
- Raw track space: depth along the histology track before the current
  feature-to-track warp is applied.
- Warped display space: raw track positions projected through the current
  track-to-feature warp so they can be shown beside feature-space plots.

Warped display space uses feature-space depth units on screen. A user dragging
a line in a warped panel is manipulating a displayed feature-depth coordinate,
but the selected semantic target is the raw track depth obtained by inverting
the current warp at that displayed coordinate.

## Reference Line Pairs

Each correspondence point is represented by two linked display groups:

- Feature line group: one coaxial line across the feature-space plots
  (image, line, and probe).
- Warped line group: one coaxial line across the warped-space plots
  (warped annotation and perpendicular slice).

The optional line on the original annotation panel is a passive display echo
only. It mirrors the warped line group in the shared depth viewport, and it is
not a coordinate captured for fitting.

The bottom-right fit plot shows the paired fit coordinates:

- x: feature-space line depth.
- y: raw track depth selected by the warped-space display line.

This means a reference-line pair keeps two display-space line positions, while
its fit-plot dot derives a raw track coordinate from the warped-side display
position through the current inverse warp.

## Shared Depth Viewport

The feature plots, warped annotation, original annotation, perpendicular slice,
scale plot, and depth ruler share one visible depth viewport. They do not all
represent the same semantic coordinate, but their displayed y ranges pan and
zoom together so corresponding horizontal positions remain visually coaxial.

The desktop renderer must keep the actual pyqtgraph ViewBox rectangles
vertically aligned. Plot-local titles add an extra layout row to only one panel
and are therefore forbidden on these depth plots. Panel identity belongs on the
fixed bottom-axis strip configured by
`desktop/displays/depth_panel_layout.py`.

## Creation

Creating a new reference line from either a feature-space plot or a warped-space
plot must create a pair whose feature and warped display positions are initially
equal. The new pair should therefore appear coaxial across both display groups.

After creation, dragging the feature group changes only the feature coordinate
of the pair. Dragging the warped group changes only the warped display
coordinate of the pair, and updates the passive original-panel display echo.

## Fitting

Fit consumes paired display coordinates:

- `feature_positions_um`: feature-space line positions.
- `warped_positions_um`: warped display line positions.

To build the new piecewise-linear warp, the fit command converts each
`warped_positions_um` value through the previous feature-to-track warp to get a
raw track coordinate, then pairs that raw track coordinate with the matching
feature coordinate. The pairs are sorted by feature coordinate without breaking
their feature/raw-track association.

This conversion preserves the anatomical point chosen by the user as the
display warp changes. If a new fit treated a previously warped display
coordinate as a raw track depth, it could move that anatomical point even
though the user had left the lines in place.

After fit, rendering the active alignment projects the raw track coordinates of
the active alignment back into warped display space. Therefore each existing
reference pair should again appear coaxial: the feature-side line and
warped-side line for each correspondence should have the same displayed depth.

## Invariants

- New reference line pairs are coaxial in display space.
- New fit-plot dots start on the current feature-to-track warp line.
- Feature-space plots share one line position per pair.
- Warped-space plots share one line position per pair.
- Original annotation lines are passive display echoes.
- Fit-plot dots use raw track coordinates even though the stored pending line
  state uses warped display coordinates.
- Repeated fits with the same displayed correspondence pairs are idempotent:
  the active feature/track control points and the resulting warp do not change.
- Rendering from document state must distinguish warped display coordinates
  from raw track coordinates. They are not interchangeable.
- Panning or zooming any linked depth panel updates the complete shared depth
  viewport.
- Labels, titles, legends, or axes must not change one depth panel's ViewBox
  height independently of the others.
