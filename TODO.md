# Open Work

This file contains unresolved correctness and product work only. Implemented
architecture belongs in `docs/architecture.md`; completed work is available in
Git history and should not accumulate here.

## Selection Guidance

Selection-driven loading intentionally leaves the probe selector blank after a
recording is chosen. Make the required sequence clear without presenting an
error state:

- highlight the session selector while no recording is selected;
- after recording selection, highlight the probe/stream selector;
- after stream activation, highlight the shank selector only when an explicit
  shank choice is still required;
- use placeholder text such as `Select session` and `Select stream` plus a
  blue/amber focus treatment; reserve red for invalid or failed states;
- derive this desktop presentation state from app selection/load read models,
  not from load-command logic.

Acceptance: the next required selection is obvious after mouse-root load, and
guidance clears when work starts or the target is already loaded.

## Alignment Extrapolation Scale

Allow users to set a default feature-to-track scale for unconstrained portions
of a shank warp.

Semantics:

- treat the value as an extrapolation prior, not a synthetic correspondence;
- store it per `AlignmentKey` so multi-shank probes may diverge;
- keep a global last-used value that seeds newly created alignment states only;
- with no correspondences, anchor the warp at the probe tip:
  `track = tip_track + scale * (feature - tip_feature)`;
- with correspondences, use the prior only outside the constrained span,
  anchored to the nearest real point;
- when Linear fit is enabled, linear-fit extrapolation takes precedence and
  the control is disabled;
- repeated fitting with unchanged points and scale must be idempotent;
- autosave and full save must reproduce the same materialized warp.

UI proposal: place an `Extrapolation scale` numeric control beside Linear fit,
defaulting to `1.0`. Changing it updates the active shank and the seed for
future states, but not already visited states.

Tests must cover zero, one, and multiple correspondences; linear-fit priority;
idempotence; autosave restore; and propagation to new versus existing keys.

## CCF Export Hardening

Current behavior detects the image-to-template input frame from a transform
sidecar when available, defaults to pipeline geometry when absent, batches
transforms, and preserves anatomical/alignment output when CCF export fails.

Remaining work:

- validate final CCF coordinates against the actual fixed-grid header of
  `template_to_ccf_warp`, and include its observed bounding box in warnings;
- improve absent-sidecar frame detection using affine/header domain overlap
  against SPIM-native and pipeline candidates;
- record the selected transform input frame and decision reason in output
  metadata for auditability;
- run real-asset acceptance checks for a standard SmartSPIM pipeline mouse and
  a `registration_override` mouse.

Acceptance: frame/origin mistakes are diagnosed from real transform geometry,
the chosen frame is auditable, and user alignment/anatomical output remains
available even when CCF output is unsafe.

## Firing-Rate Spike-Sorting Support

The firing-rate image cannot yet distinguish no spikes from channels/chunks
that were never spike sorted. Recorded channel geometry and observed unit depth
are both invalid proxies.

Remaining work:

- determine whether preprocessing already emits sorted-channel support for each
  Open Ephys chunk;
- if absent, extend the producer/datapackage contract with a chunk-aware support
  sidecar containing stable channel identity (`row`, `raw_ind`, `contact_id`,
  and shank where available);
- consume that metadata in the FR payload's no-data mask;
- keep the fallback conservative when support cannot be proven.

Acceptance: unsupported chunk/channel depths are visibly distinct; sorted
channels with zero accepted units remain supported; and an unsorted recording
is distinguishable from a sorted recording with low firing rate.

## Offline Channel Prediction

Use IBL’s offline channel prediction to exercise the
[application extension boundary](docs/architecture.md#integrating-a-data-source-or-feature).
Load a versioned feature table from the datapackage, join its rows to recorded
contacts and shanks, and run prediction as a background job.

Acceptance: prediction runs without Alyx credentials. The user can inspect a
proposed fit before accepting it. An accepted fit supports the same undo,
save, and recovery workflow as a manual fit.

## Contributed ephys plots

Let an external Python package contribute a `PlotSpec` for an existing panel
type. Give builders a documented view of the selected shank's data and
geometry. The application supplies the menu entry, cache, and renderer.

Acceptance: an example package adds a line plot of the fraction of units
labeled good by depth. Its builder can be tested without Qt. The plot is
available when unit labels and depths are present, and a builder failure
leaves the built-in plots usable.

## Data source adapters

Use IBL’s local session YAML to test a second input source alongside the
[datapackage](docs/input_datapackage_contract.md). Resolve paths and normalize
recording and collection identities, channel geometry, and histology tracks
at the input boundary.

Acceptance: the same local recording opened through either source yields the
same shank selection and channel identity. Fitting, save, and recovery use
the shared application workflow. Use this integration to define the adapter
contract before adding an online source.

## Contributed unit filters

Let labs supply a function that takes the unit metrics table and returns a
mask over units. Use the same mask across plots that depend on unit selection.

Acceptance: an example filter applies a lab QC rule consistently across
plots. Switching filters refreshes affected cached payloads. A recording
with missing metrics keeps its built-in plots usable.

## Headless workflow acceptance test

Add a small input fixture that exercises loading, fitting, saving, and
recovery through [the application interface](docs/architecture.md#application-boundary).

Acceptance: the workflow runs without Qt and checks shank identity, the
committed fit, the saved channel locations, and the recovered alignment.
Use the same expectations to evaluate alternate data sources and frontends.

## Output destination adapters

Define a publishing interface when integrating Alyx. Use Alyx and the
existing DocDB workflow to identify the shared contract. Each destination
owns authentication and any destination-specific QC requirements.

Acceptance: the complete local alignment package is available before
publication. If publishing fails, the user can retry from that package
without fitting or saving the alignment again.

## Performance Follow-Up

- Profile full save on real 20+ probe/session packages. Improve progress detail
  only where users cannot identify the slow phase.
- Revisit speculative preload ordering only if timing traces show that
  same-session-next-probe is a poor predictor.
- Consider visible histology-warmup status only if users mistake joined cold
  loads for hangs.

## Developer Infrastructure

- Decide whether `ruff format --check` and static typing should become gates in
  dedicated cleanup slices. They currently have known debt and are not part of
  CI.

## Load error popups

- Non-exceptional problems loading and saving often have informative messages
  logged to the terminal, e.g. when a required data folder is not present
- These routine issues should be presented to the user with a dialog in the GUI,
  instead of only being discoverable 'outside' the GUI in the terminal that
  launched it.
- The log should be developer-facing, and guidance to the user should be
  surfaced in the GUI itself
