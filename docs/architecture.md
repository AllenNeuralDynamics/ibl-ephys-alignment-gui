# Ephys Alignment GUI Architecture

The GUI aligns electrophysiology features to traced histology tracks and saves
channel locations and alignment history. This guide describes the design on
`main`. See [Contributing](../CONTRIBUTING.md) for setup and checks.

## Why the boundaries exist

The document owns edits by shank, so a probe switch or cache eviction can
discard display data safely. Autosave checkpoints the document, and full
save can export inactive alignments from lightweight channel geometry.

A datapackage can open on a desktop or in Code Ocean. Input normalization
resolves asset locations and channel identities before they enter alignment
logic, so storage layout and producer conventions stay at the input boundary.

Background jobs keep recording loads and coordinate transforms off the GUI
thread. The desktop owns the workers, and the application uses request
identity to reject results for stale selections.

## System Overview

```text
launch_gui.py
    |
    v
desktop shell, views, displays, coordinators, presenters, workers
    |                       Qt / pyqtgraph boundary
    v
AlignmentApp {commands, queries, events}
    |
    +--> application command handlers --> controller --> document/core
    |               |                    --> runtime / IO / services
    |               +--> typed events
    |
    +--> application queries -----------> document / runtime / services
    |
    +--> EventBus ----------------------> desktop presenters/coordinators

AlignmentWorkspace composes the Qt-free objects behind AlignmentApp.
```

Only `desktop/` and the process entry point may depend on Qt or pyqtgraph.
`application/`, `core/`, `runtime/`, `io/`, `services/`, `geometry/`, and
`plotting/` must remain toolkit-free. Plotting payloads are plain arrays and
values; concrete plot items belong to desktop displays.

## Trace a workflow

Start at [AlignmentApp](../src/ephys_alignment_gui/application/app.py) for the
frontend interface and [AlignmentWorkspace](../src/ephys_alignment_gui/application/workspace.py)
for how its dependencies are wired. Follow the workflow relevant to the change.

| Workflow | Where to read the code | Where to verify the behavior |
| --- | --- | --- |
| Open a datapackage and select a recording, probe, or shank | [Metadata selection](../src/ephys_alignment_gui/application/commands/metadata_selection.py), [data context](../src/ephys_alignment_gui/io/alignment_data_context.py), [load commands](../src/ephys_alignment_gui/application/commands/load_data.py) | [Datapackage loader tests](../tests/io/test_datapackage_loader.py), [application workflow tests](../tests/application/test_app.py) |
| Fit reference lines and update the display | [Edit commands](../src/ephys_alignment_gui/application/commands/alignment_edit.py), [controller](../src/ephys_alignment_gui/core/controller.py), [alignment geometry](../src/ephys_alignment_gui/geometry/ephys_alignment.py) | [Controller tests](../tests/core/test_controller.py), [reference-line display tests](../tests/desktop/displays/test_reference_line_layer.py) |
| Save every available alignment and recover interrupted work | [Persistence commands](../src/ephys_alignment_gui/application/commands/alignment_persistence.py), [save input factory](../src/ephys_alignment_gui/application/alignment_save_input_factory.py), [autosave commands](../src/ephys_alignment_gui/application/commands/autosave.py) | [Save input tests](../tests/application/test_alignment_save_input_factory.py), [autosave tests](../tests/application/test_autosave_checkpoint.py), [save worker tests](../tests/desktop/workers/test_alignment_save_runner.py) |

## Package Responsibilities

| Package | Responsibility |
|---|---|
| `application/` | Frontend port, use-case commands, rendering queries, save input preparation, and workspace composition |
| `core/` | Editable document, alignment state/history, controller transitions, workflow results/policy, display settings, events, and snapshots |
| `runtime/` | Disposable loaded-stream, shank, histology-load, and slice-cache state |
| `io/` | Input datapackage validation and normalization, stream loaders, load jobs, input snapshots, and DocDB adapters |
| `services/` | Qt-free ephys/histology/slice operations, alignment math orchestration, persistence, output packaging, and CCF transforms |
| `geometry/` | Atlas, channel, probe-track, perpendicular-slice, and warp geometry |
| `plotting/` | Declarative plot registry, menu state, payload builders/caches, and channel-layout logic; no widgets |
| `desktop/` | Qt shell, concrete views/displays, action coordinators, render presenters, worker runners, dialogs, and teardown |

## Construction And Lifetime Ownership

`launch_gui.py` creates `QApplication` and `MainWindow`. The window owns its
widget tree and close handling and retains two Python objects.
`AlignmentWorkspace` builds the application and exposes `AlignmentApp`.
`DesktopWorkbench` builds the desktop coordinators, presenters, workers, and
event subscriptions. Workbench ports adapt shell handles and shared Qt
services for those desktop components.

Qt parentage governs widget lifetimes. The window and workbench retain their
Python-owned dependencies for as long as the desktop uses them.

## State Ownership

### AlignmentDocument

`AlignmentDocument` owns selection, output paths, and editable state per
shank. That state includes pending reference lines, active and previous
alignments, edit history, and save revisions. Autosave and full save take
their scope from the document.

`AlignmentKey = (recording_id, ephys_collection, shank_idx)` identifies one
alignment unit. `shank_idx` is zero-based internally. Display names and probe
IDs are not stable substitutes for this key.

### AlignmentDataContext

`AlignmentDataContext` owns the resolved `MouseRoot`, immutable
`InputDatasetSnapshot`, and selected `ProbeInfo`. Probe selection, preload,
and save preflight share channel tables keyed by recording and ephys
collection. Those tables survive stream eviction and clear when the input
dataset changes.

### Runtime State

`SessionRuntime` caches stream arrays, shank views, and plot payloads. Its LRU
limit comes from `EPHYS_ALIGNMENT_MAX_CACHED_STREAMS` and defaults to three
streams. Eviction clears a stream’s derived caches. Histology is shared
across streams within a mouse root.

### Desktop View State

Desktop views own the widgets, axes, popups, and reference-line handles.
Commands update frontend-independent choices such as the unit filter and
annotation source in core display state.

## Application Boundary

`AlignmentWorkspace` assembles the toolkit-free application. Frontends use
its `AlignmentApp` interface.

```python
app.commands  # mutate or sequence a use case
app.queries  # return plain rendering/read-model data
app.events  # typed semantic event bus
app.foreground_operations  # coordinate overlapping foreground workflows
```

The workbench receives `workspace.app`. It redraws from queries after events
and leaves alignment state in the document.

### Commands

Commands under `application/commands/` sequence user actions, including
loading, fitting, and saving. They coordinate IO and caches, call the
controller for document edits, and publish outcomes.

### Controller

`AlignmentController` validates and applies document transitions. It
delegates alignment calculations to domain services.

### Queries

Queries answer what the frontend should render. They return plain dataclasses,
arrays, mappings, and scalar values. They may materialize explicitly named
runtime caches, such as a plot payload or slice, but they must not alter
document edit history or persist files.

### Events

Events report outcomes such as an alignment edit or a completed load.
Presenters use those outcomes to refresh the affected views.

### A browser frontend can reuse the Python application

`AlignmentApp` runs in-process. A web server could own one workspace per
editing session, dispatch commands, run jobs, and send query data and events
to the browser. Python would still resolve assets, fit alignments, and write
output. The browser would own rendering and interaction, including the linked
viewport and [reference-line contract](reference_line_alignment_contract.md).
Running the engine in the browser itself would also require porting native
dependencies, file access, and transforms.

Use the [workflow map](#trace-a-workflow) to trace a shank from load through
fit, save, and recovery when evaluating a new frontend.

## Desktop Boundary

The desktop package is organized by role:

- `shell/` constructs the window, menus, handles, and top-level lifecycle;
- `workbench/` composes the desktop feature objects and exposes a narrow shell
  facade;
- `coordinators/` translate widget actions and dialogs into app commands;
- `presenters/` translate app events and query DTOs into render operations;
- `views/` own widgets and user-facing dialog/view behavior;
- `displays/` own pyqtgraph items and panel rendering;
- `workers/` adapt Qt-free jobs to QThread lifecycles;
- `actions/` contain focused desktop interaction helpers.

Dock panels follow the same split. The shell creates the widgets, a view
wraps them, and a presenter fills them from queries in `render_docks`.

## Selection And Load Lifecycle

1. Selecting a mouse root validates `datapackage.json`, builds the normalized
   input snapshot, clears state belonging to a different root, and starts a
   mouse-scoped histology warmup.
2. The user selects a recording session. Probe selection remains blank so a
   cold load is not spent on an unwanted default stream.
3. Selecting a probe loads its lightweight channel table and automatically
   activates or loads shank zero. Selecting another shank activates that shank.
4. `SessionRuntime.plan_load_data()` resolves the request as already active,
   cached, or requiring fresh IO.
5. A fresh load runs as a Qt-free `LoadDataJob` through a desktop QThread
   runner. Result publication and activation return to the GUI thread.

The desktop can preload the next probe and warm plot caches. Foreground loads
reuse matching preload and histology work. Load IDs and mouse-root identity
guard result publication. Changing the mouse root cancels outstanding load
work and clears its caches.

## Threading And Shutdown

Qt-free jobs take typed requests and report results, progress, and
cancellation. Desktop runners deliver results on the GUI thread and retain
each `QThread` until it stops. Cancellation is cooperative and may wait for
native IO. Shutdown requests cancellation and keeps the event loop alive
until runners can finish cleanup.

The frontend acquires a `ForegroundOperationGate` lease for selection changes,
autosave recovery, alignment import, full save, and output changes. Async
workflows hold the lease through result publication and GUI cleanup.
Conflicts report the active operation. Shutdown closes the gate to new work.
Preloads and warmups use their own cancellation and stale-result rules so
they can overlap compatible foreground work.

The `BusyStateManager` owns desktop widget, cursor, and status state.
Coordinators acquire busy leases through `DesktopBusyPorts`. A widget stays
disabled until its last disabling lease ends, even when jobs finish out of
order. Presentation changes run on the GUI thread.

The save worker runs ANTs transforms in a subprocess by default so it can
terminate a transform on cancellation. Setting
`EPHYS_ALIGNMENT_ANTS_POINTS_SUBPROCESS=0` runs transforms in-process and
removes mid-transform cancellation.

## Plotting And Depth Displays

Ephys plots are declared as `PlotSpec` values in `plotting/registry.py`.
Builders produce plain payloads and the registry derives menu entries. Dynamic
availability checks should inspect required inputs cheaply; opening a menu must
not compute every candidate plot.

Plot payload caches belong to each stream/shank runtime and are additionally
keyed where display choices, such as unit filtering, change the payload. Cache
eviction follows stream-runtime eviction. Desktop displays convert payloads
into pyqtgraph items and own their teardown.

Depth plots use physical channel depth, including for split-bank and
irregular channel maps.

The image, line, probe, warped annotation, original annotation, scale, ruler,
and perpendicular-slice plots share one depth viewport. Their actual ViewBox
areas must remain vertically coaxial. Plot-local `PlotItem` titles add a layout
row and must not be used on these panels. Use the fixed bottom-axis strip labels
from `desktop/displays/depth_panel_layout.py`; tests there protect this
constraint.

## Alignment Semantics

The [reference-line contract](reference_line_alignment_contract.md) defines
feature depth, raw track depth, and warped display depth. The document stores
pending coordinates and committed alignments. The warp math lives in
`geometry/ephys_alignment.py`.

## Save, Autosave, And Recovery

### Output Package

Choosing an output root creates one mouse-level annotation package:

```text
<output-root>/ibl_annotations_<mouse-id>_<timestamp>/
    datapackage.json
    autosave/alignment_document.json
    <recording-id>/<probe-name>/
        channel_locations*.json
        ccf_channel_locations*.json
        prev_alignments*.json
        alignment_output_metadata*.json
```

Multi-shank suffixes are applied where needed. The output manifest is authored
from Pydantic models by the development script and validated at runtime against
the packaged JSON Schema.

### Autosave

Autosave atomically checkpoints the document after edits or imports and
before navigation when an output package exists. A successful full save
clears the checkpoint.

To recover, open the matching mouse root and choose
`File -> Recover Autosave...`. Recovery validates alignment keys, backs up
meaningful current work to `alignment_document.pre_restore.json`, and activates
the recovered selection through the usual load path.

### Full Save

Full save writes every document state with an active alignment, including
initialized and imported alignments. The preflight uses the selector’s channel
tables to report recorded shanks without an alignment. It reads uncached
tables in the background and reports unreadable streams as unverified.

`SaveGeometryCatalog` supplies lightweight geometry for inactive streams.
Save preparation joins that geometry to the input snapshot, xyz picks, atlas
context, and document control points. The worker batches CCF transforms and
commits files per shank with progress and cancellation checks.

Missing save-critical metadata stops preparation before the document marks
edits as saved. A CCF conversion failure preserves valid anatomical channel
locations and alignment history. The GUI reports the issue and records it in
`alignment_output_metadata*.json`. A DocDB server failure stops further DocDB
writes for the batch. Local output continues.

## Data Contracts

The [input datapackage contract](input_datapackage_contract.md) defines
supported schemas, asset resolution, and ephys collection layout. The IO and
service layers normalize paths and transform frames. CCF export uses the
transform sidecar to select SPIM-native or pipeline geometry and defaults to
the pipeline frame when the sidecar is unavailable. Saved channel rows carry
`raw_ind`, `contact_id`, and `shank_idx` so consumers can identify them.

## Integrating a data source or feature

**Data sources.** A session YAML or database adapter should resolve lookup,
authentication, and paths at the input boundary. Fitting and recovery can
then use the same recording identities, channel geometry, and histology
references as the datapackage workflow.

**Alignment proposals.** A channel-prediction job could join versioned
features to recorded contacts and return a proposed fit. An edit command
would apply an accepted fit through the controller, so it shares the history,
save, and recovery behavior of a manual edit.

Use an [application test](../tests/application/test_app.py) to verify the
workflow with a small fixture. For change placement and checks, see
[Contributing](../CONTRIBUTING.md#place-the-change-and-its-tests).
