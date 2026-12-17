# Contributing

Protect alignment work, coordinate correctness, and responsiveness when
changing a workflow.

## Find the relevant contract

| Task | Start here |
| --- | --- |
| Understand the design or evaluate another frontend | [Architecture](docs/architecture.md) explains the boundaries, with a [browser frontend example](docs/architecture.md#a-browser-frontend-can-reuse-the-python-application). |
| Integrate another data source, plot, or alignment method | [Data and feature integration](docs/architecture.md#integrating-a-data-source-or-feature) shows where each change enters the application. |
| Change input schemas, asset paths, shank selection, or ephys and QC files | [Input datapackage contract](docs/input_datapackage_contract.md) describes the producer–consumer interface and how channel rows join to shanks and tracks. |
| Change reference lines, fitting, undo or reset, or linked depth plots | [Reference-line alignment contract](docs/reference_line_alignment_contract.md) defines the coordinate spaces and invariants. |
| Launch the GUI against local or Code Ocean data | [Runtime and asset configuration](README.md#runtime-and-asset-configuration) shows how to locate input and output assets. |
| Check known gaps | [Open work](TODO.md) lists unresolved issues and acceptance criteria. |

## Set up and verify

Use Python 3.10 or newer and let `uv` manage the project environment:

```bash
uv sync --group dev
uv run launch
```

Run the same lint and test commands as [CI](.github/workflows/ci.yml):

```bash
uv run ruff check src tests
uv run pytest -q
```

CI runs on pushes and pull requests to `main`, using Python 3.10 on Linux,
macOS, and Windows. The tests run headlessly. Desktop tests generally use
widget fakes, and worker lifecycle tests use a `QCoreApplication` event loop.
Keep formatting and typing cleanup scoped to the change. Ruff's format check
and mypy are outside the current CI gates.

Run a single test by file and name:

```bash
uv run pytest -q tests/core/test_document.py::test_alignment_states_are_isolated_by_key
```

When changing the output manifest models, regenerate the bundled JSON Schema
with `uv run python scripts/generate_alignment_output_schema.py`. See the
[output package contract](docs/architecture.md#output-package).

## Place the change and its tests

Start with the layer that owns the behavior. The
[workflow map](docs/architecture.md#trace-a-workflow) links application entry
points to tests that exercise the user-visible contracts.

| Change | Implementation and tests |
| --- | --- |
| Alignment history, document state, or domain rules | Put validated transitions in `core/` and test them in `tests/core/`. Include durable state in the snapshot contract. |
| User action, render state, or a workflow spanning services | Use a focused application command or query and test it in `tests/application/`. Use a typed event when consumers need to react to a semantic outcome. |
| Producer format or asset resolution | Normalize it in `io/` and test the supported formats in `tests/io/`. |
| Cache or numerical behavior | Use `runtime/`, `geometry/`, or `services/` and the corresponding test directory. |
| A new ephys plot | Register a `PlotSpec` and a plain payload builder in `plotting/`. Test payloads in `tests/plotting/`. |
| Widget behavior, rendering, dialogs, or Qt worker lifecycle | Use the corresponding role in `desktop/` and test the adaptation in `tests/desktop/`. |

A regression test should reproduce the affected behavior and assert the
contract that users depend on. Add cross-layer coverage when the failure
crosses boundaries, such as a stale load replacing the active selection,
recovery losing an edit, or an export dropping valid anatomical results.
See the [architecture](docs/architecture.md#state-ownership) for ownership
rules and the reasons behind them.

## Commits and review

Keep the diff focused and preserve unrelated work. Use Conventional Commit
subjects such as `fix(plotting): preserve split-bank depth scale` or
`docs: clarify alignment coordinate contract`.

In the pull request, describe the affected behavior and how you verified it.
For correctness-sensitive changes, name the affected workflow or data
contract and identify any validation still needed on real data.
