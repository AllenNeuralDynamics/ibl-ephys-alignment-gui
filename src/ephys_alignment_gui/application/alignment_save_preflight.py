"""Background reads of channel tables for the incomplete-save check."""

from dataclasses import dataclass

from ephys_alignment_gui.application.alignment_save_job import (
    AlignmentSaveCancelToken,
    AlignmentSaveJobCancelled,
)
from ephys_alignment_gui.io.datapackage_loader import (
    DataPackageError,
    MouseRoot,
    ProbeInfo,
)
from ephys_alignment_gui.services.ephys_data import ChannelTable, EphysDataService


@dataclass(frozen=True)
class AlignmentSavePreflight:
    """Snapshot of streams whose recorded channel geometry is still unknown."""

    mouse_root: MouseRoot
    probes: tuple[ProbeInfo, ...]
    ephys_data: EphysDataService


@dataclass(frozen=True)
class AlignmentSavePreflightResult:
    """Successful reads and streams whose coverage could not be determined."""

    channel_tables: tuple[tuple[ProbeInfo, ChannelTable], ...]
    errors: tuple[str, ...]


def read_save_preflight(
    prepared: AlignmentSavePreflight,
    *,
    cancel_token: AlignmentSaveCancelToken | None = None,
) -> AlignmentSavePreflightResult | AlignmentSaveJobCancelled:
    """Read lightweight metadata without touching the live input cache."""
    tables: list[tuple[ProbeInfo, ChannelTable]] = []
    errors: list[str] = []
    for probe in prepared.probes:
        if cancel_token is not None and cancel_token.reason is not None:
            return AlignmentSaveJobCancelled(cancel_token.reason)
        try:
            tables.append((probe, prepared.ephys_data.load_channel_table(probe)))
        except (DataPackageError, EOFError, OSError, ValueError) as exc:
            errors.append(f"{probe.recording_id}/{probe.ephys_collection}: {exc}")
    return AlignmentSavePreflightResult(tuple(tables), tuple(errors))
