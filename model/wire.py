"""Lightweight scientific records shared by the provider and native worker."""

from dataclasses import dataclass, field
from typing import Literal

Nucleus = Literal["13C", "1H", "19F", "31P", "11B", "29Si"]


@dataclass(frozen=True)
class PredictionEntry:
    """One submitted structure with independent requested nuclei and conditions."""

    smiles: str
    nuclei: list[Nucleus]
    solvent: str | None = None
    entry_id: str | None = None

    def __post_init__(self) -> None:
        if (not self.nuclei) or (len(set(self.nuclei)) != len(self.nuclei)):
            raise ValueError("Select at least one nucleus, without repeated selections.")


@dataclass(frozen=True)
class PredictionRequest:
    """An ordered collection whose duplicate structures remain separate inputs."""

    entries: list[PredictionEntry]

    def __post_init__(self) -> None:
        if not self.entries:
            raise ValueError("Supply at least one molecular entry.")


@dataclass(frozen=True)
class AtomReference:
    """atom_ref resolves by output atom map; source indices include explicit H."""

    atom_ref: int
    source_atom_index: int
    source_atom_map: int | None
    element: str
    isotope: int
    source_hydrogen_indices: list[int]


@dataclass(frozen=True)
class SitePrediction:
    """A carbon atom shift, attached-proton mean or heteronuclear group mean."""

    kind: Literal["atom", "attached_proton_mean", "symmetry_group"]
    atom_refs: list[int]
    shift_ppm: float
    attached_hydrogens: int | None = None


@dataclass(frozen=True)
class NucleusResult:
    """Account for one requested nucleus, including absent or nonfinite sites."""

    nucleus: Nucleus
    status: Literal["predicted", "no_eligible_sites", "model_failed"]
    sites: list[SitePrediction] = field(default_factory=list)
    message: str | None = None


@dataclass(frozen=True)
class EntryResult:
    """Retain one occurrence's conditions, correspondence and scoped outcomes."""

    occurrence: int
    entry_id: str | None
    requested_nuclei: list[Nucleus]
    solvent: str | None
    status: Literal["predicted", "rejected"]
    normalized_solvent: str | None = None
    mapped_smiles: str | None = None
    atoms: list[AtomReference] = field(default_factory=list)
    nuclei: list[NucleusResult] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    rejection_code: str | None = None
    message: str | None = None


@dataclass(frozen=True)
class ModelIdentity:
    """Identify verified weights and the conditioning and precision actually used."""

    nucleus: Nucleus
    member: str
    sha256: str
    solvent_conditioned: bool
    precision: str


@dataclass(frozen=True)
class PredictionResult:
    """Return the complete collection with loaded-model and runtime provenance."""

    schema_id: str
    models: list[ModelIdentity]
    runtime: dict[str, str]
    entries: list[EntryResult]


def require_complete_result(request: PredictionRequest, result: PredictionResult) -> None:
    """Require the typed report to account for the exact issued collection."""

    requested_entry_count = len(request.entries)
    reported_entry_count = len(result.entries)

    if reported_entry_count != requested_entry_count:
        raise ValueError(f"Cannot publish the scientific report: {reported_entry_count=} differs from {requested_entry_count=}.")

    for (occurrence_index, (submitted_entry, reported_entry)) in enumerate(
        zip(request.entries, result.entries, strict=True)
    ):
        expected_entry_fields = {
            "occurrence": occurrence_index,
            "entry_id": submitted_entry.entry_id,
            "solvent": submitted_entry.solvent,
            "requested_nuclei": submitted_entry.nuclei,
        }

        mismatched_fields = [
            field_name
            for (field_name, submitted_value) in expected_entry_fields.items()
            if getattr(reported_entry, field_name) != submitted_value
        ]

        if mismatched_fields:
            raise ValueError(f"Cannot publish the scientific report for {occurrence_index=}: {mismatched_fields=} differ from the submitted entry.")

        if (
            (reported_entry.status == "predicted") and
            (
                [
                    outcome.nucleus
                    for outcome in reported_entry.nuclei
                ] != submitted_entry.nuclei
            )
        ):
            raise ValueError(f"Cannot publish the scientific report: occurrence {occurrence_index} does not account for every requested nucleus.")


@dataclass(frozen=True)
class WorkLimits:
    """Deployment policy; graph work is counted before positional encodings."""

    max_entries: int
    max_smiles_bytes: int
    max_source_atoms: int
    max_graph_nodes: int
    max_total_nodes: int
    max_preparation_work: int
    max_attention_pairs: int
    max_result_bytes: int
    batch_size: int

    def __post_init__(self) -> None:
        for (limit_name, limit_value) in vars(self).items():
            if (type(limit_value) is not int) or (limit_value <= 0):
                raise ValueError(f"Cannot configure scientific work: {limit_name=} requires a positive integer; {limit_value=}.")

        scientific_result_bytes = self.max_result_bytes

        if scientific_result_bytes > 786432:
            raise ValueError(f"Cannot configure scientific results: {scientific_result_bytes=} exceeds the API ceiling of 786432 bytes.")
