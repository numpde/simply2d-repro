"""Project a verified scientific result without mutating the worker's shifts."""

from dataclasses import dataclass, replace
from math import isfinite

from job_input import JobInput, OutputSettings
from provider_core.payload import EncodedPayload, JsonDataclassCodec
from provider_core.result_verbosity import ResultVerbosity
from wire import EntryResult, ModelIdentity, PredictionResult, SitePrediction


@dataclass(frozen=True)
class PredictionReport:
    """Keep mappings, scoped outcomes and model identities at every detail level."""

    schema_id: str
    output: OutputSettings
    entries: list[EntryResult]
    models: list[ModelIdentity]
    source_smiles: list[str] | None
    runtime: dict[str, str] | None


def displayed_site(site: SitePrediction, digits: int) -> SitePrediction:
    """Round only at publication and canonicalize signed zero."""
    rounded_shift_ppm = float(format(site.shift_ppm, f".{digits}g"))

    if not isfinite(rounded_shift_ppm):
        raise ValueError(f"Cannot publish a nonfinite chemical shift with {digits=}.")

    return replace(site, shift_ppm=rounded_shift_ppm or 0.0)


def encode_report(job_input: JobInput, scientific_report: PredictionResult, max_result_bytes: int) -> EncodedPayload:
    """Select optional provenance after the worker has accounted for every nucleus."""
    output_settings = job_input.output
    displayed_entries = []

    for entry_result in scientific_report.entries:
        nuclei = []

        for nucleus in entry_result.nuclei:
            sites = [displayed_site(site, output_settings.shift_significant_digits) for site in nucleus.sites]

            nuclei.append(replace(nucleus, sites=sites))

        displayed_entries.append(replace(entry_result, nuclei=nuclei))

    public_report = PredictionReport(
        schema_id="simply2d.prediction.v2",
        output=output_settings,
        entries=displayed_entries,
        models=scientific_report.models,
        source_smiles=None
        if output_settings.verbosity is ResultVerbosity.LOW
        else [
            source_entry.smiles
            for source_entry in job_input.entries
        ],
        runtime=scientific_report.runtime if output_settings.verbosity is ResultVerbosity.MAX else None,
    )

    encoded_report = EncodedPayload(
        codec=JsonDataclassCodec(format=public_report.schema_id, value_type=PredictionReport),
        value=public_report
    )

    report_bytes = len(encoded_report.content)

    if not (report_bytes <= max_result_bytes):
        raise ValueError(f"Cannot publish Simply2D predictions: {report_bytes=} exceeds {max_result_bytes=}.")

    return encoded_report
