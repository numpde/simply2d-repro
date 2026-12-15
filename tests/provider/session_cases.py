"""Real Session and SDK codecs with a controlled scientific-call boundary."""

import json
from hashlib import sha256
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock

from application import Session
from provider import Provider
from provider_core.analysis import AnalysisFailure, PreparedAnalysis
from provider_core.diagnostic_reporting import ReportingSettings
from provider_core.process_call import ProcessCall
from provider_core.validation.upstream.nmr.v1.job_input import INPUT_SCHEMA, FeedInputFacts, VerifiedJobInput
from wire import AtomReference, EntryResult, ModelIdentity, NucleusResult, PredictionResult, SitePrediction


class SessionCase(IsolatedAsyncioTestCase):
    """Supply a complete reference report and an independently owned Attempt."""

    def setUp(self) -> None:
        """Capture reporting and register retirement for every fixture session."""

        self.reference_report = PredictionResult(
            "simply2d.prediction.v1",
            [
                ModelIdentity(
                    nucleus="13C",
                    member="models/simply2d_13c_round2.pt",
                    sha256="a" * 64,
                    solvent_conditioned=False,
                    precision="fp32",
                )
            ],
            {"device": "cpu"},
            [
                EntryResult(
                    occurrence=0,
                    entry_id=None,
                    requested_nuclei=["13C"],
                    solvent=None,
                    status="predicted",
                    normalized_solvent="unknown",
                    mapped_smiles="[CH3:1][CH3:2]",
                    atoms=[AtomReference(1, 0, None, "C", 0, []), AtomReference(2, 1, None, "C", 0, [])],
                    nuclei=[
                        NucleusResult(
                            "13C",
                            "predicted",
                            [
                                SitePrediction("atom", [1], 12.5),
                                SitePrediction("atom", [2], 12.5),
                            ],
                        )
                    ],
                )
            ],
        )

        self.scientific_provider = Provider(
            inference=AsyncMock(spec=ProcessCall, return_value=self.reference_report),
            max_result_bytes=786432,
        )

        self.reporting_settings = ReportingSettings.load()
        self.analysis_session = Session(self.scientific_provider, load_reporting=lambda: self.reporting_settings)
        self.execution_condition = SimpleNamespace(require_execution=Mock())

        self.addAsyncCleanup(self.analysis_session.retire)

    def verified_instructions(self, specification_document: dict[str, object]) -> VerifiedJobInput:
        """Bind exact JSON bytes to the SDK's admitted Job-input identity."""
        specification_bytes = json.dumps(specification_document).encode()

        input_identity = FeedInputFacts(
            job_ref="job:fixture",
            input_schema_id=INPUT_SCHEMA,
            input_fingerprint="sha256:" + sha256(specification_bytes).hexdigest(),
            input_byte_length=len(specification_bytes),
        )

        return VerifiedJobInput(identity=input_identity, specification_bytes=specification_bytes)

    async def prepare_specification(
        self,
        specification_document: dict[str, object] | None = None,
        analysis_session: Session | None = None,
    ) -> PreparedAnalysis | AnalysisFailure:
        """Prepare supplied JSON without replacing deliberately malformed fields."""

        if specification_document is None:
            specification_document = {"entries": [{"smiles": "CC", "nuclei": ["13C"]}]}

        job_instructions = self.verified_instructions(specification_document)

        acknowledged_attempt = SimpleNamespace(
            start=SimpleNamespace(input=job_instructions.identity),
            admission=SimpleNamespace(job_ref="job:fixture", execution_attempt_ref="attempt:fixture"),
        )

        selected_session = self.analysis_session if analysis_session is None else analysis_session

        return await selected_session.prepare(
            acknowledged_attempt,
            job_instructions,
            report_condition=self.execution_condition,
        )

    async def prepare_default_request(self) -> PreparedAnalysis:
        """Require the reference request to produce a single-use preparation."""
        prepared_request = await self.prepare_specification()

        self.assertIsInstance(prepared_request, PreparedAnalysis)

        return prepared_request
