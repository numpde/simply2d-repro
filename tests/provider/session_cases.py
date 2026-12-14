"""Real Session and SDK codecs; replace only the scientific-call boundary."""

import json
from hashlib import sha256
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock

from application import Session
from provider_core.analysis import AnalysisFailure, PreparedAnalysis
from provider_core.diagnostic_reporting import ReportingSettings
from provider_core.validation.upstream.nmr.v1.job_input import INPUT_SCHEMA, FeedInputFacts, VerifiedJobInput
from wire import AtomReference, EntryResult, ModelIdentity, NucleusResult, PredictionResult, SitePrediction


class SessionCase(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.result = PredictionResult(
            "simply2d.prediction.v1",
            [
                ModelIdentity("13C", "models/simply2d_13c_round2.pt", "a" * 64, False, "fp32"),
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

        self.provider = SimpleNamespace(inference=AsyncMock(return_value=self.result))
        self.reporting = ReportingSettings.load()
        self.session = Session(self.provider, load_reporting=lambda: self.reporting)
        self.condition = SimpleNamespace(require_execution=Mock())

        self.addAsyncCleanup(self.session.retire)

    def instructions(self, specification: dict) -> VerifiedJobInput:
        payload = json.dumps(specification).encode()

        identity = FeedInputFacts(
            job_ref="job:fixture",
            input_schema_id=INPUT_SCHEMA,
            input_fingerprint="sha256:" + sha256(payload).hexdigest(),
            input_byte_length=len(payload),
        )

        return VerifiedJobInput(identity=identity, specification_bytes=payload)

    async def prepare(
        self,
        specification: dict | None = None,
        session: Session | None = None
    ) -> PreparedAnalysis | AnalysisFailure:
        if specification is None:
            specification = {"entries": [{"smiles": "CC", "nuclei": ["13C"]}]}

        instructions = self.instructions(specification)

        acknowledged = SimpleNamespace(
            start=SimpleNamespace(input=instructions.identity),
            admission=SimpleNamespace(job_ref="job:fixture", execution_attempt_ref="attempt:fixture"),
        )

        return await (session or self.session).prepare(acknowledged, instructions, report_condition=self.condition)

    async def prepared(self) -> PreparedAnalysis:
        prepared = await self.prepare()

        self.assertIsInstance(prepared, PreparedAnalysis)

        return prepared
