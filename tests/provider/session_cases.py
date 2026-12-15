"""Real Session and SDK codecs with a controlled scientific-call boundary."""

import json
from hashlib import sha256
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock

from application import Session
from provider import Provider
from provider_core.adapters.chat_completions.tools import function_call
from provider_core.analysis import AnalysisFailure, PreparedAnalysis
from provider_core.diagnostic_reporting import ReportingSettings
from provider_core.interpreter_settings import InterpreterSettings
from provider_core.process_call import ProcessCall
from provider_core.validation.upstream.nmr.v1.job_input import INPUT_SCHEMA, FeedInputFacts, VerifiedJobInput
from wire import AtomReference, EntryResult, ModelIdentity, NucleusResult, PredictionResult, SitePrediction


class ScriptedEndpoint:
    """Replace only chat HTTP while exercising the SDK conversation and dispatch."""

    identity = b'{"configuration_id":"test","model":"scripted"}'

    def __init__(self) -> None:
        self.proposals = []
        self.messages = []
        self.retirement_confirmed = False

    async def complete(self, messages: list[dict], tools: list[dict], *, not_after: float) -> dict:
        self.messages.append(messages)
        (tool_name, proposal_fields) = self.proposals.pop(0)
        proposal = function_call(call_id=str(len(self.messages)), name=tool_name, arguments=json.dumps(proposal_fields))

        return {"role": "assistant", "tool_calls": [proposal]}

    async def retire(self) -> None:
        self.retirement_confirmed = True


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
        self.execution_condition = SimpleNamespace(require_execution=Mock())
        self.chat_endpoint = ScriptedEndpoint()

        self.interpreter_settings = InterpreterSettings(
            (Mock(return_value=self.chat_endpoint, context_bytes=32768),),
            policy={
                "interpretation_budget_seconds": 10,
                "reject_combined_messages_and_tools_over_bytes": 32768,
                "end_model_visit_after_turns": 6,
                "end_model_visit_after_rejections": 3,
                "total_http_attempts_per_turn": 1,
                "connection_timeout_seconds": 2,
                "retain_history_up_to_bytes": 131072,
                "retain_history_up_to_records": 16,
            },
            secrets=(),
        )

        self.analysis_session = self.new_session()

    def new_session(self) -> Session:
        """Register retirement for each Attempt sharing this provider."""

        analysis_session = Session(
            self.scientific_provider,
            interpreter_settings=self.interpreter_settings,
            load_reporting=lambda: self.reporting_settings,
        )

        self.addAsyncCleanup(analysis_session.retire)

        return analysis_session

    def verified_instructions(self, specification_document: dict[str, object] | str) -> VerifiedJobInput:
        """Bind the original prose or JSON bytes to the SDK's admitted Job-input identity."""

        specification_text = (
            specification_document if isinstance(specification_document, str) else json.dumps(specification_document)
        )

        specification_bytes = specification_text.encode()

        input_identity = FeedInputFacts(
            job_ref="job:fixture",
            input_schema_id=INPUT_SCHEMA,
            input_fingerprint="sha256:" + sha256(specification_bytes).hexdigest(),
            input_byte_length=len(specification_bytes),
        )

        return VerifiedJobInput(identity=input_identity, specification_bytes=specification_bytes)

    async def prepare_specification(
        self,
        specification_document: dict[str, object] | str | None = None,
        analysis_session: Session | None = None,
    ) -> PreparedAnalysis | AnalysisFailure:
        """Prepare the supplied specification without repairing malformed fields."""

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
