"""Structured requests and reports retain their typed SDK contract."""

from hashlib import sha256
from unittest.mock import Mock

from application import Session
from provider_core.analysis import AnalysisSuccess
from provider_core.payload import JsonDataclassCodec
from session_cases import SessionCase
from wire import PredictionResult


class SessionContractTests(SessionCase):
    """Preserve typed scientific input, terminal bytes and captured reporting."""

    async def test_structured_input_reaches_science_once_and_report_bytes_match_evidence(self) -> None:
        """The published payload and protected digest describe the same completed science."""
        prepared_request = await self.prepare_default_request()

        self.scientific_provider.inference.assert_not_awaited()

        analysis_outcome = await self.analysis_session.execute(
            prepared_request,
            report_condition=self.execution_condition,
        )

        self.assertIsInstance(analysis_outcome, AnalysisSuccess)
        self.assertEqual("simply2d.prediction.v1", analysis_outcome.result.format)

        decoded_report = JsonDataclassCodec(
            format="simply2d.prediction.v1",
            value_type=PredictionResult,
        ).decode(analysis_outcome.result.content)

        self.assertEqual(self.reference_report, decoded_report)

        self.assertEqual(
            sha256(analysis_outcome.result.content).hexdigest().encode(),
            analysis_outcome.evidence.content,
        )

        self.scientific_provider.inference.assert_awaited_once()
        invocation_parameters = self.scientific_provider.inference.call_args.kwargs
        submitted_request = invocation_parameters["scientific_input"]

        self.assertEqual("CC", submitted_request.entries[0].smiles)
        self.assertEqual(["13C"], submitted_request.entries[0].nuclei)
        self.assertEqual(self.execution_condition.require_execution, invocation_parameters["require_execution"])

    async def test_each_new_session_captures_reporting_once(self) -> None:
        """Execution uses the reporting settings captured when its session was created."""
        load_reporting_settings = Mock(return_value=self.reporting_settings)
        analysis_session = Session(self.scientific_provider, load_reporting=load_reporting_settings)

        self.addAsyncCleanup(analysis_session.retire)
        prepared_request = await self.prepare_specification(analysis_session=analysis_session)

        await analysis_session.execute(prepared_request, report_condition=self.execution_condition)
        load_reporting_settings.assert_called_once_with()
