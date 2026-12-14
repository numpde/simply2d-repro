"""Structured requests and reports retain their typed SDK contract."""

from hashlib import sha256

from provider_core.analysis import AnalysisSuccess
from provider_core.payload import JsonDataclassCodec
from session_cases import SessionCase
from wire import PredictionResult


class SessionContractTests(SessionCase):
    async def test_structured_input_reaches_science_once_and_report_bytes_match_evidence(self) -> None:
        prepared = await self.prepared()

        self.provider.inference.assert_not_awaited()
        outcome = await self.session.execute(prepared, report_condition=self.condition)

        self.assertIsInstance(outcome, AnalysisSuccess)
        self.assertEqual("simply2d.prediction.v1", outcome.result.format)

        decoded = JsonDataclassCodec(format="simply2d.prediction.v1", value_type=PredictionResult).decode(
            outcome.result.content
        )

        self.assertEqual(decoded, self.result)
        self.assertEqual(outcome.evidence.content, sha256(outcome.result.content).hexdigest().encode())
        self.provider.inference.assert_awaited_once()
        call = self.provider.inference.call_args.kwargs

        self.assertEqual("CC", call["scientific_input"].entries[0].smiles)
        self.assertEqual(["13C"], call["scientific_input"].entries[0].nuclei)
        self.assertEqual(call["require_execution"], self.condition.require_execution)

    async def test_each_new_session_captures_reporting_once(self) -> None:
        from unittest.mock import Mock

        from application import Session

        load = Mock(return_value=self.reporting)
        session = Session(self.provider, load_reporting=load)

        self.addAsyncCleanup(session.retire)
        prepared = await self.prepare(session=session)

        await session.execute(prepared, report_condition=self.condition)
        load.assert_called_once_with()
