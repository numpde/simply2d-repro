"""Input refusal, preparation custody and report completeness at the actual adapter."""

from dataclasses import replace

from application import Session
from provider_core.analysis import AnalysisFailure, AnalysisOutcomeUnresolved
from provider_core.contribution_errors import ScientificRejection
from session_cases import SessionCase


class SessionBoundaryTests(SessionCase):
    async def test_malformed_structured_fields_are_rejected_before_science(self) -> None:
        for entry in (
            {"smiles": "CC", "nuclei": ["15N"]},
            {"smiles": 12, "nuclei": ["13C"]},
            {"smiles": "CC", "nuclei": ["13C"], "temperature": 298},
        ):
            with self.subTest(entry=entry):
                outcome = await self.prepare({"entries": [entry]})

                self.assertIsInstance(outcome, AnalysisFailure)
                self.provider.inference.assert_not_awaited()

    async def test_empty_collection_is_a_typed_input_refusal_before_science(self) -> None:
        outcome = await self.prepare({"entries": []})

        self.assertIsInstance(outcome, AnalysisFailure)
        self.provider.inference.assert_not_awaited()

    async def test_empty_or_repeated_nucleus_selection_is_refused_before_science(self) -> None:
        for nuclei in ([], ["13C", "13C"]):
            with self.subTest(nuclei=nuclei):
                outcome = await self.prepare({"entries": [{"smiles": "CC", "nuclei": nuclei}]})

                self.assertIsInstance(outcome, AnalysisFailure)
                self.provider.inference.assert_not_awaited()

    async def test_foreign_preparation_cannot_dispatch_science(self) -> None:
        prepared = await self.prepared()
        other = Session(self.provider, load_reporting=lambda: self.reporting)

        self.addAsyncCleanup(other.retire)

        with self.assertRaises(ValueError):
            await other.execute(prepared, report_condition=self.condition)

        self.provider.inference.assert_not_awaited()

    async def test_preparation_is_single_use_including_after_uncertain_execution(self) -> None:
        prepared = await self.prepared()
        failure = RuntimeError("worker disappeared after dispatch")
        self.provider.inference.side_effect = failure

        with self.assertRaises(AnalysisOutcomeUnresolved) as caught:
            await self.session.execute(prepared, report_condition=self.condition)

        self.assertIs(caught.exception.__cause__, failure)

        with self.assertRaises(ValueError):
            await self.session.execute(prepared, report_condition=self.condition)

        self.provider.inference.assert_awaited_once()

    async def test_retired_preparation_cannot_dispatch_science(self) -> None:
        prepared = await self.prepared()

        await self.session.retire()

        with self.assertRaises(ValueError):
            await self.session.execute(prepared, report_condition=self.condition)

        self.provider.inference.assert_not_awaited()

    async def test_known_scientific_refusal_keeps_its_settled_failure_meaning(self) -> None:
        prepared = await self.prepared()

        self.provider.inference.side_effect = ScientificRejection(
            "entry_limit",
            "Collection exceeds the configured entry limit."
        )

        outcome = await self.session.execute(prepared, report_condition=self.condition)

        self.assertIsInstance(outcome, AnalysisFailure)
        self.provider.inference.assert_awaited_once()

    async def test_incomplete_or_misindexed_worker_envelope_cannot_be_published(self) -> None:
        entry = self.result.entries[0]

        malformed = [
            ("missing entry", []),
            ("wrong occurrence", [replace(entry, occurrence=1)]),
            ("duplicate occurrence", [entry, entry]),
            ("missing nucleus", [replace(entry, nuclei=[])]),
            ("changed selection", [replace(entry, requested_nuclei=["1H"])]),
        ]

        for (fault, entries) in malformed:
            with self.subTest(fault=fault):
                session = Session(self.provider, load_reporting=lambda: self.reporting)

                self.addAsyncCleanup(session.retire)
                prepared = await self.prepare(session=session)
                self.provider.inference.return_value = replace(self.result, entries=entries)

                with self.assertRaises(
                    AnalysisOutcomeUnresolved,
                    msg="Typed but incomplete worker results cannot establish the requested collection",
                ):
                    await session.execute(prepared, report_condition=self.condition)
