"""Input refusal, preparation custody and report completeness at the real adapter."""

from dataclasses import replace

from application import Session
from provider_core.analysis import AnalysisFailure, AnalysisOutcomeUnresolved
from provider_core.contribution_errors import ScientificRejection
from session_cases import SessionCase


class SessionBoundaryTests(SessionCase):
    """Challenge scientific dispatch and publication through the Attempt owner."""

    async def test_malformed_structured_fields_are_rejected_before_science(self) -> None:
        """Unknown nuclei, nontext structures and undeclared fields cannot reach science."""

        for malformed_entry in (
            {"smiles": "CC", "nuclei": ["15N"]},
            {"smiles": 12, "nuclei": ["13C"]},
            {"smiles": "CC", "nuclei": ["13C"], "temperature": 298},
        ):
            with self.subTest(malformed_entry=malformed_entry):
                preparation_outcome = await self.prepare_specification({"entries": [malformed_entry]})

                self.assertIsInstance(preparation_outcome, AnalysisFailure)
                self.scientific_provider.inference.assert_not_awaited()

    async def test_empty_collection_is_a_typed_input_refusal_before_science(self) -> None:
        """A structurally empty request must fail without starting scientific work."""
        preparation_outcome = await self.prepare_specification({"entries": []})

        self.assertIsInstance(preparation_outcome, AnalysisFailure)
        self.scientific_provider.inference.assert_not_awaited()

    async def test_empty_or_repeated_nucleus_selection_is_refused_before_science(self) -> None:
        """Invalid selections cannot masquerade as an admitted scientific collection."""

        for requested_nuclei in ([], ["13C", "13C"]):
            with self.subTest(requested_nuclei=requested_nuclei):
                preparation_outcome = await self.prepare_specification(
                    {
                        "entries": [{"smiles": "CC", "nuclei": requested_nuclei}],
                    }
                )

                self.assertIsInstance(preparation_outcome, AnalysisFailure)
                self.scientific_provider.inference.assert_not_awaited()

    async def test_foreign_preparation_cannot_dispatch_science(self) -> None:
        """A second session cannot consume another session's preparation handle."""
        prepared_request = await self.prepare_default_request()
        foreign_session = Session(self.scientific_provider, load_reporting=lambda: self.reporting_settings)

        self.addAsyncCleanup(foreign_session.retire)

        with self.assertRaises(ValueError):
            await foreign_session.execute(prepared_request, report_condition=self.execution_condition)

        self.scientific_provider.inference.assert_not_awaited()

    async def test_preparation_is_single_use_including_after_uncertain_execution(self) -> None:
        """A missing worker reply cannot authorize replay with the consumed handle."""
        prepared_request = await self.prepare_default_request()
        missing_reply_error = RuntimeError("worker disappeared after dispatch")
        self.scientific_provider.inference.side_effect = missing_reply_error

        with self.assertRaises(AnalysisOutcomeUnresolved) as unresolved_execution:
            await self.analysis_session.execute(prepared_request, report_condition=self.execution_condition)

        self.assertIs(missing_reply_error, unresolved_execution.exception.__cause__)

        with self.assertRaises(ValueError):
            await self.analysis_session.execute(prepared_request, report_condition=self.execution_condition)

        self.scientific_provider.inference.assert_awaited_once()

    async def test_retired_preparation_cannot_dispatch_science(self) -> None:
        """Retirement revokes any unused preparation before subsequent dispatch."""
        prepared_request = await self.prepare_default_request()

        await self.analysis_session.retire()

        with self.assertRaises(ValueError):
            await self.analysis_session.execute(prepared_request, report_condition=self.execution_condition)

        self.scientific_provider.inference.assert_not_awaited()

    async def test_known_scientific_refusal_keeps_its_settled_failure_meaning(self) -> None:
        """An explicit scientific admission refusal must not become execution uncertainty."""
        prepared_request = await self.prepare_default_request()

        self.scientific_provider.inference.side_effect = ScientificRejection(
            "entry_limit",
            "Collection exceeds the configured entry limit.",
        )

        analysis_outcome = await self.analysis_session.execute(
            prepared_request,
            report_condition=self.execution_condition,
        )

        self.assertIsInstance(analysis_outcome, AnalysisFailure)
        self.scientific_provider.inference.assert_awaited_once()

    async def test_incomplete_or_misindexed_worker_envelope_cannot_be_published(self) -> None:
        """Typed output still needs the exact occurrence and nucleus coverage requested."""
        reference_entry = self.reference_report.entries[0]

        malformed_envelopes = [
            ("missing entry", []),
            ("wrong occurrence", [replace(reference_entry, occurrence=1)]),
            ("duplicate occurrence", [reference_entry, reference_entry]),
            ("missing nucleus", [replace(reference_entry, nuclei=[])]),
            ("changed selection", [replace(reference_entry, requested_nuclei=["1H"])]),
        ]

        for (envelope_fault, returned_entries) in malformed_envelopes:
            with self.subTest(envelope_fault=envelope_fault):
                analysis_session = Session(self.scientific_provider, load_reporting=lambda: self.reporting_settings)

                self.addAsyncCleanup(analysis_session.retire)
                prepared_request = await self.prepare_specification(analysis_session=analysis_session)

                self.scientific_provider.inference.return_value = replace(
                    self.reference_report,
                    entries=returned_entries
                )

                with self.assertRaises(
                    AnalysisOutcomeUnresolved,
                    msg=f"Cannot publish {envelope_fault=}: returned occurrences and nuclei must match the prepared input.",
                ):
                    await analysis_session.execute(prepared_request, report_condition=self.execution_condition)
