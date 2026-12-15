"""Input refusal, preparation custody and report completeness at the real adapter."""

from dataclasses import replace

from provider_core.analysis import AnalysisFailure, AnalysisOutcomeUnresolved, PreparedAnalysis
from provider_core.contribution_errors import ScientificRejection
from provider_core.diagnostic_reporting import ReportingSettings
from session_cases import SessionCase
from wire import SitePrediction


class SessionBoundaryTests(SessionCase):
    """Challenge scientific dispatch and publication through the Attempt owner."""

    async def test_malformed_json_never_falls_back_to_prose(self) -> None:
        """A syntax error cannot authorize sharing structured input with a model."""

        for malformed_json in ('  {"entries":', ' [{"smiles":"CC"}]'):
            with self.subTest(malformed_json=malformed_json):
                analysis_session = self.new_session()
                preparation_outcome = await self.prepare_specification(malformed_json, analysis_session)

                self.assertIsInstance(preparation_outcome, AnalysisFailure)
                self.assertEqual("invalid_input", preparation_outcome.code.value)
                self.assertFalse(self.chat_endpoint.messages)

    async def test_incomplete_prose_is_an_interpretation_failure_before_science(self) -> None:
        """A model reporting missing observations cannot reject a molecule."""

        self.chat_endpoint.proposals = [
            ("report_interpretation_problem", {"explanation": "No SMILES supplied."}),
        ]

        preparation_outcome = await self.prepare_specification("Predict 13C for vanillin.")

        self.assertIsInstance(preparation_outcome, AnalysisFailure)
        self.assertEqual("interpretation_failed", preparation_outcome.code.value)
        self.assertTrue(self.chat_endpoint.retirement_confirmed)
        self.scientific_provider.inference.assert_not_awaited()

    async def test_interpreter_cannot_shorten_or_reorder_structures(self) -> None:
        """Valid SMILES can still describe a different molecule from the request."""

        ethane = {"smiles": "CC", "nuclei": ["13C"]}
        ethanol = {"smiles": "CCO", "nuclei": ["13C"]}
        methylamine = {"smiles": "CN", "nuclei": ["13C"]}

        self.chat_endpoint.proposals = [
            ("submit_input", {"entries": [ethane, methylamine]}),
            ("submit_input", {"entries": [methylamine, ethanol, methylamine]}),
            ("submit_input", {"entries": [ethanol, methylamine, ethanol]}),
        ]

        preparation_outcome = await self.prepare_specification(
            'Predict 13C for ethanol (CCO), methylamine "CN", then CCO.'
        )

        self.assertIsInstance(preparation_outcome, PreparedAnalysis)
        self.scientific_provider.inference.side_effect = ScientificRejection("entry_limit", "Too many entries.")

        await self.analysis_session.execute(preparation_outcome, report_condition=self.execution_condition)
        submitted_entries = self.scientific_provider.inference.await_args.kwargs["scientific_input"].entries

        self.assertEqual(["CCO", "CN", "CCO"], [molecule.smiles for molecule in submitted_entries])

    async def test_prose_cannot_invent_occurrences_or_conditions(self) -> None:
        """One SMILES can serve several solvents only when the request supplies them."""
        ethanol = {"smiles": "CCO", "nuclei": ["13C"], "solvent": "CDCl3"}

        self.chat_endpoint.proposals = [
            ("submit_input", {"entries": [ethanol, ethanol]}),
            ("submit_input", {"entries": [ethanol, {**ethanol, "solvent": "D2O"}]}),
            ("submit_input", {"entries": [{**ethanol, "entry_id": "invented"}]}),
        ]

        preparation_outcome = await self.prepare_specification("Predict 13C for CCO in CDCl3.")

        self.assertIsInstance(preparation_outcome, AnalysisFailure)
        self.assertEqual("interpretation_failed", preparation_outcome.code.value)
        self.scientific_provider.inference.assert_not_awaited()

    async def test_prose_cannot_drop_repeats_or_change_explicit_isotopes(self) -> None:
        """A repeated molecule and both named nuclei belong to this request."""
        ethanol = {"smiles": "CCO", "nuclei": ["1H", "13C"]}

        self.chat_endpoint.proposals = [
            ("submit_input", {"entries": [ethanol]}),
            ("submit_input", {"entries": [{**ethanol, "nuclei": ["13C"]}] * 2}),
            ("submit_input", {"entries": [{**ethanol, "nuclei": ["1H", "19F"]}] * 2}),
        ]

        preparation_outcome = await self.prepare_specification("Predict ¹H and ¹³C for CCO, CCO.")

        self.assertIsInstance(preparation_outcome, AnalysisFailure)
        self.assertEqual("interpretation_failed", preparation_outcome.code.value)
        self.scientific_provider.inference.assert_not_awaited()

    async def test_independent_samples_cannot_exchange_nuclei_or_solvents(self) -> None:
        """Facts from a neighbouring sample cannot justify a proposal."""
        ethanol = {"entry_id": "A", "smiles": "CCO", "nuclei": ["1H"], "solvent": "CDCl3"}
        methylamine = {"entry_id": "B", "smiles": "CN", "nuclei": ["13C"], "solvent": "D2O"}

        self.chat_endpoint.proposals = [
            ("submit_input", {"entries": [{**ethanol, "nuclei": ["13C"]}, {**methylamine, "nuclei": ["1H"]}]}),
            ("submit_input", {"entries": [{**ethanol, "solvent": "D2O"}, {**methylamine, "solvent": "CDCl3"}]}),
            ("submit_input", {"entries": [{**ethanol, "entry_id": "B"}, {**methylamine, "entry_id": "A"}]}),
        ]

        preparation_outcome = await self.prepare_specification(
            "A: Predict ¹H for CCO in CDCl3.\n"
            "B: Predict ¹³C for CN in D2O."
        )

        self.assertIsInstance(preparation_outcome, AnalysisFailure)
        self.assertEqual("interpretation_failed", preparation_outcome.code.value)
        self.scientific_provider.inference.assert_not_awaited()

    async def test_prose_cannot_drop_a_distinct_sample_line(self) -> None:
        """Both samples request the same isotope, so a global isotope check would pass."""

        self.chat_endpoint.proposals = [
            ("submit_input", {"entries": [{"smiles": "CCO", "nuclei": ["13C"]}]}),
            ("submit_input", {"entries": [{"smiles": "CN", "nuclei": ["13C"]}]}),
            ("report_interpretation_problem", {"explanation": "Incomplete extraction."}),
        ]

        preparation_outcome = await self.prepare_specification(
            "Predict 13C for CCO.\n"
            "Predict 13C for CN."
        )

        self.assertIsInstance(preparation_outcome, AnalysisFailure)
        self.assertEqual("interpretation_failed", preparation_outcome.code.value)
        self.scientific_provider.inference.assert_not_awaited()

    async def test_refuse_invalid_output_preferences_before_dispatch(self) -> None:
        """The same strict contract covers display choices and scientific inputs."""

        for output_settings in (
            {"verbosity": "debug"},
            {"precision": "fp16"},
            *(
                {"shift_significant_digits": digits}
                for digits in (True, 0, 11, 2.5, "4")
            ),
        ):
            with self.subTest(output_settings=output_settings):
                preparation_outcome = await self.prepare_specification(
                    {"entries": [{"smiles": "CC", "nuclei": ["13C"]}], "output": output_settings}
                )

                self.assertIsInstance(preparation_outcome, AnalysisFailure)

        self.scientific_provider.inference.assert_not_awaited()

    async def test_oversized_public_report_cannot_be_delivered(self) -> None:
        """Exercise the public byte ceiling after successful worker completion."""
        self.scientific_provider.max_result_bytes = 100
        prepared_request = await self.prepare_default_request()

        with self.assertRaises(AnalysisOutcomeUnresolved) as unresolved:
            await self.analysis_session.execute(prepared_request, report_condition=self.execution_condition)

        self.assertIsInstance(unresolved.exception.__cause__, ValueError)
        self.scientific_provider.inference.assert_awaited_once()

    async def test_rounding_overflow_cannot_be_published_as_a_shift(self) -> None:
        """A finite value can overflow when rounded to one significant digit."""
        self.reference_report.entries[0].nuclei[0].sites[0] = SitePrediction("atom", [1], 1.79e308)

        prepared_request = await self.prepare_specification(
            {"entries": [{"smiles": "CC", "nuclei": ["13C"]}], "output": {"shift_significant_digits": 1}}
        )

        with self.assertRaises(AnalysisOutcomeUnresolved) as unresolved:
            await self.analysis_session.execute(prepared_request, report_condition=self.execution_condition)

        self.assertIsInstance(unresolved.exception.__cause__, ValueError)
        self.scientific_provider.inference.assert_awaited_once()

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
        foreign_session = self.new_session()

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
        """A refusal uses the Attempt's reporting snapshot even after a configuration change."""
        original_reporting = self.reporting_settings
        self.reporting_settings = ReportingSettings(logging_level_name="DEBUG")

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
        self.assertEqual("input_rejected", analysis_outcome.code.value)
        self.assertIs(original_reporting, analysis_outcome.reporting)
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
                analysis_session = self.new_session()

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
