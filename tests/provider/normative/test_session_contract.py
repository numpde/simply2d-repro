"""Prose and JSON requests share the same scientific and reporting contracts."""

import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

from job_input import input_pre_start_delay_seconds
from provider_core.analysis import AnalysisSuccess, PreparedAnalysis
from session_cases import SessionCase
from wire import PredictionEntry, PredictionRequest, SitePrediction


class SessionContractTests(SessionCase):
    """Preserve typed scientific input, terminal bytes and captured reporting."""

    async def test_expected_prose_proposals_reach_preparation(self) -> None:
        """A correct proposal must survive the provider's checks before live qualification."""
        corpus = Path(__file__).parents[2] / "model_behavior/cases"

        for case_path in sorted(corpus.glob("*.json")):
            with self.subTest(sample=case_path.name):
                prose_case = json.loads(case_path.read_text(encoding="utf-8"))

                if "problem" in prose_case:
                    continue

                self.chat_endpoint.proposals = [("submit_input", prose_case["expected"])]
                prepared_request = await self.prepare_specification(prose_case["specification"], self.new_session())

                self.assertIsInstance(prepared_request, PreparedAnalysis)

    async def test_repeated_isotopic_smiles_do_not_add_a_requested_nucleus(self) -> None:
        """An isotope in a structure is independent of the requested spectrum."""
        carbon_labelled = {"smiles": "[13CH3]O", "nuclei": ["1H"], "solvent": "CDCl3"}
        self.chat_endpoint.proposals = [("submit_input", {"entries": [carbon_labelled, carbon_labelled]})]

        prepared_request = await self.prepare_specification(
            "Predict ¹H for [13CH3]O in CDCl₃.\n"
            "¹H for [13CH3]O in CDCl₃."
        )

        self.assertIsInstance(prepared_request, PreparedAnalysis)

    async def test_correct_prose_proposal_before_dispatching_ordered_occurrences_once(self) -> None:
        """Only the corrected proposal may supply the worker and public report."""
        job_text = "Predict ¹³C for CC (sample A) twice, in CDCl3 then D2O. Max detail, two significant digits."
        requested_entries = [PredictionEntry("CC", ["13C"], solvent, "A") for solvent in ("CDCl3", "D2O")]
        scientific_request = PredictionRequest(requested_entries)
        output_settings = {"verbosity": "max", "shift_significant_digits": 2}

        self.chat_endpoint.proposals = [
            ("submit_input", {"entries": [{"smiles": "CCC", "nuclei": ["13C"]}]}),
            ("submit_input", {**asdict(scientific_request), "output": {"shift_significant_digits": 0}}),
            ("submit_input", {**asdict(scientific_request), "output": output_settings}),
        ]

        self.reference_report.entries[:] = [
            replace(
                self.reference_report.entries[0],
                occurrence=occurrence_index,
                entry_id="A",
                solvent=requested_entry.solvent,
            )
            for (occurrence_index, requested_entry) in enumerate(requested_entries)
        ]

        prepared_request = await self.prepare_specification(job_text)

        self.assertIsInstance(prepared_request, PreparedAnalysis)
        self.assertIn({"role": "user", "content": job_text}, self.chat_endpoint.messages[0])
        self.assertTrue(self.chat_endpoint.retirement_confirmed)
        self.scientific_provider.inference.assert_not_awaited()

        analysis_outcome = await self.analysis_session.execute(
            prepared_request,
            report_condition=self.execution_condition
        )

        self.scientific_provider.inference.assert_awaited_once()
        self.assertEqual(scientific_request, self.scientific_provider.inference.await_args.kwargs["scientific_input"])
        public_report = json.loads(analysis_outcome.result.content)

        self.assertEqual(output_settings, public_report["output"])
        self.assertEqual(["CC", "CC"], public_report["source_smiles"])
        self.assertEqual(12.0, public_report["entries"][0]["nuclei"][0]["sites"][0]["shift_ppm"])

    def test_only_prose_waits_for_the_first_available_interpreter(self) -> None:
        """Structured work is independent of the interpreter's retry delay."""
        retry_settings = Mock(services=(Mock(retry_seconds=15), Mock(retry_seconds=3)))

        self.assertEqual(0, input_pre_start_delay_seconds(retry_settings, b'  {"entries":[]}'))
        self.assertEqual(3, input_pre_start_delay_seconds(retry_settings, b"Predict 13C for CC"))

    async def test_structured_input_reaches_science_once_and_report_bytes_match_evidence(self) -> None:
        """The published payload and protected digest describe the same completed science."""
        prepared_request = await self.prepare_default_request()

        self.assertFalse(self.chat_endpoint.messages)
        self.scientific_provider.inference.assert_not_awaited()

        analysis_outcome = await self.analysis_session.execute(
            prepared_request,
            report_condition=self.execution_condition,
        )

        self.assertIsInstance(analysis_outcome, AnalysisSuccess)
        self.assertEqual("simply2d.prediction.v2", analysis_outcome.result.format)
        decoded_report = json.loads(analysis_outcome.result.content)

        self.assertEqual(analysis_outcome.result.format, decoded_report["schema_id"])
        self.assertEqual({"verbosity": "medium", "shift_significant_digits": 4}, decoded_report["output"])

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

    async def test_presentation_preserves_worker_input_and_unrounded_science(self) -> None:
        """The levels select provenance without losing site references or limitations."""
        reference_entry = self.reference_report.entries[0]

        reference_entry.limitations.append("Incomplete CIP assignment.")

        reference_entry.nuclei[0].sites[:] = [
            SitePrediction("atom", [1], -0.0123456789),
            SitePrediction("atom", [2], -0.0),
        ]

        scientific_request = PredictionRequest([PredictionEntry("CC", ["13C"])])

        for (verbosity, digits, expected_shift) in (
            ("low", 1, -0.01),
            ("medium", 4, -0.01235),
            ("max", 10, -0.0123456789),
        ):
            with self.subTest(verbosity=verbosity):
                analysis_session = self.new_session()

                output_settings = {"verbosity": verbosity, "shift_significant_digits": digits}

                prepared_request = await self.prepare_specification(
                    {**asdict(scientific_request), "output": output_settings},
                    analysis_session
                )

                self.assertIsInstance(prepared_request, PreparedAnalysis)

                analysis_outcome = await analysis_session.execute(
                    prepared_request,
                    report_condition=self.execution_condition
                )

                public_report = json.loads(analysis_outcome.result.content)

                self.assertEqual(
                    scientific_request,
                    self.scientific_provider.inference.call_args.kwargs["scientific_input"]
                )

                self.assertEqual(output_settings, public_report["output"])
                self.assertEqual(None if verbosity == "low" else ["CC"], public_report["source_smiles"])

                self.assertEqual(
                    self.reference_report.runtime if verbosity == "max" else None,
                    public_report["runtime"]
                )

                self.assertEqual(asdict(self.reference_report)["models"], public_report["models"])
                expected_sites = [SitePrediction("atom", [1], expected_shift), SitePrediction("atom", [2], 0.0)]

                expected_entry = replace(
                    reference_entry,
                    nuclei=[replace(reference_entry.nuclei[0], sites=expected_sites)]
                )

                self.assertEqual([asdict(expected_entry)], public_report["entries"])
                self.assertEqual("0.0", str(public_report["entries"][0]["nuclei"][0]["sites"][1]["shift_ppm"]))
                self.assertEqual(-0.0123456789, reference_entry.nuclei[0].sites[0].shift_ppm)
