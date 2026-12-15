"""Structured requests and reports retain their typed SDK contract."""

import json
from dataclasses import asdict, replace
from hashlib import sha256
from unittest.mock import Mock

from application import Session
from provider_core.analysis import AnalysisSuccess, PreparedAnalysis
from session_cases import SessionCase
from wire import PredictionEntry, PredictionRequest, SitePrediction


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
        self.assertEqual("simply2d.prediction.v2", analysis_outcome.result.format)
        decoded_report = json.loads(analysis_outcome.result.content)

        self.assertEqual(analysis_outcome.result.format, decoded_report["schema_id"])
        self.assertEqual({"verbosity": "medium", "shift_significant_digits": 4}, decoded_report["output"])
        self.assertEqual(["CC"], decoded_report["source_smiles"])
        self.assertEqual(asdict(self.reference_report)["entries"], decoded_report["entries"])
        self.assertEqual(asdict(self.reference_report)["models"], decoded_report["models"])
        self.assertIsNone(decoded_report["runtime"])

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
                analysis_session = Session(self.scientific_provider, load_reporting=lambda: self.reporting_settings)

                self.addAsyncCleanup(analysis_session.retire)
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

    async def test_each_new_session_captures_reporting_once(self) -> None:
        """Execution uses the reporting settings captured when its session was created."""
        load_reporting_settings = Mock(return_value=self.reporting_settings)
        analysis_session = Session(self.scientific_provider, load_reporting=load_reporting_settings)

        self.addAsyncCleanup(analysis_session.retire)
        prepared_request = await self.prepare_specification(analysis_session=analysis_session)

        await analysis_session.execute(prepared_request, report_condition=self.execution_condition)
        load_reporting_settings.assert_called_once_with()
