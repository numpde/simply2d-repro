"""Trustworthy results require complete numerical shapes and finite site values."""

import json
from dataclasses import asdict
from unittest.mock import Mock

import numpy as np
import torch
from prediction import site_report
from provider_core.contribution_errors import ScientificRejection
from scientific_cases import PredictionCase, work_limits
from wire import PredictionEntry, PredictionRequest


class PredictionBoundaryTests(PredictionCase):
    """Reject untrustworthy numerical output while preserving operational failure."""

    def test_nonfinite_target_shifts_cannot_be_successful_predictions(self) -> None:
        """NaN and either infinity invalidate the affected target's site report."""
        prepared_graph = self.prepare_graph("CCO", ["13C"])

        for nonfinite_shift in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(nonfinite_shift=nonfinite_shift):
                carbon_report = site_report(
                    prepared_graph,
                    "13C",
                    "carbon",
                    np.array([nonfinite_shift, 1.0, 2.0], dtype=np.float32),
                )

                self.assertEqual("model_failed", carbon_report.status)
                self.assertEqual([], carbon_report.sites)

    def test_finite_predictions_are_not_clipped_to_benchmark_scoring_ranges(self) -> None:
        """Evaluation cutoffs must not silently clip finite model predictions."""
        prepared_graph = self.prepare_graph("CF", ["19F"])

        fluorine_report = site_report(
            prepared_graph,
            "19F",
            "symmetry_group",
            np.array([0.0, 10000.125], dtype=np.float32),
        )

        self.assertEqual("predicted", fluorine_report.status)
        self.assertEqual(10000.125, fluorine_report.sites[0].shift_ppm)

    def test_nonfinite_group_reduction_is_not_reported_as_a_successful_site(self) -> None:
        """Finite atom outputs can still overflow during a symmetry-group reduction."""
        prepared_graph = self.prepare_graph("C(F)(F)Cl", ["19F"])
        largest_finite_shift = np.finfo(np.float32).max

        with np.errstate(over="ignore"):
            fluorine_report = site_report(
                prepared_graph,
                "19F",
                "symmetry_group",
                np.array([0.0, largest_finite_shift, largest_finite_shift, 0.0], dtype=np.float32),
            )

        if fluorine_report.status == "predicted":
            group_shifts_ppm = [site_prediction.shift_ppm for site_prediction in fluorine_report.sites]

            self.assertTrue(
                all(
                    np.isfinite(group_shift)
                    for group_shift in group_shifts_ppm
                ),
                f"Cannot publish {group_shifts_ppm=}: a symmetry-group mean is nonfinite.",
            )
        else:
            self.assertEqual("model_failed", fluorine_report.status)

    def test_short_or_extra_model_output_cannot_publish_a_trustworthy_report(self) -> None:
        """A graph with two nodes requires exactly two numerical model outputs."""
        prediction_request = PredictionRequest([PredictionEntry("CO", ["13C"])])
        expected_node_count = 2

        for node_shifts in ([1.0], [1.0, 2.0, 3.0]):
            returned_node_count = len(node_shifts)

            with self.subTest(returned_node_count=returned_node_count):
                self.predictor.loaded["13C"]["model"] = Mock(return_value=torch.tensor(node_shifts))

                with self.assertRaises(
                    (ValueError, RuntimeError, IndexError),
                    msg=f"Cannot publish {returned_node_count=} for {expected_node_count=}: one shift per node is required.",
                ):
                    self.predictor.predict(prediction_request)

    def test_unexpected_model_exception_remains_operational_and_does_not_replay(self) -> None:
        """Device loss must retain its original exception without another forward call."""
        device_loss_error = RuntimeError("device lost during forward")
        carbon_model = Mock(side_effect=device_loss_error)
        self.predictor.loaded["13C"]["model"] = carbon_model

        with self.assertRaises(RuntimeError) as prediction_error:
            self.predictor.predict(PredictionRequest([PredictionEntry("CC", ["13C"])]))

        self.assertIs(device_loss_error, prediction_error.exception)
        carbon_model.assert_called_once()

    def test_admission_rejection_envelopes_obey_the_result_budget_too(self) -> None:
        """A bounded refusal cannot echo caller labels into an oversized result."""
        self.predictor.limits = work_limits(max_result_bytes=12000)
        caller_entry_id = "candidate-" + "x" * 20000
        prediction_request = PredictionRequest([PredictionEntry("CC", ["13C"], entry_id=caller_entry_id)])

        try:
            prediction_report = self.predictor.predict(prediction_request)
        except ScientificRejection:
            prediction_report = None

        if prediction_report is not None:
            self.assertEqual(caller_entry_id, prediction_report.entries[0].entry_id)

            encoded_report = (
                json
                .dumps(
                    asdict(prediction_report),
                    ensure_ascii=True,
                    allow_nan=False,
                    separators=(",", ":"),
                )
                .encode()
            )

            result_byte_count = len(encoded_report)
            result_byte_limit = self.predictor.limits.max_result_bytes

            self.assertLessEqual(
                result_byte_count,
                result_byte_limit,
                f"Cannot publish {result_byte_count=} above {result_byte_limit=}: refusals share the result allowance.",
            )

        self.assertTrue(
            all(
                (not numerical_model.executed_routes)
                for numerical_model in self.models_by_nucleus.values()
            ),
            "Cannot refuse admission after executing a numerical model.",
        )
