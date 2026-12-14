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
    def test_nonfinite_target_shifts_cannot_be_successful_predictions(self) -> None:
        graph = self.graph("CCO", ["13C"])

        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                outcome = site_report(graph, "13C", "carbon", np.array([value, 1.0, 2.0], dtype=np.float32))

                self.assertEqual("model_failed", outcome.status)
                self.assertEqual([], outcome.sites)

    def test_finite_predictions_are_not_clipped_to_benchmark_scoring_ranges(self) -> None:
        graph = self.graph("CF", ["19F"])
        outcome = site_report(graph, "19F", "symmetry_group", np.array([0.0, 10000.125], dtype=np.float32))

        self.assertEqual("predicted", outcome.status)
        self.assertEqual(10000.125, outcome.sites[0].shift_ppm)

    def test_nonfinite_group_reduction_is_not_reported_as_a_successful_site(self) -> None:
        graph = self.graph("C(F)(F)Cl", ["19F"])
        largest = np.finfo(np.float32).max

        with np.errstate(over="ignore"):
            outcome = site_report(
                graph,
                "19F",
                "symmetry_group",
                np.array([0.0, largest, largest, 0.0], dtype=np.float32)
            )

        if outcome.status == "predicted":
            self.assertTrue(
                all(
                    np.isfinite(site.shift_ppm)
                    for site in outcome.sites
                ),
                "A finite input array overflowed during the native group mean",
            )
        else:
            self.assertEqual("model_failed", outcome.status)

    def test_short_or_extra_model_output_cannot_publish_a_trustworthy_report(self) -> None:
        request = PredictionRequest([PredictionEntry("CO", ["13C"])])

        for values in ([1.0], [1.0, 2.0, 3.0]):
            with self.subTest(returned_nodes=len(values)):
                self.predictor.loaded["13C"]["model"] = Mock(return_value=torch.tensor(values))

                with self.assertRaises(
                    (ValueError, RuntimeError, IndexError),
                    msg="Every native graph node needs exactly one numerical output",
                ):
                    self.predictor.predict(request)

    def test_unexpected_model_exception_remains_operational_and_does_not_replay(self) -> None:
        failure = RuntimeError("device lost during forward")
        model = Mock(side_effect=failure)
        self.predictor.loaded["13C"]["model"] = model

        with self.assertRaises(RuntimeError) as caught:
            self.predictor.predict(PredictionRequest([PredictionEntry("CC", ["13C"])]))

        self.assertIs(caught.exception, failure)
        model.assert_called_once()

    def test_admission_rejection_envelopes_obey_the_result_budget_too(self) -> None:
        self.predictor.limits = work_limits(max_result_bytes=12000)
        label = "candidate-" + "x" * 20000
        request = PredictionRequest([PredictionEntry("CC", ["13C"], entry_id=label)])

        try:
            result = self.predictor.predict(request)
        except ScientificRejection:
            return

        self.assertEqual(result.entries[0].entry_id, label)
        encoded = json.dumps(asdict(result), ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode()

        self.assertLessEqual(
            len(encoded),
            self.predictor.limits.max_result_bytes,
            "The early refusal path bypassed the serialized result ceiling",
        )

        self.assertTrue(all((not port.calls) for port in self.ports.values()))
