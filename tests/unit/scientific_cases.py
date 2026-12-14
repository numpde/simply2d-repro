"""Real graph preparation and packing with controlled numerical model outputs."""

from pathlib import Path
from unittest import TestCase

import input as preparation
import torch
from prediction import Predictor
from wire import Nucleus, PredictionEntry, WorkLimits

type NativeGraphInputs = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
    int,
]


def work_limits(**limit_overrides: int) -> WorkLimits:
    """Set generous CPU allowances, overriding only the boundary under test."""

    configured_limits = {
        "max_entries": 32,
        "max_smiles_bytes": 4096,
        "max_source_atoms": 128,
        "max_graph_nodes": 128,
        "max_total_nodes": 1024,
        "max_preparation_work": 1000000,
        "max_attention_pairs": 1000000,
        "max_result_bytes": 786432,
        "batch_size": 2,
    }

    return WorkLimits(**(configured_limits | limit_overrides))


class PreparationCase(TestCase):
    """Prepare real native graphs without checkpoints or a running provider."""

    def setUp(self) -> None:
        """Give each case independent work allowances."""
        self.limits = work_limits()

    def prepare_graph(
        self,
        smiles: str,
        requested_nuclei: list[Nucleus] | None = None,
        *,
        solvent: str | None = None,
        entry_id: str | None = None,
    ) -> preparation.Graph:
        """Require admission while preserving explicitly supplied selections."""

        prediction_entry = PredictionEntry(
            smiles,
            ["13C", "1H"] if requested_nuclei is None else requested_nuclei,
            solvent=solvent,
            entry_id=entry_id,
        )

        prepared_graph = preparation.prepare_entry(prediction_entry, 0, self.limits)

        self.assertIsInstance(
            prepared_graph,
            preparation.Graph,
            f"Cannot prepare {smiles=}: {prepared_graph=} is a rejected entry.",
        )

        return prepared_graph


class NumericalPort:
    """Produce distinct forward and encoder sentinels for routing assertions."""

    def __init__(self, route_sentinel: float) -> None:
        """Retain route evidence without holding native batch tensors."""
        self.route_sentinel = route_sentinel
        self.executed_routes: list[str] = []
        self.condition_on_solvent = False

    def __call__(
        self,
        *graph_inputs: *NativeGraphInputs,
        solvent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return one forward sentinel per node, optionally conditioned by graph."""
        self.executed_routes.append("forward")
        node_features = graph_inputs[0]
        node_shifts = torch.full((len(node_features),), self.route_sentinel)

        if self.condition_on_solvent and (solvent is not None):
            graph_membership = graph_inputs[6]
            node_shifts = node_shifts + solvent[graph_membership] / 10

        return node_shifts

    def encode(
        self,
        *graph_inputs: *NativeGraphInputs,
        solvent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Make encoder output distinguishable from the carbon forward route."""
        self.executed_routes.append("encode")
        node_features = graph_inputs[0]
        node_embeddings = torch.full((len(node_features),), self.route_sentinel + 100)

        if self.condition_on_solvent and (solvent is not None):
            graph_membership = graph_inputs[6]
            node_embeddings = node_embeddings + solvent[graph_membership] / 10

        return node_embeddings[:, None]


class PredictionCase(PreparationCase):
    """Exercise real collection assembly with a distinct model for each nucleus."""

    def setUp(self) -> None:
        """Choose sentinel and normalization pairs that expose route swaps."""
        super().setUp()

        nucleus_routes = [
            ("13C", "carbon"),
            ("1H", "hydrogen"),
            ("19F", "symmetry_group"),
            ("31P", "symmetry_group"),
            ("11B", "symmetry_group"),
            ("29Si", "symmetry_group"),
        ]

        self.predictor = Predictor(
            models=[
                {"nucleus": nucleus, "route": prediction_route}
                for (nucleus, prediction_route) in nucleus_routes
            ],
            directory=Path("unused-checkpoints"),
            device="cpu",
            limits=self.limits,
        )

        self.models_by_nucleus: dict[str, NumericalPort] = {}
        self.expected_shifts_ppm: dict[str, float] = {}

        for (nucleus_position, (nucleus, prediction_route)) in enumerate(nucleus_routes):
            numerical_model = NumericalPort(float(nucleus_position + 1))
            self.models_by_nucleus[nucleus] = numerical_model

            self.predictor.loaded[nucleus] = {
                "model": numerical_model,
                "head": lambda node_embeddings: node_embeddings + 10,
                "checkpoint": {"y_mean": 3.25, "y_std": 2.0, "head_y_mean": -5.5, "head_y_std": 3.0},
                "solvent": True,
            }

            self.expected_shifts_ppm[nucleus] = (
                (nucleus_position + 1) * 2 + 3.25
                if prediction_route == "carbon"
                else (nucleus_position + 111) * 3 - 5.5
            )
