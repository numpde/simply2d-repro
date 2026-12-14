"""Small CPU cases; real preparation/packing, controlled numerical model ports."""

from pathlib import Path
from unittest import TestCase

import input as preparation
import torch
from prediction import Predictor
from wire import Nucleus, PredictionEntry, WorkLimits


def work_limits(**changes: int) -> WorkLimits:
    values = {
        'max_entries': 32,
        'max_smiles_bytes': 4096,
        'max_source_atoms': 128,
        'max_graph_nodes': 128,
        'max_total_nodes': 1024,
        'max_preparation_work': 1000000,
        'max_attention_pairs': 1000000,
        'max_result_bytes': 786432,
        'batch_size': 2,
    }

    return WorkLimits(**(values | changes))


class PreparationCase(TestCase):
    def setUp(self) -> None:
        self.limits = work_limits()

    def graph(self, smiles: str, nuclei: list[Nucleus] | None = None, **conditions: str | None) -> preparation.Graph:
        entry = PredictionEntry(smiles, nuclei or ["13C", "1H"], **conditions)
        graph = preparation.prepare_entry(entry, 0, self.limits)

        self.assertIsInstance(graph, preparation.Graph, graph)

        return graph


class NumericalPort:
    """Different forward/encoder values expose routing and normalization swaps."""

    def __init__(self, value: float) -> None:
        self.value = value
        self.calls = []
        self.condition_on_solvent = False

    def __call__(self, *graph_inputs: torch.Tensor | int, solvent: torch.Tensor | None = None) -> torch.Tensor:
        self.calls.append(("forward", graph_inputs, solvent))
        values = torch.full((len(graph_inputs[0]),), self.value)

        if self.condition_on_solvent and (solvent is not None):
            values = values + solvent[graph_inputs[6]] / 10

        return values

    def encode(self, *graph_inputs: torch.Tensor | int, solvent: torch.Tensor | None = None) -> torch.Tensor:
        self.calls.append(("encode", graph_inputs, solvent))
        values = torch.full((len(graph_inputs[0]),), self.value + 100)

        if self.condition_on_solvent and (solvent is not None):
            values = values + solvent[graph_inputs[6]] / 10

        return values[:, None]


class PredictionCase(PreparationCase):
    def setUp(self) -> None:
        super().setUp()

        routes = [
            ("13C", "carbon"),
            ("1H", "hydrogen"),
            ("19F", "symmetry_group"),
            ("31P", "symmetry_group"),
            ("11B", "symmetry_group"),
            ("29Si", "symmetry_group"),
        ]

        self.predictor = Predictor(
            models=[
                {'nucleus': n, 'route': r}
                for (n, r) in routes
            ],
            directory=Path("unused-checkpoints"),
            device="cpu",
            limits=self.limits,
        )

        self.ports = {}
        self.expected = {}

        for (index, (nucleus, route)) in enumerate(routes):
            port = NumericalPort(float(index + 1))
            self.ports[nucleus] = port

            # Head is an external numerical port; graph packing and reporting stay real.
            self.predictor.loaded[nucleus] = {
                "model": port,
                "head": lambda encoded: encoded + 10,
                "checkpoint": {"y_mean": 3.25, "y_std": 2.0, "head_y_mean": -5.5, "head_y_std": 3.0},
                "solvent": True,
            }

            self.expected[nucleus] = (index + 1) * 2 + 3.25 if route == "carbon" else (index + 111) * 3 - 5.5
