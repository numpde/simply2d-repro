"""Native preparation preserves occurrence, conditions and molecular identity."""

import subprocess
import sys

import input as preparation
import numpy as np
from rdkit import Chem
from scientific_cases import PreparationCase
from simply2d import rdkit_cip_dump
from simply2d.graphgps_het import collate
from wire import PredictionEntry, PredictionRequest


class PreparationContractTests(PreparationCase):
    """Check native features and correspondence independently of model execution."""

    def test_native_imports_cannot_shadow_provider_predictor(self) -> None:
        """Exercise native-first import order in a fresh interpreter."""

        subprocess.run(
            [sys.executable, "-B", "-c", "from simply2d import rdkit_cip_dump; from prediction import Predictor"],
            check=True,
        )

    def test_repeated_labels_and_structures_keep_independent_solvents_and_occurrences(self) -> None:
        """A rejected neighbor must not merge equal labels or equal structures."""

        prediction_request = PredictionRequest(
            [
                PredictionEntry("COc1ccc(F)cc1", ["13C", "1H", "19F"], "CDCl3", "candidate-7"),
                PredictionEntry("this is not SMILES", ["13C"], entry_id="candidate-7"),
                PredictionEntry("COc1ccc(F)cc1", ["19F", "13C"], "DMSO-d6", "candidate-7"),
                PredictionEntry("CC", ["1H"]),
            ]
        )

        (prepared_entries, prepared_graphs, nucleus_batches) = preparation.prepare_request(
            prediction_request,
            self.limits
        )

        entry_reports = [
            (prepared_entry.result if isinstance(prepared_entry, preparation.Graph) else prepared_entry)
            for prepared_entry in prepared_entries
        ]

        self.assertEqual([0, 1, 2, 3], [entry_report.occurrence for entry_report in entry_reports])

        self.assertEqual(
            ["predicted", "rejected", "predicted", "predicted"],
            [
                entry_report.status
                for entry_report in entry_reports
            ],
        )

        self.assertEqual(
            ["CDCl3", "DMSO-d6", "unknown"],
            [
                prepared_graph.result.normalized_solvent
                for prepared_graph in prepared_graphs
            ],
        )

        self.assertEqual(
            ["candidate-7", "candidate-7", None],
            [
                prepared_graph.result.entry_id
                for prepared_graph in prepared_graphs
            ],
        )

        for (nucleus, expected_occurrences) in {"13C": [0, 2], "1H": [0, 3], "19F": [0, 2]}.items():
            with self.subTest(nucleus=nucleus):
                batched_occurrences = [
                    prepared_graphs[graph_index].result.occurrence
                    for graph_indices in nucleus_batches[nucleus]
                    for graph_index in graph_indices
                ]

                self.assertCountEqual(expected_occurrences, batched_occurrences)

                for graph_indices in nucleus_batches[nucleus]:
                    self.assertEqual(
                        sorted(graph_indices),
                        list(graph_indices),
                        f"Cannot remap native edges with unsorted {graph_indices=}.",
                    )

    def test_solvent_tokens_keep_native_unknown_other_and_mixture_meanings(self) -> None:
        """Token normalization must preserve reported text and distinguish mixtures."""

        solvent_normalizations = [
            (None, "unknown"),
            ("unreported", "unknown"),
            ("CDCl₃", "CDCl3"),
            ("CDCl3, TMS", "CDCl3"),
            ("CDCl3 + CD3OD", "other"),
            ("toluene-d8", "other"),
            ("DMSO-d6", "DMSO-d6"),
        ]

        for (reported_solvent, expected_solvent_class) in solvent_normalizations:
            with self.subTest(reported_solvent=reported_solvent):
                entry_report = self.prepare_graph("CO", solvent=reported_solvent).result

                self.assertEqual(reported_solvent, entry_report.solvent)
                self.assertEqual(expected_solvent_class, entry_report.normalized_solvent)

    def test_caller_maps_do_not_change_native_features_or_symmetry(self) -> None:
        """Caller labels survive as source facts without altering scientific features."""
        unmapped_graph = self.prepare_graph("CCO")
        caller_mapped_graph = self.prepare_graph("[CH3:901][CH2:44][OH:7]")

        for (mapped_feature_array, unmapped_feature_array) in zip(
            caller_mapped_graph.features[2:8],
            unmapped_graph.features[2:8],
            strict=True,
        ):
            np.testing.assert_array_equal(mapped_feature_array, unmapped_feature_array)

        self.assertEqual(unmapped_graph.ranks, caller_mapped_graph.ranks)

        self.assertEqual(
            [901, 44, 7],
            [
                atom_reference.source_atom_map
                for atom_reference in caller_mapped_graph.result.atoms
            ]
        )

        self.assertEqual(
            [0, 1, 2],
            [
                atom_reference.source_atom_index
                for atom_reference in caller_mapped_graph.result.atoms
            ]
        )

        interpreted_molecule = Chem.MolFromSmiles(caller_mapped_graph.result.mapped_smiles)

        self.assertEqual(
            {
                atom_reference.atom_ref
                for atom_reference in caller_mapped_graph.result.atoms
            },
            {
                interpreted_atom.GetAtomMapNum()
                for interpreted_atom in interpreted_molecule.GetAtoms()
            },
        )

    def test_native_canonical_features_and_cip_status_survive_preparation(self) -> None:
        """Compare adapter arrays with independently invoked canonical native features."""
        source_smiles = "N[C@@H](C)C(=O)O"
        prepared_graph = self.prepare_graph(source_smiles)

        rdkit_cip_dump._init("canonical")  # ruffer: ignore[ruff-SLF001] -- Native canonical-mode initializer.
        native_features = rdkit_cip_dump.featurize(source_smiles)

        for (prepared_feature_array, native_feature_array) in zip(
            prepared_graph.features[2:8],
            native_features[2:8],
            strict=True,
        ):
            np.testing.assert_array_equal(prepared_feature_array, native_feature_array)

        self.assertEqual(native_features[-1], prepared_graph.features[-1])

    def test_disconnected_components_and_native_distance_codes_are_retained(self) -> None:
        """Unreachable, self and padding codes remain distinct through real collation."""
        disconnected_graph = self.prepare_graph("CC.O")

        self.assertEqual(
            ["C", "C", "O"],
            [
                atom_reference.element
                for atom_reference in disconnected_graph.result.atoms
            ]
        )

        (native_store, positional_encodings) = preparation.native_store(
            [disconnected_graph, self.prepare_graph("CC")],
            "cpu",
        )

        self.assertEqual(np.float16, positional_encodings["rwse"].dtype)
        packed_batch = collate(native_store, positional_encodings, np.array([0, 1]), "cpu")

        self.assertEqual([[21, 1, 20], [1, 21, 20], [20, 20, 21]], packed_batch["spd_idx"][0].tolist())
        self.assertEqual([[21, 1, 22], [1, 21, 22], [22, 22, 22]], packed_batch["spd_idx"][1].tolist())
        np.testing.assert_array_equal(packed_batch["rwse"].numpy(), positional_encodings["rwse"].astype(np.float32))
        self.assertFalse(packed_batch["mask"].any().item(), "Prediction must not select benchmark labels.")
