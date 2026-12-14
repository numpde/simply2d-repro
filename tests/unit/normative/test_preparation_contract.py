"""Native preparation must preserve occurrence, conditions and molecular identity."""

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
    def test_native_imports_cannot_shadow_provider_predictor(self) -> None:
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "from simply2d import rdkit_cip_dump; from prediction import Predictor",
            ],
            check=True,
        )

    def test_repeated_labels_and_structures_keep_independent_solvents_and_occurrences(self) -> None:
        request = PredictionRequest(
            [
                PredictionEntry("COc1ccc(F)cc1", ["13C", "1H", "19F"], "CDCl3", "candidate-7"),
                PredictionEntry("this is not SMILES", ["13C"], entry_id="candidate-7"),
                PredictionEntry("COc1ccc(F)cc1", ["19F", "13C"], "DMSO-d6", "candidate-7"),
                PredictionEntry("CC", ["1H"]),
            ]
        )

        (entries, graphs, batches) = preparation.prepare_request(request, self.limits)
        results = [(entry.result if isinstance(entry, preparation.Graph) else entry) for entry in entries]

        self.assertEqual([result.occurrence for result in results], [0, 1, 2, 3])
        self.assertEqual([result.status for result in results], ["predicted", "rejected", "predicted", "predicted"])
        self.assertEqual([g.result.normalized_solvent for g in graphs], ["CDCl3", "DMSO-d6", "unknown"])
        self.assertEqual([g.result.entry_id for g in graphs], ["candidate-7", "candidate-7", None])

        for (nucleus, occurrences) in {"13C": [0, 2], "1H": [0, 3], "19F": [0, 2]}.items():
            with self.subTest(nucleus=nucleus):
                actual = [graphs[i].result.occurrence for batch in batches[nucleus] for i in batch]

                self.assertCountEqual(actual, occurrences)

                for batch in batches[nucleus]:
                    self.assertEqual(list(batch), sorted(batch), "Native edge remapping needs sorted graph IDs")

    def test_solvent_tokens_keep_native_unknown_other_and_mixture_meanings(self) -> None:
        cases = [
            (None, "unknown"),
            ("unreported", "unknown"),
            ("CDCl₃", "CDCl3"),
            ("CDCl3, TMS", "CDCl3"),
            ("CDCl3 + CD3OD", "other"),
            ("toluene-d8", "other"),
            ("DMSO-d6", "DMSO-d6"),
        ]

        for (supplied, expected) in cases:
            with self.subTest(solvent=supplied):
                result = self.graph("CO", solvent=supplied).result

                self.assertEqual(result.solvent, supplied)
                self.assertEqual(result.normalized_solvent, expected)

    def test_caller_maps_do_not_change_native_features_or_symmetry(self) -> None:
        plain = self.graph("CCO")
        mapped = self.graph("[CH3:901][CH2:44][OH:7]")

        for (actual, expected) in zip(mapped.features[2:8], plain.features[2:8], strict=True):
            np.testing.assert_array_equal(actual, expected)

        self.assertEqual(mapped.ranks, plain.ranks)
        self.assertEqual([a.source_atom_map for a in mapped.result.atoms], [901, 44, 7])
        self.assertEqual([a.source_atom_index for a in mapped.result.atoms], [0, 1, 2])
        parsed = Chem.MolFromSmiles(mapped.result.mapped_smiles)

        self.assertEqual({a.GetAtomMapNum() for a in parsed.GetAtoms()}, {a.atom_ref for a in mapped.result.atoms})

    def test_native_canonical_features_and_cip_status_survive_preparation(self) -> None:
        smiles = "N[C@@H](C)C(=O)O"
        graph = self.graph(smiles)

        rdkit_cip_dump._init("canonical")
        native = rdkit_cip_dump.featurize(smiles)

        for (actual, expected) in zip(graph.features[2:8], native[2:8], strict=True):
            np.testing.assert_array_equal(actual, expected)

        self.assertEqual(graph.features[-1], native[-1])

    def test_disconnected_components_and_native_distance_codes_are_retained(self) -> None:
        graph = self.graph("CC.O")

        self.assertEqual([a.element for a in graph.result.atoms], ["C", "C", "O"])
        (store, pe) = preparation.native_store([graph, self.graph("CC")], "cpu")

        self.assertEqual(pe["rwse"].dtype, np.float16)
        batch = collate(store, pe, np.array([0, 1]), "cpu")

        self.assertEqual([[21, 1, 20], [1, 21, 20], [20, 20, 21]], batch["spd_idx"][0].tolist())
        self.assertEqual([[21, 1, 22], [1, 21, 22], [22, 22, 22]], batch["spd_idx"][1].tolist())
        np.testing.assert_array_equal(batch["rwse"].numpy(), pe["rwse"].astype(np.float32))
        self.assertFalse(batch["mask"].any().item(), "Prediction must not select benchmark labels")
