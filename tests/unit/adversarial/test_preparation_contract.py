"""Awkward source graphs and admission failures must preserve their actual scope."""

from unittest.mock import patch

import input as preparation
from provider_core.contribution_errors import ScientificRejection
from scientific_cases import PreparationCase, work_limits
from wire import PredictionEntry, PredictionRequest


class PreparationBoundaryTests(PreparationCase):
    def test_removed_explicit_hydrogen_keeps_its_source_parent_relationship(self) -> None:
        graph = self.graph("[H:80][O:6][CH3:7]")
        by_source = {atom.source_atom_index: atom for atom in graph.result.atoms}

        self.assertEqual({1, 2}, set(by_source))
        self.assertEqual(6, by_source[1].source_atom_map)
        self.assertEqual([0], by_source[1].source_hydrogen_indices)
        self.assertEqual([], by_source[2].source_hydrogen_indices)
        self.assertEqual([1, 3], graph.hydrogen_counts)

    def test_retained_isotopic_hydrogen_never_shifts_source_indices(self) -> None:
        graph = self.graph("[2H:88][C:4]([H:9])([H:10])[O:12][H:11]")
        by_source = {atom.source_atom_index: atom for atom in graph.result.atoms}

        self.assertEqual({0, 1, 4}, set(by_source))
        self.assertEqual((by_source[0].element, by_source[0].isotope, by_source[0].source_atom_map), ("H", 2, 88))
        self.assertEqual([2, 3], by_source[1].source_hydrogen_indices)
        self.assertEqual([5], by_source[4].source_hydrogen_indices)

    def test_duplicate_caller_atom_maps_are_not_used_as_unique_output_references(self) -> None:
        graph = self.graph("[CH3:7][CH2:7][OH:7]")

        self.assertEqual([atom.source_atom_map for atom in graph.result.atoms], [7, 7, 7])
        self.assertEqual(3, len({atom.atom_ref for atom in graph.result.atoms}))

    def test_no_bond_graph_has_an_explicit_rejection_between_valid_neighbors(self) -> None:
        (entries, graphs, _) = preparation.prepare_request(
            PredictionRequest(
                [
                    PredictionEntry("CC", ["13C"]),
                    PredictionEntry("C", ["13C"]),
                    PredictionEntry("CO", ["13C"]),
                ]
            ),
            self.limits,
        )

        self.assertEqual("rejected", entries[1].status)
        self.assertEqual("no_bonds", entries[1].rejection_code)
        self.assertEqual([graph.result.occurrence for graph in graphs], [0, 2])

    def test_native_cip_failure_is_a_limitation_not_a_lost_entry(self) -> None:
        original = preparation.rdkit_cip_dump.featurize

        def incomplete(smiles: str) -> tuple:
            return (*original(smiles)[:-1], 1)

        with patch.object(preparation.rdkit_cip_dump, "featurize", side_effect=incomplete):
            graph = self.graph("CCO")

        self.assertEqual("predicted", graph.result.status)
        self.assertTrue(any(("CIP" in warning) for warning in graph.result.limitations))

    def test_unexpected_feature_failure_is_not_relabelled_as_invalid_molecule(self) -> None:
        failure = RuntimeError("native allocation failed")

        with patch.object(preparation.rdkit_cip_dump, "featurize", side_effect=failure):
            with self.assertRaises(RuntimeError) as caught:
                self.graph("CCO")

        self.assertIs(caught.exception, failure)

    def test_aggregate_work_refusals_precede_dense_positional_encoding(self) -> None:
        request = PredictionRequest([PredictionEntry("CCCC", ["13C", "1H"])])

        cases = [
            {'max_total_nodes': 3},
            {'max_preparation_work': 63},
            {'max_attention_pairs': 31},
            {'max_result_bytes': 100},
        ]

        for changes in cases:
            with self.subTest(limits=changes):
                with patch.object(preparation, "_rwse_and_spd") as encode:
                    with self.assertRaises(ScientificRejection):
                        preparation.prepare_request(request, work_limits(**changes))

                    encode.assert_not_called()
