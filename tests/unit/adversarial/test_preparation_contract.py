"""Awkward source graphs and admission failures must preserve their actual scope."""

from unittest.mock import patch

from scientific_cases import PreparationCase, work_limits
import input as preparation
from provider_core.contribution_errors import ScientificRejection
from wire import PredictionEntry, PredictionRequest


class PreparationBoundaryTests(PreparationCase):
    def test_removed_explicit_hydrogen_keeps_its_source_parent_relationship(self):
        graph = self.graph("[H:80][O:6][CH3:7]")
        by_source = {atom.source_atom_index: atom for atom in graph.result.atoms}

        self.assertEqual(set(by_source), {1, 2})
        self.assertEqual(by_source[1].source_atom_map, 6)
        self.assertEqual(by_source[1].source_hydrogen_indices, [0])
        self.assertEqual(by_source[2].source_hydrogen_indices, [])
        self.assertEqual(graph.hydrogen_counts, [1, 3])

    def test_retained_isotopic_hydrogen_never_shifts_source_indices(self):
        graph = self.graph("[2H:88][C:4]([H:9])([H:10])[O:12][H:11]")
        by_source = {atom.source_atom_index: atom for atom in graph.result.atoms}

        self.assertEqual(set(by_source), {0, 1, 4})
        self.assertEqual((by_source[0].element, by_source[0].isotope, by_source[0].source_atom_map), ("H", 2, 88))
        self.assertEqual(by_source[1].source_hydrogen_indices, [2, 3])
        self.assertEqual(by_source[4].source_hydrogen_indices, [5])

    def test_duplicate_caller_atom_maps_are_not_used_as_unique_output_references(self):
        graph = self.graph("[CH3:7][CH2:7][OH:7]")

        self.assertEqual([atom.source_atom_map for atom in graph.result.atoms], [7, 7, 7])
        self.assertEqual(len({atom.atom_ref for atom in graph.result.atoms}), 3)

    def test_no_bond_graph_has_an_explicit_rejection_between_valid_neighbors(self):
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

        self.assertEqual(entries[1].status, "rejected")
        self.assertEqual(entries[1].rejection_code, "no_bonds")
        self.assertEqual([graph.result.occurrence for graph in graphs], [0, 2])

    def test_native_cip_failure_is_a_limitation_not_a_lost_entry(self):
        original = preparation.rdkit_cip_dump.featurize

        def incomplete(smiles):
            return (*original(smiles)[:-1], 1)

        with patch.object(preparation.rdkit_cip_dump, "featurize", side_effect=incomplete):
            graph = self.graph("CCO")

        self.assertEqual(graph.result.status, "predicted")
        self.assertTrue(any(("CIP" in warning) for warning in graph.result.limitations))

    def test_unexpected_feature_failure_is_not_relabelled_as_invalid_molecule(self):
        failure = RuntimeError("native allocation failed")

        with patch.object(preparation.rdkit_cip_dump, "featurize", side_effect=failure):
            with self.assertRaises(RuntimeError) as caught:
                self.graph("CCO")

        self.assertIs(caught.exception, failure)

    def test_aggregate_work_refusals_precede_dense_positional_encoding(self):
        request = PredictionRequest([PredictionEntry("CCCC", ["13C", "1H"])])

        cases = [
            dict(max_total_nodes=3),
            dict(max_preparation_work=63),
            dict(max_attention_pairs=31),
            dict(max_result_bytes=100),
        ]

        for changes in cases:
            with self.subTest(limits=changes):
                with patch.object(preparation, "_rwse_and_spd") as encode:
                    with self.assertRaises(ScientificRejection):
                        preparation.prepare_request(request, work_limits(**changes))

                    encode.assert_not_called()
