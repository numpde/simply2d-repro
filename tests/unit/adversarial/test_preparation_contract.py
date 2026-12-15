"""Awkward source graphs and admission failures preserve their actual scope."""

from unittest.mock import patch

import input as preparation
from provider_core.contribution_errors import ScientificRejection
from scientific_cases import PreparationCase, work_limits
from wire import PredictionEntry, PredictionRequest


class PreparationBoundaryTests(PreparationCase):
    """Challenge atom correspondence and admission without replacing preparation."""

    def test_reserve_includes_escaped_source_smiles_even_for_rejected_entries(self) -> None:
        """The report can return exact inputs alongside a short per-entry rejection."""
        rejected_entry = PredictionEntry("☃" * 3000, ["13C"])
        prediction_request = PredictionRequest([PredictionEntry("CC", ["13C"]), rejected_entry])

        with self.assertRaises(ScientificRejection) as admission_refusal:
            preparation.prepare_request(prediction_request, work_limits(max_result_bytes=16000))

        self.assertEqual("result_limit", admission_refusal.exception.code)

    def test_removed_explicit_hydrogen_keeps_its_source_parent_relationship(self) -> None:
        """Removed source H indices remain attached to the surviving oxygen parent."""
        prepared_graph = self.prepare_graph("[H:80][O:6][CH3:7]")

        source_atom_references = {
            atom_reference.source_atom_index: atom_reference
            for atom_reference in prepared_graph.result.atoms
        }

        self.assertEqual({1, 2}, set(source_atom_references))
        self.assertEqual(6, source_atom_references[1].source_atom_map)
        self.assertEqual([0], source_atom_references[1].source_hydrogen_indices)
        self.assertEqual([], source_atom_references[2].source_hydrogen_indices)
        self.assertEqual([1, 3], prepared_graph.hydrogen_counts)

    def test_retained_isotopic_hydrogen_never_shifts_source_indices(self) -> None:
        """Retained deuterium and removed ordinary hydrogens keep distinct references."""
        prepared_graph = self.prepare_graph("[2H:88][C:4]([H:9])([H:10])[O:12][H:11]")

        source_atom_references = {
            atom_reference.source_atom_index: atom_reference
            for atom_reference in prepared_graph.result.atoms
        }

        self.assertEqual({0, 1, 4}, set(source_atom_references))

        self.assertEqual(
            ("H", 2, 88),
            (
                source_atom_references[0].element,
                source_atom_references[0].isotope,
                source_atom_references[0].source_atom_map,
            ),
        )

        self.assertEqual([2, 3], source_atom_references[1].source_hydrogen_indices)
        self.assertEqual([5], source_atom_references[4].source_hydrogen_indices)

    def test_duplicate_caller_atom_maps_are_not_used_as_unique_output_references(self) -> None:
        """Repeated caller labels cannot alias otherwise distinct reported atoms."""
        prepared_graph = self.prepare_graph("[CH3:7][CH2:7][OH:7]")

        self.assertEqual([7, 7, 7], [atom_reference.source_atom_map for atom_reference in prepared_graph.result.atoms])
        self.assertEqual(3, len({atom_reference.atom_ref for atom_reference in prepared_graph.result.atoms}))

    def test_no_bond_graph_has_an_explicit_rejection_between_valid_neighbors(self) -> None:
        """The no-bond occurrence is rejected without dropping its valid neighbors."""

        (prepared_entries, prepared_graphs, _) = preparation.prepare_request(
            PredictionRequest(
                [
                    PredictionEntry("CC", ["13C"]),
                    PredictionEntry("C", ["13C"]),
                    PredictionEntry("CO", ["13C"]),
                ]
            ),
            self.limits,
        )

        self.assertEqual("rejected", prepared_entries[1].status)
        self.assertEqual("no_bonds", prepared_entries[1].rejection_code)
        self.assertEqual([0, 2], [prepared_graph.result.occurrence for prepared_graph in prepared_graphs])

    def test_native_cip_failure_is_a_limitation_not_a_lost_entry(self) -> None:
        """Incomplete stereo labeling retains an otherwise usable graph with a warning."""
        native_featurizer = preparation.rdkit_cip_dump.featurize

        def incomplete_stereo_features(source_smiles: str) -> tuple:
            """Preserve native arrays while reporting its incomplete-CIP status."""

            return (*native_featurizer(source_smiles)[:-1], 1)

        with patch.object(preparation.rdkit_cip_dump, "featurize", side_effect=incomplete_stereo_features):
            prepared_graph = self.prepare_graph("CCO")

        self.assertEqual("predicted", prepared_graph.result.status)
        self.assertTrue(any(("CIP" in limitation) for limitation in prepared_graph.result.limitations))

    def test_unexpected_feature_failure_is_not_relabelled_as_invalid_molecule(self) -> None:
        """A native allocation error keeps its original operational exception."""
        allocation_error = RuntimeError("native allocation failed")

        with (
            patch.object(preparation.rdkit_cip_dump, "featurize", side_effect=allocation_error),
            self.assertRaises(RuntimeError) as preparation_error,
        ):
            self.prepare_graph("CCO")

        self.assertIs(allocation_error, preparation_error.exception)

    def test_aggregate_work_refusals_precede_dense_positional_encoding(self) -> None:
        """Each exceeded allowance must refuse before allocating dense encodings."""
        prediction_request = PredictionRequest([PredictionEntry("CCCC", ["13C", "1H"])])

        exceeded_allowances = [
            {"max_total_nodes": 3},
            {"max_preparation_work": 63},
            {"max_attention_pairs": 31},
            {"max_result_bytes": 100},
        ]

        for limit_overrides in exceeded_allowances:
            with (
                self.subTest(limit_overrides=limit_overrides),
                patch.object(preparation, "_rwse_and_spd") as positional_encoder,
            ):
                with self.assertRaises(ScientificRejection):
                    preparation.prepare_request(prediction_request, work_limits(**limit_overrides))

                positional_encoder.assert_not_called()
