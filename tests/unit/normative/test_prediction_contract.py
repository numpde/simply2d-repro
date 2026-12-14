"""Distinct model sentinels exercise real packing, dispatch and site reporting."""

import numpy as np
from prediction import site_report
from scientific_cases import PredictionCase
from wire import PredictionEntry, PredictionRequest


class PredictionContractTests(PredictionCase):
    """Verify route identity, site meaning and ordering at the scientific boundary."""

    def test_all_six_nuclei_use_their_own_forward_or_encoder_head_and_normalization(self) -> None:
        """A distinct sentinel for each route exposes shared encoders or swapped scaling."""
        requested_nuclei = ["29Si", "1H", "13C", "11B", "31P", "19F"]

        prediction_report = self.predictor.predict(
            PredictionRequest(
                [
                    PredictionEntry("CC(O)(F)CP(=O)(O)O.B(O)O.C[Si](C)(C)C", requested_nuclei),
                ]
            )
        )

        self.assertEqual(1, len(prediction_report.entries))
        entry_report = prediction_report.entries[0]

        self.assertEqual(requested_nuclei, [nucleus_report.nucleus for nucleus_report in entry_report.nuclei])
        referenced_elements = {atom_reference.atom_ref: atom_reference.element for atom_reference in entry_report.atoms}

        for nucleus_report in entry_report.nuclei:
            with self.subTest(nucleus=nucleus_report.nucleus):
                self.assertEqual("predicted", nucleus_report.status)
                self.assertTrue(nucleus_report.sites)

                for site_prediction in nucleus_report.sites:
                    self.assertAlmostEqual(
                        self.expected_shifts_ppm[nucleus_report.nucleus],
                        site_prediction.shift_ppm,
                        places=4,
                    )

                    self.assertTrue(set(site_prediction.atom_refs) <= referenced_elements.keys())

                    if nucleus_report.nucleus == "1H":
                        self.assertEqual("attached_proton_mean", site_prediction.kind)
                        self.assertGreater(site_prediction.attached_hydrogens, 0)
                    else:
                        target_element = {"13C": "C", "19F": "F", "31P": "P", "11B": "B", "29Si": "Si"}[
                            nucleus_report.nucleus
                        ]

                        self.assertEqual(
                            {target_element},
                            {
                                referenced_elements[atom_ref]
                                for atom_ref in site_prediction.atom_refs
                            },
                        )

                numerical_model = self.models_by_nucleus[nucleus_report.nucleus]

                self.assertEqual(
                    ["forward" if nucleus_report.nucleus == "13C" else "encode"],
                    numerical_model.executed_routes,
                )

    def test_hydrogen_means_include_h_bearing_oxygen_nitrogen_and_sulfur(self) -> None:
        """The H target includes heteroatom parents beyond a C-H-only benchmark."""
        prepared_graph = self.prepare_graph("CO.CN.CS")

        hydrogen_report = site_report(
            prepared_graph,
            "1H",
            "hydrogen",
            np.arange(prepared_graph.size, dtype=np.float32)
        )

        self.assertEqual(
            [("C", 3), ("O", 1), ("C", 3), ("N", 2), ("C", 3), ("S", 1)],
            [
                (
                    prepared_graph.result.atoms[site_prediction.atom_refs[0] - 1].element,
                    site_prediction.attached_hydrogens,
                )
                for site_prediction in hydrogen_report.sites
            ],
        )

    def test_symmetry_groups_average_all_target_atoms_without_benchmark_labels(self) -> None:
        """Equivalent fluorines contribute to one group mean without measured labels."""
        prepared_graph = self.prepare_graph("C(F)(F)Cl", ["19F"])

        fluorine_report = site_report(
            prepared_graph,
            "19F",
            "symmetry_group",
            np.array([999.0, -120.0, -100.0, 999.0], dtype=np.float32),
        )

        self.assertEqual("predicted", fluorine_report.status)
        self.assertEqual(1, len(fluorine_report.sites))
        fluorine_group = fluorine_report.sites[0]

        self.assertEqual("symmetry_group", fluorine_group.kind)
        self.assertEqual({2, 3}, set(fluorine_group.atom_refs))
        self.assertEqual(-110.0, fluorine_group.shift_ppm)

    def test_conditions_follow_duplicate_occurrences_through_size_sorting_and_rejection(self) -> None:
        """Batch reordering must preserve each repeated structure's own solvent."""
        self.models_by_nucleus["13C"].condition_on_solvent = True

        prediction_request = PredictionRequest(
            [
                PredictionEntry("CCCCO", ["13C"], "CDCl3", "same"),
                PredictionEntry("bad molecule", ["13C"], entry_id="same"),
                PredictionEntry("CC", ["13C"]),
                PredictionEntry("CCCCO", ["13C"], "DMSO-d6", "same"),
            ]
        )

        prediction_report = self.predictor.predict(prediction_request)

        self.assertEqual([0, 1, 2, 3], [entry_report.occurrence for entry_report in prediction_report.entries])

        self.assertEqual(
            ["predicted", "rejected", "predicted", "predicted"],
            [
                entry_report.status
                for entry_report in prediction_report.entries
            ],
        )

        for (entry_occurrence, solvent_shift_increment) in [(0, 0.2), (2, 0.0), (3, 0.4)]:
            for site_prediction in prediction_report.entries[entry_occurrence].nuclei[0].sites:
                self.assertAlmostEqual(
                    self.expected_shifts_ppm["13C"] + solvent_shift_increment,
                    site_prediction.shift_ppm,
                    places=4,
                )

        self.assertEqual(
            ["same", "same", None, "same"],
            [
                entry_report.entry_id
                for entry_report in prediction_report.entries
            ]
        )

    def test_missing_target_elements_are_accounted_for_each_requested_nucleus(self) -> None:
        """An absent target yields an explicit nucleus outcome instead of disappearing."""
        requested_nuclei = ["19F", "31P", "11B", "29Si"]
        prediction_report = self.predictor.predict(PredictionRequest([PredictionEntry("CCO", requested_nuclei)]))

        self.assertEqual(
            [
                (nucleus, "no_eligible_sites", [])
                for nucleus in requested_nuclei
            ],
            [
                (nucleus_report.nucleus, nucleus_report.status, nucleus_report.sites)
                for nucleus_report in prediction_report.entries[0].nuclei
            ],
        )
