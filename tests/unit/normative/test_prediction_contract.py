"""Distinct model sentinels exercise real packing, dispatch and site reporting."""

import numpy as np
from prediction import site_report
from scientific_cases import PredictionCase
from wire import PredictionEntry, PredictionRequest


class PredictionContractTests(PredictionCase):
    def test_all_six_nuclei_use_their_own_forward_or_encoder_head_and_normalization(self) -> None:
        nuclei = ["29Si", "1H", "13C", "11B", "31P", "19F"]

        result = self.predictor.predict(
            PredictionRequest(
                [
                    PredictionEntry("CC(O)(F)CP(=O)(O)O.B(O)O.C[Si](C)(C)C", nuclei),
                ]
            )
        )

        self.assertEqual(1, len(result.entries))
        entry = result.entries[0]

        self.assertEqual([outcome.nucleus for outcome in entry.nuclei], nuclei)
        elements = {atom.atom_ref: atom.element for atom in entry.atoms}

        for outcome in entry.nuclei:
            with self.subTest(nucleus=outcome.nucleus):
                self.assertEqual("predicted", outcome.status)
                self.assertTrue(outcome.sites)

                for site in outcome.sites:
                    self.assertAlmostEqual(site.shift_ppm, self.expected[outcome.nucleus], places=4)
                    self.assertTrue(set(site.atom_refs) <= elements.keys())

                    if outcome.nucleus == "1H":
                        self.assertEqual("attached_proton_mean", site.kind)
                        self.assertGreater(site.attached_hydrogens, 0)
                    else:
                        element = {"13C": "C", "19F": "F", "31P": "P", "11B": "B", "29Si": "Si"}[outcome.nucleus]

                        self.assertEqual({elements[ref] for ref in site.atom_refs}, {element})

                port = self.ports[outcome.nucleus]

                self.assertEqual(
                    [
                        call[0]
                        for call in port.calls
                    ],
                    ["forward" if outcome.nucleus == "13C" else "encode"]
                )

    def test_hydrogen_means_include_h_bearing_oxygen_nitrogen_and_sulfur(self) -> None:
        graph = self.graph("CO.CN.CS")
        outcome = site_report(graph, "1H", "hydrogen", np.arange(graph.size, dtype=np.float32))

        self.assertEqual(
            [
                (graph.result.atoms[site.atom_refs[0] - 1].element, site.attached_hydrogens)
                for site in outcome.sites
            ],
            [("C", 3), ("O", 1), ("C", 3), ("N", 2), ("C", 3), ("S", 1)],
        )

    def test_symmetry_groups_average_all_target_atoms_without_benchmark_labels(self) -> None:
        graph = self.graph("C(F)(F)Cl", ["19F"])

        outcome = site_report(
            graph,
            "19F",
            "symmetry_group",
            np.array([999.0, -120.0, -100.0, 999.0], dtype=np.float32)
        )

        self.assertEqual("predicted", outcome.status)
        self.assertEqual(1, len(outcome.sites))
        site = outcome.sites[0]

        self.assertEqual("symmetry_group", site.kind)
        self.assertEqual({2, 3}, set(site.atom_refs))
        self.assertEqual(-110.0, site.shift_ppm)

    def test_conditions_follow_duplicate_occurrences_through_size_sorting_and_rejection(self) -> None:
        self.ports["13C"].condition_on_solvent = True

        request = PredictionRequest(
            [
                PredictionEntry("CCCCO", ["13C"], "CDCl3", "same"),
                PredictionEntry("bad molecule", ["13C"], entry_id="same"),
                PredictionEntry("CC", ["13C"]),
                PredictionEntry("CCCCO", ["13C"], "DMSO-d6", "same"),
            ]
        )

        result = self.predictor.predict(request)

        self.assertEqual([entry.occurrence for entry in result.entries], [0, 1, 2, 3])

        self.assertEqual(
            [
                entry.status
                for entry in result.entries
            ],
            ["predicted", "rejected", "predicted", "predicted"]
        )

        for (occurrence, increment) in [(0, 0.2), (2, 0.0), (3, 0.4)]:
            for site in result.entries[occurrence].nuclei[0].sites:
                self.assertAlmostEqual(site.shift_ppm, self.expected["13C"] + increment, places=4)

        self.assertEqual([entry.entry_id for entry in result.entries], ["same", "same", None, "same"])

    def test_missing_target_elements_are_accounted_for_each_requested_nucleus(self) -> None:
        selected = ["19F", "31P", "11B", "29Si"]
        result = self.predictor.predict(PredictionRequest([PredictionEntry("CCO", selected)]))

        self.assertEqual(
            [
                (outcome.nucleus, outcome.status, outcome.sites)
                for outcome in result.entries[0].nuclei
            ],
            [
                (nucleus, "no_eligible_sites", [])
                for nucleus in selected
            ],
        )
