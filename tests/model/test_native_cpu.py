"""Compare real checkpoints with independently built native stores and predictors."""

import importlib.util
import json
import resource
import tempfile
import time
import tomllib
from pathlib import Path
from types import ModuleType
from unittest import TestCase

import numpy as np
import torch
from prediction import Predictor
from wire import PredictionEntry, PredictionRequest, WorkLimits


def source_module(*, module_name: str, reference_file_path: Path) -> ModuleType:
    """Keep independently loaded native references separate from adapter imports."""
    module_specification = importlib.util.spec_from_file_location(module_name, reference_file_path)
    reference_module = importlib.util.module_from_spec(module_specification)

    module_specification.loader.exec_module(reference_module)

    return reference_module


class NativeCPUChecks(TestCase):
    """Compare CPU references and work bounds with all six checkpoints resident."""

    def test_six_checkpoints_match_native_cpu_routes(self) -> None:
        """Exercise every route and its admitted boundary without reloading models."""
        qualification_started_at = time.monotonic()

        torch.set_num_threads(2)

        with Path("/config/provider.toml").open("rb") as provider_configuration_file:
            provider_configuration = tomllib.load(provider_configuration_file)

        with Path(provider_configuration["model"]["release_file"]).open("rb") as release_selection_file:
            selected_models = tomllib.load(release_selection_file)["models"]

        work_limits = WorkLimits(32, 4096, 128, 128, 1024, 8388608, 1048576, 786432, 8)
        predictor = Predictor(models=selected_models, directory="/checkpoints", device="cpu", limits=work_limits)

        self.addCleanup(predictor.close)
        predictor.load()
        smiles = ["COc1ccc(F)cc1", "CP(C)(C)=O", "B(O)(O)O", "C[Si](C)(C)C"]
        nuclei = [selected_model["nucleus"] for selected_model in selected_models]

        prediction_request = PredictionRequest(
            [
                PredictionEntry(source_smiles, nuclei, "CDCl3", str(occurrence_index))
                for (occurrence_index, source_smiles) in enumerate(smiles)
            ]
        )

        prediction_report = predictor.predict(prediction_request)

        self.assertEqual(6, len(prediction_report.models))
        self.assertTrue(all((model_identity.precision == "cpu-fp32") for model_identity in prediction_report.models))

        native_predictor = source_module(
            module_name="native_prediction_reference",
            reference_file_path=Path("/reference/simply2d/predict.py")
        )

        native_heteronuclear = source_module(
            module_name="native_hetero_reference",
            reference_file_path=Path("/reference/training/heteronuclei/train_het.py"),
        )

        with tempfile.TemporaryDirectory() as reference_directory:
            store_path = native_predictor.build_store(
                smiles,
                dict.fromkeys(smiles, "CDCl3"),
                Path(reference_directory),
                procs=1
            )

            # The publisher's complete C/H predictor owns its preparation, loading,
            # packing and normalization. Expected values never come from this adapter.
            native_shifts_by_nucleus = {}

            for checkpoint_declaration in selected_models[:2]:
                native_shifts_by_nucleus[checkpoint_declaration["nucleus"]] = native_predictor.predict(
                    Path("/checkpoints") / Path(checkpoint_declaration["member"]).name,
                    store_path,
                    device="cpu",
                    batch=8,
                )

            from graphgps_het import collate, load_pe
            from store import Store

            native_graph_store = Store("cpu", str(store_path), "split.npy")
            native_smiles = (store_path / "smiles.txt").read_text().split("\n")
            native_batch = collate(native_graph_store, load_pe(str(store_path)), np.arange(len(native_smiles)), "cpu")

            native_graph_inputs = tuple(
                native_batch[input_name]
                for input_name in ("nf", "rwse", "src", "dst", "ef", "slot", "batch", "spd_idx", "pad_mask", "B", "N")
            )

            # The published hetero script is CUDA-only. Its CPU reference here
            # preserves FP32 weights, encoder/head/normalization and grouping;
            # this establishes CPU port parity, not CUDA BF16 equivalence.
            for checkpoint_declaration in selected_models[2:]:
                (native_encoder, native_checkpoint) = native_heteronuclear.load_trunk(
                    Path("/checkpoints") / Path(checkpoint_declaration["member"]).name,
                    "cpu"
                )

                native_encoder.eval()

                native_prediction_head = native_heteronuclear.make_head(
                    native_checkpoint["dims"]["hid"],
                    native_checkpoint["dims"]["pred_hid"]
                )

                native_prediction_head.load_state_dict(native_checkpoint["head"])
                native_prediction_head.eval()

                with torch.inference_mode():
                    node_embeddings = native_encoder.encode(
                        *native_graph_inputs,
                        solvent=native_batch.get("solvent")
                        if native_checkpoint["dims"].get("solvent", False)
                        else None,
                    )

                    native_node_shifts = (
                        native_prediction_head(node_embeddings.float()).reshape(-1) * native_checkpoint["head_y_std"]
                        + native_checkpoint["head_y_mean"]
                    ).numpy()

                native_shifts_by_nucleus[checkpoint_declaration["nucleus"]] = {}

                for (occurrence_index, source_smiles) in enumerate(native_smiles):
                    native_shifts_by_nucleus[checkpoint_declaration["nucleus"]][source_smiles] = native_node_shifts[
                        native_graph_store.nptr[occurrence_index] : native_graph_store.nptr[occurrence_index + 1]
                    ]

                del native_encoder, native_prediction_head, native_checkpoint

            for (source_smiles, entry_report) in zip(smiles, prediction_report.entries, strict=True):
                self.assertEqual("predicted", entry_report.status)

                for nucleus_report in entry_report.nuclei:
                    if nucleus_report.nucleus == "13C":
                        dense = native_shifts_by_nucleus["13C"][source_smiles]["c13"]
                    elif nucleus_report.nucleus == "1H":
                        dense = native_shifts_by_nucleus["1H"][source_smiles]["h1"]
                    else:
                        dense = native_shifts_by_nucleus[nucleus_report.nucleus][source_smiles]

                    for site in nucleus_report.sites:
                        source_atom_indices = [
                            entry_report.atoms[atom_ref - 1].source_atom_index
                            for atom_ref in site.atom_refs
                        ]

                        reference_shift_ppm = float(np.asarray(dense)[source_atom_indices].mean())

                        np.testing.assert_allclose(
                            site.shift_ppm,
                            reference_shift_ppm,
                            atol=2e-4,
                            rtol=1e-5,
                            err_msg=f"Cannot match native CPU shifts for {nucleus_report.nucleus=}, {source_smiles=}, {source_atom_indices=}.",
                        )

            # Loaded model objects survive a second collection; input conditions
            # and duplicates remain independent after size-based work ordering.
            resident_model_ids = {
                nucleus: id(resident_model["model"])
                for (nucleus, resident_model) in predictor.loaded.items()
            }

            repeated_report = predictor.predict(
                PredictionRequest(
                    [
                        prediction_request.entries[0],
                        PredictionEntry("invalid", nuclei),
                        PredictionEntry(smiles[0], nuclei, "DMSO-d6", "0"),
                        prediction_request.entries[0],
                    ]
                )
            )

            self.assertEqual(
                [
                    entry_report.status
                    for entry_report in repeated_report.entries
                ],
                ["predicted", "rejected", "predicted", "predicted"],
            )

            self.assertEqual(repeated_report.entries[0].nuclei, repeated_report.entries[3].nuclei)
            self.assertEqual([entry_report.occurrence for entry_report in repeated_report.entries], [0, 1, 2, 3])

            self.assertEqual(
                resident_model_ids,
                {
                    nucleus: id(resident_model["model"])
                    for (nucleus, resident_model) in predictor.loaded.items()
                },
            )

            # Exercise admitted large graphs with all resident routes. A fourth
            # 128-node entry exceeds the conservative complete-report reserve.
            large_graph_report = predictor.predict(
                PredictionRequest([
                    PredictionEntry("C" * 128, nuclei, "CDCl3")
                    for _ in range(3)
                ])
            )

            self.assertTrue(all((entry_report.status == "predicted") for entry_report in large_graph_report.entries))

            self.assertTrue(
                all(
                    (nucleus_outcome.status != "model_failed")
                    for entry_report in large_graph_report.entries
                    for nucleus_outcome in entry_report.nuclei
                )
            )

            boundary_shapes = [[128] + [96] * 7, [32] * 32]

            for graph_node_counts in boundary_shapes:
                bounded = predictor.predict(
                    PredictionRequest(
                        [
                            PredictionEntry("C" * graph_node_count, ["13C", "1H"], "CDCl3")
                            for graph_node_count in graph_node_counts
                        ]
                    )
                )

                self.assertEqual([len(entry_report.atoms) for entry_report in bounded.entries], graph_node_counts)

                self.assertTrue(
                    all(
                        (nucleus_outcome.status == "predicted")
                        for entry_report in bounded.entries
                        for nucleus_outcome in entry_report.nuclei
                    )
                )

            print(
                json.dumps(
                    {
                        "phase": "native-cpu-parity",
                        "runtime": prediction_report.runtime,
                        "models": [
                            {"nucleus": model_identity.nucleus, "sha256": model_identity.sha256}
                            for model_identity in prediction_report.models
                        ],
                        "large_graphs": [
                            len(entry_report.atoms)
                            for entry_report in large_graph_report.entries
                        ],
                        "boundary_graph_shapes": boundary_shapes,
                        "elapsed_seconds": time.monotonic() - qualification_started_at,
                        "qualification_process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    }
                ),
                flush=True,
            )
