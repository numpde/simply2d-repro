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


def source_module(*, module_name: str, source_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, source_path)
    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module


class NativeCPUChecks(TestCase):
    def test_six_checkpoints_match_native_cpu_routes(self) -> None:
        started = time.monotonic()

        torch.set_num_threads(2)

        with Path("/release.toml").open("rb") as source:
            selection = tomllib.load(source)["models"]

        limits = WorkLimits(32, 4096, 128, 128, 1024, 8388608, 1048576, 786432, 8)
        predictor = Predictor(models=selection, directory="/checkpoints", device="cpu", limits=limits)

        self.addCleanup(predictor.close)
        predictor.load()
        smiles = ["COc1ccc(F)cc1", "CP(C)(C)=O", "B(O)(O)O", "C[Si](C)(C)C"]
        nuclei = [model["nucleus"] for model in selection]
        request = PredictionRequest([PredictionEntry(smi, nuclei, "CDCl3", str(i)) for (i, smi) in enumerate(smiles)])
        actual = predictor.predict(request)

        self.assertEqual(6, len(actual.models))
        self.assertTrue(all((model.precision == "cpu-fp32") for model in actual.models))

        native = source_module(
            module_name="native_prediction_reference",
            source_path=Path("/reference/simply2d/predict.py")
        )

        hetero = source_module(
            module_name="native_hetero_reference",
            source_path=Path("/reference/training/heteronuclei/train_het.py")
        )

        with tempfile.TemporaryDirectory() as work:
            store_path = native.build_store(smiles, dict.fromkeys(smiles, "CDCl3"), Path(work), procs=1)

            # The publisher's complete C/H predictor owns its preparation, loading,
            # packing and normalization. Expected values never come from this adapter.
            references = {}

            for declaration in selection[:2]:
                references[declaration["nucleus"]] = native.predict(
                    Path("/checkpoints") / Path(declaration["member"]).name,
                    store_path,
                    device="cpu",
                    batch=8
                )

            from graphgps_het import collate, load_pe
            from store import Store

            store = Store("cpu", str(store_path), "split.npy")
            native_smiles = (store_path / "smiles.txt").read_text().split("\n")
            batch = collate(store, load_pe(str(store_path)), np.arange(len(native_smiles)), "cpu")

            args = tuple(
                batch[key]
                for key in ("nf", "rwse", "src", "dst", "ef", "slot", "batch", "spd_idx", "pad_mask", "B", "N")
            )

            # The published hetero script is CUDA-only. Its CPU reference here
            # preserves FP32 weights, encoder/head/normalization and grouping;
            # this establishes CPU port parity, not CUDA BF16 equivalence.
            for declaration in selection[2:]:
                (model, checkpoint) = hetero.load_trunk(Path("/checkpoints") / Path(declaration["member"]).name, "cpu")

                model.eval()
                head = hetero.make_head(checkpoint["dims"]["hid"], checkpoint["dims"]["pred_hid"])

                head.load_state_dict(checkpoint["head"])
                head.eval()

                with torch.inference_mode():
                    encoded = model.encode(
                        *args,
                        solvent=batch.get("solvent") if checkpoint["dims"].get("solvent", False) else None
                    )

                    values = (
                        head(encoded.float()).reshape(-1) * checkpoint["head_y_std"] + checkpoint["head_y_mean"]
                    ).numpy()

                references[declaration["nucleus"]] = {}

                for (i, smi) in enumerate(native_smiles):
                    references[declaration["nucleus"]][smi] = values[store.nptr[i] : store.nptr[i + 1]]

                del model, head, checkpoint

            for (smi, entry) in zip(smiles, actual.entries, strict=True):
                self.assertEqual("predicted", entry.status)

                for report in entry.nuclei:
                    if report.nucleus == "13C":
                        dense = references["13C"][smi]["c13"]
                    elif report.nucleus == "1H":
                        dense = references["1H"][smi]["h1"]
                    else:
                        dense = references[report.nucleus][smi]

                    for site in report.sites:
                        indices = [entry.atoms[ref - 1].source_atom_index for ref in site.atom_refs]
                        expected = float(np.asarray(dense)[indices].mean())

                        np.testing.assert_allclose(
                            site.shift_ppm,
                            expected,
                            atol=2e-4,
                            rtol=1e-5,
                            err_msg=f"Native CPU parity failed for {report.nucleus} {smi}",
                        )

            # Loaded model objects survive a second collection; input conditions
            # and duplicates remain independent after size-based work ordering.
            identities = {nucleus: id(loaded["model"]) for (nucleus, loaded) in predictor.loaded.items()}

            repeated = predictor.predict(
                PredictionRequest(
                    [
                        request.entries[0],
                        PredictionEntry("invalid", nuclei),
                        PredictionEntry(smiles[0], nuclei, "DMSO-d6", "0"),
                        request.entries[0],
                    ]
                )
            )

            self.assertEqual(
                [
                    entry.status
                    for entry in repeated.entries
                ],
                ["predicted", "rejected", "predicted", "predicted"]
            )

            self.assertEqual(repeated.entries[0].nuclei, repeated.entries[3].nuclei)
            self.assertEqual([entry.occurrence for entry in repeated.entries], [0, 1, 2, 3])

            self.assertEqual(
                identities,
                {
                    nucleus: id(loaded["model"])
                    for (nucleus, loaded) in predictor.loaded.items()
                }
            )

            # Exercise admitted large graphs with all resident routes. A fourth
            # 128-node entry exceeds the conservative complete-report reserve.
            large = predictor.predict(
                PredictionRequest([
                    PredictionEntry("C" * 128, nuclei, "CDCl3")
                    for _ in range(3)
                ])
            )

            self.assertTrue(all((entry.status == "predicted") for entry in large.entries))

            self.assertTrue(
                all(
                    (outcome.status != "model_failed")
                    for entry in large.entries
                    for outcome in entry.nuclei
                )
            )

            boundary_shapes = [[128] + [96] * 7, [32] * 32]

            for sizes in boundary_shapes:
                bounded = predictor.predict(
                    PredictionRequest([
                        PredictionEntry("C" * size, ["13C", "1H"], "CDCl3")
                        for size in sizes
                    ])
                )

                self.assertEqual([len(entry.atoms) for entry in bounded.entries], sizes)

                self.assertTrue(
                    all(
                        (outcome.status == "predicted")
                        for entry in bounded.entries
                        for outcome in entry.nuclei
                    )
                )

            print(
                json.dumps(
                    {
                        "phase": "native-cpu-parity",
                        "runtime": actual.runtime,
                        "models": [
                            {"nucleus": item.nucleus, "sha256": item.sha256}
                            for item in actual.models
                        ],
                        "large_graphs": [
                            len(entry.atoms)
                            for entry in large.entries
                        ],
                        "boundary_graph_shapes": boundary_shapes,
                        "elapsed_seconds": time.monotonic() - started,
                        "qualification_process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    }
                ),
                flush=True,
            )
