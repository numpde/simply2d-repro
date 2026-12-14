"""The released six scientific routes, using native tensors and model classes."""

from contextlib import nullcontext
from dataclasses import asdict, replace
import json
from pathlib import Path
import platform

import numpy as np
import torch
from rdkit import rdBase
from provider_core.contribution_errors import ScientificRejection
from provider_core.verified_file import open_verified_file

from input import Graph, native_store, prepare_request
from simply2d.graphgps_het import GraphGPS, collate
from wire import ModelIdentity, NucleusResult, PredictionResult, SitePrediction


class Predictor:
    """Retain partial allocations before loading, so SDK retirement can close them."""

    def __init__(self, *, models, directory, device, limits):
        self.selection = models
        self.directory = Path(directory)
        self.device = device
        self.limits = limits
        self.loaded = {}
        self.identities = []

    def load(self):
        if self.device not in ("cpu", "cuda"):
            raise ValueError("Cannot load Simply2D: device must be cpu or cuda.")

        if (self.device == "cuda") and not torch.cuda.is_available():
            raise RuntimeError("Cannot load Simply2D: the configured CUDA device is unavailable.")

        torch.set_num_threads(2)

        for declaration in self.selection:
            path = self.directory / Path(declaration["member"]).name

            with open_verified_file(source_file_path=path, expected_sha256=declaration["sha256"]) as source:
                checkpoint = torch.load(source, map_location="cpu", weights_only=True)

            dims = dict(checkpoint["dims"])

            for key in ("solvent", "dist3d", "topicity"):
                dims.pop(key, None)

            solvent = ("solv_emb.weight" in checkpoint["model"])

            if checkpoint.get("arch") == "pagtn":
                from simply2d.pagtn_solv import PagtnSolv

                dims.pop("hetero", None)
                model = PagtnSolv(**dims, solvent=solvent)
            else:
                model = GraphGPS(**dims, solvent=solvent)

            # Retain before state loading or device transfer can fail.
            loaded = {"model": model, "head": None, "checkpoint": checkpoint, "solvent": solvent}

            self.loaded[declaration["nucleus"]] = loaded

            model.load_state_dict(checkpoint["model"])
            model.to(self.device).eval()

            if declaration["route"] != "carbon":
                # This is the published make_head layout, independent of training/CLI imports.
                head = torch.nn.Sequential(
                    torch.nn.Linear(dims["hid"], dims["pred_hid"]),
                    torch.nn.GELU(),
                    torch.nn.Linear(dims["pred_hid"], dims["pred_hid"]),
                    torch.nn.GELU(),
                    torch.nn.Linear(dims["pred_hid"], 1),
                )

                loaded["head"] = head

                head.load_state_dict(checkpoint["head"])
                head.to(self.device).eval()

            precision = "cpu-fp32" if self.device == "cpu" else declaration["precision"]

            self.identities.append(
                ModelIdentity(declaration["nucleus"], declaration["member"], declaration["sha256"], solvent, precision)
            )

    def close(self):
        self.loaded.clear()
        self.identities.clear()

    def identity(self):
        return {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "rdkit": rdBase.rdkitVersion,
            "device": self.device,
            "cuda_runtime": str(torch.version.cuda),
        }

    def predict(self, request):
        (entries, graphs, batches) = prepare_request(request, self.limits)
        reports = {id(graph): {} for graph in graphs}

        if graphs:
            (store, pe) = native_store(graphs, self.device)

            with torch.inference_mode():
                for declaration in self.selection:
                    (nucleus, route) = (declaration["nucleus"], declaration["route"])
                    loaded = self.loaded[nucleus]
                    (model, head, checkpoint) = (loaded["model"], loaded["head"], loaded["checkpoint"])

                    for gids in batches[nucleus]:
                        batch = collate(store, pe, gids, self.device)

                        args = tuple(
                            batch[key]
                            for key in (
                                "nf",
                                "rwse",
                                "src",
                                "dst",
                                "ef",
                                "slot",
                                "batch",
                                "spd_idx",
                                "pad_mask",
                                "B",
                                "N",
                            )
                        )

                        solvent = batch.get("solvent") if loaded["solvent"] else None

                        if route == "carbon":
                            values = model(*args, solvent=solvent).float().reshape(-1)
                            values = values * checkpoint["y_std"] + checkpoint["y_mean"]
                        else:
                            precision = (
                                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                                if (route == "symmetry_group") and (self.device == "cuda")
                                else nullcontext()
                            )

                            with precision:
                                encoded = model.encode(*args, solvent=solvent)

                            # Native heteronuclear heads run outside bf16 autocast.
                            values = head(encoded.float()).float().reshape(-1)

                            values = values * checkpoint["head_y_std"] + checkpoint["head_y_mean"]

                        values = values.cpu().numpy().astype(np.float32)

                        if values.shape != (sum(graphs[i].size for i in gids),):
                            raise RuntimeError("Native model output does not contain exactly one value per graph node.")

                        offset = 0

                        for gid in gids:
                            graph = graphs[gid]

                            reports[id(graph)][nucleus] = site_report(
                                graph,
                                nucleus,
                                route,
                                values[offset : offset + graph.size]
                            )

                            offset += graph.size

        results = [
            (
                replace(entry.result, nuclei=[
                    reports[id(entry)][n]
                    for n in entry.result.requested_nuclei
                ])
                if isinstance(entry, Graph)
                else entry
            )
            for entry in entries
        ]

        result = PredictionResult("simply2d.prediction.v1", list(self.identities), self.identity(), results)

        if (
            len(json.dumps(asdict(result), ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode())
            > self.limits.max_result_bytes
        ):
            raise ScientificRejection(
                "result_limit",
                "The scientific report exceeds the configured result byte budget."
            )

        return result


def site_report(graph, nucleus, route, values):
    element = {"13C": "C", "19F": "F", "31P": "P", "11B": "B", "29Si": "Si"}.get(nucleus)

    selected = [
        i
        for (i, atom) in enumerate(graph.result.atoms)
        if (graph.hydrogen_counts[i] > 0 if nucleus == "1H" else atom.element == element)
    ]

    if not selected:
        return NucleusResult(nucleus, "no_eligible_sites")

    if not np.isfinite(values[selected]).all():
        return NucleusResult(
            nucleus,
            "model_failed",
            message="The model produced a nonfinite shift for an eligible site."
        )

    if route == "symmetry_group":
        groups = [
            [
                i
                for i in selected
                if graph.ranks[i] == rank
            ]
            for rank in sorted({
                graph.ranks[i]
                for i in selected
            })
        ]

        sites = [
            SitePrediction("symmetry_group", [
                (i + 1)
                for i in group
            ], float(values[group].mean()))
            for group in groups
        ]

        if not all(np.isfinite(site.shift_ppm) for site in sites):
            return NucleusResult(nucleus, "model_failed", message="The model's symmetry-group mean is nonfinite.")
    else:
        sites = [
            SitePrediction(
                "attached_proton_mean" if nucleus == "1H" else "atom",
                [i + 1],
                float(values[i]),
                graph.hydrogen_counts[i] if nucleus == "1H" else None,
            )
            for i in selected
        ]

    return NucleusResult(nucleus, "predicted", sites)
