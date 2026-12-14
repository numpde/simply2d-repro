"""Execute six native routes without shadowing the upstream prediction CLI."""

import json
import platform
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from input import Graph, native_store, prepare_request
from provider_core.contribution_errors import ScientificRejection
from provider_core.verified_file import open_verified_file
from rdkit import rdBase
from simply2d.graphgps_het import GraphGPS, collate
from wire import ModelIdentity, Nucleus, NucleusResult, PredictionRequest, PredictionResult, SitePrediction, WorkLimits


class Predictor:
    """Retain partial allocations before loading, so SDK retirement can close them."""

    def __init__(self, *, models: list[dict], directory: str | Path, device: str, limits: WorkLimits) -> None:
        self.selection = models
        self.directory = Path(directory)
        self.device = device
        self.limits = limits
        self.loaded = {}
        self.identities = []

    def load(self) -> None:
        """Verify and initialize each independently selected checkpoint once."""

        if self.device not in ("cpu", "cuda"):
            configured_device = self.device

            raise ValueError(f"Cannot load Simply2D with {configured_device=}: select cpu or cuda.")

        if (self.device == "cuda") and not torch.cuda.is_available():
            raise RuntimeError("Cannot load Simply2D: the configured CUDA device is unavailable.")

        torch.set_num_threads(2)

        for declaration in self.selection:
            checkpoint_path = self.directory / Path(declaration["member"]).name

            with open_verified_file(
                source_file_path=checkpoint_path,
                expected_sha256=declaration["sha256"]
            ) as verified_checkpoint:
                checkpoint = torch.load(verified_checkpoint, map_location="cpu", weights_only=True)

            model_dimensions = dict(checkpoint["dims"])

            for key in ("solvent", "dist3d", "topicity"):
                model_dimensions.pop(key, None)

            solvent = ("solv_emb.weight" in checkpoint["model"])

            if checkpoint.get("arch") == "pagtn":
                from simply2d.pagtn_solv import PagtnSolv

                model_dimensions.pop("hetero", None)
                model = PagtnSolv(**model_dimensions, solvent=solvent)
            else:
                model = GraphGPS(**model_dimensions, solvent=solvent)

            # Retain before state loading or device transfer can fail.
            loaded_model = {"model": model, "head": None, "checkpoint": checkpoint, "solvent": solvent}

            self.loaded[declaration["nucleus"]] = loaded_model

            model.load_state_dict(checkpoint["model"])
            model.to(self.device).eval()

            if declaration["route"] != "carbon":
                # This is the published make_head layout, independent of training/CLI imports.
                head = torch.nn.Sequential(
                    torch.nn.Linear(model_dimensions["hid"], model_dimensions["pred_hid"]),
                    torch.nn.GELU(),
                    torch.nn.Linear(model_dimensions["pred_hid"], model_dimensions["pred_hid"]),
                    torch.nn.GELU(),
                    torch.nn.Linear(model_dimensions["pred_hid"], 1),
                )

                loaded_model["head"] = head

                head.load_state_dict(checkpoint["head"])
                head.to(self.device).eval()

            precision = "cpu-fp32" if self.device == "cpu" else declaration["precision"]

            self.identities.append(
                ModelIdentity(declaration["nucleus"], declaration["member"], declaration["sha256"], solvent, precision)
            )

    def close(self) -> None:
        """Release every retained model and its checkpoint tensors."""
        self.loaded.clear()
        self.identities.clear()

    def identity(self) -> dict[str, str]:
        """Report the interpreter, libraries and device actually executing science."""

        return {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "rdkit": rdBase.rdkitVersion,
            "device": self.device,
            "cuda_runtime": str(torch.version.cuda),
        }

    def predict(self, prediction_request: PredictionRequest) -> PredictionResult:
        """Execute admitted graph batches and restore original occurrence order."""
        (entries, prepared_graphs, batches) = prepare_request(prediction_request, self.limits)
        reports = {id(graph): {} for graph in prepared_graphs}

        if prepared_graphs:
            (store, positional_encodings) = native_store(prepared_graphs, self.device)

            with torch.inference_mode():
                for declaration in self.selection:
                    (nucleus, route) = (declaration["nucleus"], declaration["route"])
                    loaded_model = self.loaded[nucleus]

                    (model, head, checkpoint) = (
                        loaded_model["model"],
                        loaded_model["head"],
                        loaded_model["checkpoint"],
                    )

                    for graph_ids in batches[nucleus]:
                        batch = collate(store, positional_encodings, graph_ids, self.device)

                        graph_inputs = tuple(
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

                        solvent = batch.get("solvent") if loaded_model["solvent"] else None

                        if route == "carbon":
                            node_shifts = model(*graph_inputs, solvent=solvent).float().reshape(-1)
                            node_shifts = node_shifts * checkpoint["y_std"] + checkpoint["y_mean"]
                        else:
                            precision = (
                                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                                if (route == "symmetry_group") and (self.device == "cuda")
                                else nullcontext()
                            )

                            with precision:
                                encoded = model.encode(*graph_inputs, solvent=solvent)

                            # Native heteronuclear heads run outside bf16 autocast.
                            node_shifts = head(encoded.float()).float().reshape(-1)

                            node_shifts = node_shifts * checkpoint["head_y_std"] + checkpoint["head_y_mean"]

                        node_shifts = node_shifts.cpu().numpy().astype(np.float32)

                        batch_node_count = sum(prepared_graphs[graph_index].size for graph_index in graph_ids)
                        node_shift_shape = node_shifts.shape

                        if node_shift_shape != (batch_node_count,):
                            raise RuntimeError(f"Cannot unpack native predictions for {nucleus=}: {node_shift_shape=} does not match {batch_node_count=} nodes.")

                        offset = 0

                        for graph_index in graph_ids:
                            graph = prepared_graphs[graph_index]

                            reports[id(graph)][nucleus] = site_report(
                                graph,
                                nucleus,
                                route,
                                node_shifts[offset : offset + graph.size]
                            )

                            offset += graph.size

        results = [
            (
                replace(entry.result, nuclei=[
                    reports[id(entry)][nucleus]
                    for nucleus in entry.result.requested_nuclei
                ])
                if isinstance(entry, Graph)
                else entry
            )
            for entry in entries
        ]

        result = PredictionResult("simply2d.prediction.v1", list(self.identities), self.identity(), results)

        encoded_result_bytes = len(
            json.dumps(asdict(result), ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode()
        )

        if encoded_result_bytes > self.limits.max_result_bytes:
            raise ScientificRejection(
                "result_limit",
                f"Cannot return the scientific report: {encoded_result_bytes} bytes exceed the configured limit of {self.limits.max_result_bytes}.",
            )

        return result


def site_report(graph: Graph, nucleus: Nucleus, route: str, node_shifts: np.ndarray) -> NucleusResult:
    """Select and reduce native outputs according to this nucleus's site meaning."""
    target_element = {"13C": "C", "19F": "F", "31P": "P", "11B": "B", "29Si": "Si"}.get(nucleus)

    eligible_atom_indices = [
        atom_index
        for (atom_index, atom) in enumerate(graph.result.atoms)
        if (graph.hydrogen_counts[atom_index] > 0 if nucleus == "1H" else atom.element == target_element)
    ]

    if not eligible_atom_indices:
        return NucleusResult(nucleus, "no_eligible_sites")

    if not np.isfinite(node_shifts[eligible_atom_indices]).all():
        return NucleusResult(
            nucleus,
            "model_failed",
            message="The model produced a nonfinite shift for an eligible site."
        )

    if route == "symmetry_group":
        groups = [
            [
                atom_index
                for atom_index in eligible_atom_indices
                if graph.ranks[atom_index] == rank
            ]
            for rank in sorted({
                graph.ranks[atom_index]
                for atom_index in eligible_atom_indices
            })
        ]

        sites = [
            SitePrediction(
                "symmetry_group",
                [
                    (atom_index + 1)
                    for atom_index in group
                ],
                float(node_shifts[group].mean())
            )
            for group in groups
        ]

        if not all(np.isfinite(site.shift_ppm) for site in sites):
            return NucleusResult(nucleus, "model_failed", message="The model's symmetry-group mean is nonfinite.")
    else:
        sites = [
            SitePrediction(
                "attached_proton_mean" if nucleus == "1H" else "atom",
                [atom_index + 1],
                float(node_shifts[atom_index]),
                graph.hydrogen_counts[atom_index] if nucleus == "1H" else None,
            )
            for atom_index in eligible_atom_indices
        ]

    return NucleusResult(nucleus, "predicted", sites)
