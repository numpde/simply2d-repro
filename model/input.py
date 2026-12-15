"""Occurrence-preserving graphs for the unchanged native featurizer and collator."""

import json
from dataclasses import asdict, dataclass, replace
from types import SimpleNamespace

import numpy as np
import torch
from provider_core.contribution_errors import ScientificRejection
from rdkit import Chem, rdBase
from simply2d import rdkit_cip_dump, solvents
from simply2d.build_pe_sidecar import _rwse_and_spd
from wire import AtomReference, EntryResult, PredictionEntry, PredictionRequest, WorkLimits


@dataclass
class Graph:
    """Carry one prepared occurrence into unchanged native collation."""

    result: EntryResult
    molecule: Chem.Mol
    features: tuple
    hydrogen_counts: list[int]
    ranks: list[int]

    @property
    def size(self) -> int:
        """Return the prepared node count used by admission and model unpacking."""

        return len(self.result.atoms)


def prepare_entry(prediction_entry: PredictionEntry, occurrence: int, limits: WorkLimits) -> Graph | EntryResult:
    """Prepare one occurrence while preserving source atoms through H removal."""

    entry_outcome = EntryResult(
        occurrence,
        prediction_entry.entry_id,
        prediction_entry.nuclei,
        prediction_entry.solvent,
        "rejected"
    )

    def reject(*, code: str, message: str) -> EntryResult:
        return replace(entry_outcome, rejection_code=code, message=message)

    smiles_bytes = len(prediction_entry.smiles.encode("utf-8"))

    if smiles_bytes > limits.max_smiles_bytes:
        return reject(
            code="smiles_limit",
            message=f"Cannot prepare the SMILES: {smiles_bytes} bytes exceed the configured limit of {limits.max_smiles_bytes}.",
        )

    smiles_parameters = Chem.SmilesParserParams()
    smiles_parameters.removeHs = False

    with rdBase.BlockLogs():
        source_molecule = Chem.MolFromSmiles(prediction_entry.smiles, smiles_parameters)

    if (source_molecule is None) or not source_molecule.GetNumAtoms():
        return reject(code="invalid_smiles", message="The SMILES does not describe a supported molecule.")

    source_atom_count = source_molecule.GetNumAtoms()

    if source_atom_count > limits.max_source_atoms:
        return reject(
            code="source_atom_limit",
            message=f"Cannot prepare the molecule: {source_atom_count} source atoms exceed the configured limit of {limits.max_source_atoms}.",
        )

    caller_atom_maps = [(atom.GetAtomMapNum() or None) for atom in source_molecule.GetAtoms()]

    source_hydrogen_neighbors = {
        atom.GetIdx(): [
            neighbor.GetIdx()
            for neighbor in atom.GetNeighbors()
            if neighbor.GetAtomicNum() == 1
        ]
        for atom in source_molecule.GetAtoms()
    }

    for atom in source_molecule.GetAtoms():
        atom.SetIntProp("source_index", atom.GetIdx())
        atom.SetAtomMapNum(0)

    hydrogen_reduced_molecule = Chem.RemoveHs(source_molecule)

    graph_node_count = hydrogen_reduced_molecule.GetNumAtoms()

    if graph_node_count > limits.max_graph_nodes:
        return reject(
            code="graph_node_limit",
            message=f"Cannot prepare the molecular graph: {graph_node_count} nodes exceed the configured limit of {limits.max_graph_nodes}.",
        )

    if not hydrogen_reduced_molecule.GetNumBonds():
        return reject(code="no_bonds", message="The native model requires a molecular graph with bonds.")

    # Noncanonical serialization preserves the parseable graph while exposing the
    # exact output traversal. Caller map numbers never influence scientific features.
    smiles = Chem.MolToSmiles(hydrogen_reduced_molecule, canonical=False)

    smiles_atom_order = list(hydrogen_reduced_molecule.GetPropsAsDict(True, True)["_smilesAtomOutputOrder"])
    feature_molecule = Chem.RemoveHs(Chem.MolFromSmiles(smiles))

    if feature_molecule.GetNumAtoms() != len(smiles_atom_order):
        return reject(
            code="atom_correspondence",
            message="Hydrogen removal cannot preserve this molecule's atom correspondence."
        )

    rdkit_cip_dump._init("canonical")
    features = rdkit_cip_dump.featurize(smiles)

    if features[0] != 0:
        return reject(code="unsupported_features", message="The native featurizer cannot encode this molecule.")

    if list(features[6]) != [atom.GetAtomicNum() for atom in feature_molecule.GetAtoms()]:
        raise RuntimeError(f"Cannot prepare occurrence {occurrence}: the native atomic-number sequence differs from the prepared graph.")

    surviving_source_indices = {atom.GetIntProp("source_index") for atom in hydrogen_reduced_molecule.GetAtoms()}
    atom_references = []

    for (graph_atom_index, molecule_atom_index) in enumerate(smiles_atom_order):
        source_atom_index = hydrogen_reduced_molecule.GetAtomWithIdx(molecule_atom_index).GetIntProp("source_index")
        atom = feature_molecule.GetAtomWithIdx(graph_atom_index)

        atom_references.append(
            AtomReference(
                graph_atom_index + 1,
                source_atom_index,
                caller_atom_maps[source_atom_index],
                atom.GetSymbol(),
                atom.GetIsotope(),
                [
                    hydrogen_source_index
                    for hydrogen_source_index in source_hydrogen_neighbors[source_atom_index]
                    if hydrogen_source_index not in surviving_source_indices
                ],
            )
        )

    ranks = list(Chem.CanonicalRankAtoms(feature_molecule, breakTies=False))
    hydrogen_counts = [atom.GetTotalNumHs() for atom in feature_molecule.GetAtoms()]

    for (graph_atom_index, atom) in enumerate(feature_molecule.GetAtoms()):
        atom.SetAtomMapNum(graph_atom_index + 1)

    entry_outcome = replace(
        entry_outcome,
        status="predicted",
        normalized_solvent=solvents.normalize(prediction_entry.solvent),
        mapped_smiles=Chem.MolToSmiles(feature_molecule, canonical=False),
        atoms=atom_references,
        limitations=[
            "1H values are attached-proton means, not resolved proton assignments.",
            "Heteronuclear values average symmetry-equivalent target atoms.",
        ],
    )

    if features[-1]:
        entry_outcome.limitations.append("Native CIP assignment did not finish; stereo bits remain zero.")

    return Graph(entry_outcome, feature_molecule, features, hydrogen_counts, ranks)


def prepare_request(
    prediction_request: PredictionRequest,
    limits: WorkLimits,
) -> tuple[list[Graph | EntryResult], list[Graph], dict[str, list[np.ndarray]]]:
    """Admit the full collection before positional encoding or model execution."""

    entry_count = len(prediction_request.entries)

    if entry_count > limits.max_entries:
        raise ScientificRejection(
            "entry_limit",
            f"Cannot prepare the collection: {entry_count} entries exceed the configured limit of {limits.max_entries}.",
        )

    entry_outcomes = [
        prepare_entry(entry, occurrence_index, limits)
        for (occurrence_index, entry) in enumerate(prediction_request.entries)
    ]

    prepared_graphs = [entry for entry in entry_outcomes if isinstance(entry, Graph)]

    total_graph_nodes = sum(graph.size for graph in prepared_graphs)

    if total_graph_nodes > limits.max_total_nodes:
        raise ScientificRejection(
            "total_node_limit",
            f"Cannot prepare the collection: {total_graph_nodes} graph nodes exceed the configured limit of {limits.max_total_nodes}.",
        )

    preparation_work = sum((graph.size**3) for graph in prepared_graphs)

    if preparation_work > limits.max_preparation_work:
        raise ScientificRejection(
            "preparation_limit",
            f"Cannot prepare positional encodings: {preparation_work} work units exceed the configured limit of {limits.max_preparation_work}.",
        )

    # Reserve metadata and worst-case per-site JSON before dense PE or model work.
    metadata_bytes = sum(len(json.dumps(asdict(graph.result), ensure_ascii=True).encode()) for graph in prepared_graphs)

    metadata_bytes += sum(
        len(json.dumps(asdict(entry), ensure_ascii=True).encode())
        for entry in entry_outcomes
        if not isinstance(entry, Graph)
    )

    reserved_result_bytes = (
        metadata_bytes
        # Reserve the largest public projection even for rejected occurrences.
        + len(json.dumps([
            entry.smiles
            for entry in prediction_request.entries
        ], ensure_ascii=True))
        + sum(
            (graph.size * len(graph.result.requested_nuclei) * 256)
            for graph in prepared_graphs
        )
        + 8192
    )

    if reserved_result_bytes > limits.max_result_bytes:
        raise ScientificRejection(
            "result_limit",
            f"Cannot admit the collection: its {reserved_result_bytes}-byte report reserve exceeds the configured limit of {limits.max_result_bytes}.",
        )

    batches = {}
    padded_attention_pairs = 0

    for nucleus in ("13C", "1H", "19F", "31P", "11B", "29Si"):
        selected = sorted(
            (
                graph_index
                for (graph_index, graph) in enumerate(prepared_graphs)
                if nucleus in graph.result.requested_nuclei
            ),
            key=lambda graph_index: prepared_graphs[graph_index].size,
        )

        batches[nucleus] = [
            np.sort(selected[graph_index : graph_index + limits.batch_size])
            for graph_index in range(0, len(selected), limits.batch_size)
        ]

        padded_attention_pairs += sum(
            (len(batch) * max(
                prepared_graphs[graph_index].size
                for graph_index in batch
            ) ** 2)
            for batch in batches[nucleus]
        )

    if padded_attention_pairs > limits.max_attention_pairs:
        raise ScientificRejection(
            "attention_limit",
            f"Cannot admit model execution: {padded_attention_pairs} padded attention pairs exceed the configured limit of {limits.max_attention_pairs}.",
        )

    return (entry_outcomes, prepared_graphs, batches)


def native_store(prepared_graphs: list[Graph], device: str) -> tuple[SimpleNamespace, dict[str, np.ndarray]]:
    """Use build_store's native unlabeled zeros/false mask, never measured shifts."""
    node_offsets = np.r_[0, np.cumsum([graph.size for graph in prepared_graphs])]
    edge_offsets = np.r_[0, np.cumsum([len(graph.features[4]) for graph in prepared_graphs])]

    def as_device_tensor(array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(array, device=device)

    store = SimpleNamespace(
        nptr=node_offsets,
        eptr=edge_offsets,
        node=as_device_tensor(np.concatenate([
            prepared_graph.features[2]
            for prepared_graph in prepared_graphs
        ])),
        edge=as_device_tensor(np.concatenate([
            prepared_graph.features[3]
            for prepared_graph in prepared_graphs
        ])),
        src=as_device_tensor(
            np.concatenate(
                [
                    (prepared_graph.features[4] + node_offsets[graph_index])
                    for (graph_index, prepared_graph) in enumerate(prepared_graphs)
                ]
            )
        ),
        dst=as_device_tensor(
            np.concatenate(
                [
                    (prepared_graph.features[5] + node_offsets[graph_index])
                    for (graph_index, prepared_graph) in enumerate(prepared_graphs)
                ]
            )
        ),
        y=torch.zeros(int(node_offsets[-1]), dtype=torch.float32, device=device),
        mask=torch.zeros(int(node_offsets[-1]), dtype=torch.bool, device=device),
        solvent=np.asarray(
            [
                solvents.ID[prepared_graph.result.normalized_solvent]
                for prepared_graph in prepared_graphs
            ],
            dtype=np.int8
        ),
    )

    encodings = [
        _rwse_and_spd((prepared_graph.size, prepared_graph.features[4], prepared_graph.features[5], 16, 20))
        for prepared_graph in prepared_graphs
    ]

    positional_encodings = {
        "rwse": np.concatenate([
            pair[0]
            for pair in encodings
        ]),
        "spd": np.concatenate([
            pair[1]
            for pair in encodings
        ]),
        "spd_ptr": np.r_[0, np.cumsum([
            (prepared_graph.size**2)
            for prepared_graph in prepared_graphs
        ])],
    }

    return (store, positional_encodings)
