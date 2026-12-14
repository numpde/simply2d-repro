"""Occurrence-preserving graphs for the unchanged native featurizer and collator."""

from dataclasses import dataclass
import json
from types import SimpleNamespace

import numpy as np
import torch
from rdkit import Chem, rdBase
from provider_core.contribution_errors import ScientificRejection

from wire import AtomReference, EntryResult, PredictionRequest, WorkLimits
from simply2d import rdkit_cip_dump, solvents
from simply2d.build_pe_sidecar import _rwse_and_spd


@dataclass
class Graph:
    result: EntryResult
    molecule: object
    features: tuple
    hydrogen_counts: list[int]
    ranks: list[int]

    @property
    def size(self):
        return len(self.result.atoms)


def prepare_entry(entry, occurrence, limits):
    result = EntryResult(occurrence, entry.entry_id, entry.nuclei, entry.solvent, "rejected")

    def reject(code, message):
        from dataclasses import replace

        return replace(result, rejection_code=code, message=message)

    if (not entry.nuclei) or (len(set(entry.nuclei)) != len(entry.nuclei)):
        return reject("invalid_nuclei", "Select each requested nucleus once, with at least one nucleus.")

    if len(entry.smiles.encode("utf-8")) > limits.max_smiles_bytes:
        return reject("smiles_limit", "The SMILES exceeds the configured byte limit.")

    parameters = Chem.SmilesParserParams()
    parameters.removeHs = False

    with rdBase.BlockLogs():
        source = Chem.MolFromSmiles(entry.smiles, parameters)

    if (source is None) or not source.GetNumAtoms():
        return reject("invalid_smiles", "The SMILES does not describe a supported molecule.")

    if source.GetNumAtoms() > limits.max_source_atoms:
        return reject("source_atom_limit", "The molecule exceeds the configured source atom limit.")

    original_maps = [(atom.GetAtomMapNum() or None) for atom in source.GetAtoms()]

    attached = {
        atom.GetIdx(): [
            neighbor.GetIdx()
            for neighbor in atom.GetNeighbors()
            if neighbor.GetAtomicNum() == 1
        ]
        for atom in source.GetAtoms()
    }

    for atom in source.GetAtoms():
        atom.SetIntProp("source_index", atom.GetIdx())
        atom.SetAtomMapNum(0)

    molecule = Chem.RemoveHs(source)

    if molecule.GetNumAtoms() > limits.max_graph_nodes:
        return reject("graph_node_limit", "The molecular graph exceeds the configured node limit.")

    if not molecule.GetNumBonds():
        return reject("no_bonds", "The native model requires a molecular graph with bonds.")

    # Noncanonical serialization preserves the parseable graph while exposing the
    # exact output traversal. Caller map numbers never influence scientific features.
    smiles = Chem.MolToSmiles(molecule, canonical=False)

    order = list(molecule.GetPropsAsDict(True, True)["_smilesAtomOutputOrder"])
    graph = Chem.RemoveHs(Chem.MolFromSmiles(smiles))

    if graph.GetNumAtoms() != len(order):
        return reject("atom_correspondence", "Hydrogen removal cannot preserve this molecule's atom correspondence.")

    rdkit_cip_dump._init("canonical")
    features = rdkit_cip_dump.featurize(smiles)

    if features[0] != 0:
        return reject("unsupported_features", "The native featurizer cannot encode this molecule.")

    if list(features[6]) != [atom.GetAtomicNum() for atom in graph.GetAtoms()]:
        raise RuntimeError("Native feature atoms differ from the prepared graph.")

    surviving = {atom.GetIntProp("source_index") for atom in molecule.GetAtoms()}
    atoms = []

    for (index, old_index) in enumerate(order):
        original = molecule.GetAtomWithIdx(old_index).GetIntProp("source_index")
        atom = graph.GetAtomWithIdx(index)

        atoms.append(
            AtomReference(
                index + 1,
                original,
                original_maps[original],
                atom.GetSymbol(),
                atom.GetIsotope(),
                [
                    h
                    for h in attached[original]
                    if h not in surviving
                ],
            )
        )

    ranks = list(Chem.CanonicalRankAtoms(graph, breakTies=False))
    hydrogen_counts = [atom.GetTotalNumHs() for atom in graph.GetAtoms()]

    for (index, atom) in enumerate(graph.GetAtoms()):
        atom.SetAtomMapNum(index + 1)

    from dataclasses import replace

    result = replace(
        result,
        status="predicted",
        normalized_solvent=solvents.normalize(entry.solvent),
        mapped_smiles=Chem.MolToSmiles(graph, canonical=False),
        atoms=atoms,
        limitations=[
            "1H values are attached-proton means, not resolved proton assignments.",
            "Heteronuclear values average symmetry-equivalent target atoms.",
        ],
    )

    if features[-1]:
        result.limitations.append("Native CIP assignment did not finish; stereo bits remain zero.")

    return Graph(result, graph, features, hydrogen_counts, ranks)


def prepare_request(request: PredictionRequest, limits: WorkLimits):
    if (not request.entries) or (len(request.entries) > limits.max_entries):
        raise ScientificRejection("entry_limit", "Supply a nonempty collection within the configured entry limit.")

    entries = [prepare_entry(entry, index, limits) for (index, entry) in enumerate(request.entries)]
    graphs = [entry for entry in entries if isinstance(entry, Graph)]

    if sum(graph.size for graph in graphs) > limits.max_total_nodes:
        raise ScientificRejection("total_node_limit", "The collection exceeds the configured total graph node limit.")

    if sum((graph.size**3) for graph in graphs) > limits.max_preparation_work:
        raise ScientificRejection(
            "preparation_limit",
            "The collection exceeds the configured positional encoding work limit."
        )

    # Reserve metadata and worst-case per-site JSON before dense PE or model work.
    from dataclasses import asdict

    metadata = sum(len(json.dumps(asdict(graph.result), ensure_ascii=True).encode()) for graph in graphs)

    metadata += sum(
        len(json.dumps(asdict(entry), ensure_ascii=True).encode())
        for entry in entries
        if not isinstance(entry, Graph)
    )

    reserve = metadata + sum((graph.size * len(graph.result.requested_nuclei) * 256) for graph in graphs) + 8192

    if reserve > limits.max_result_bytes:
        raise ScientificRejection("result_limit", "The collection exceeds the configured result byte budget.")

    batches = {}
    attention = 0

    for nucleus in ("13C", "1H", "19F", "31P", "11B", "29Si"):
        selected = sorted(
            (
                i
                for (i, graph) in enumerate(graphs)
                if nucleus in graph.result.requested_nuclei
            ),
            key=lambda i: graphs[i].size,
        )

        batches[nucleus] = [
            np.sort(selected[i : i + limits.batch_size])
            for i in range(0, len(selected), limits.batch_size)
        ]

        attention += sum((len(batch) * max(graphs[i].size for i in batch) ** 2) for batch in batches[nucleus])

    if attention > limits.max_attention_pairs:
        raise ScientificRejection(
            "attention_limit",
            "The collection exceeds the configured padded attention work limit."
        )

    return (entries, graphs, batches)


def native_store(graphs, device):
    """Use build_store's native unlabeled zeros/false mask, never measured shifts."""
    nptr = np.r_[0, np.cumsum([graph.size for graph in graphs])]
    eptr = np.r_[0, np.cumsum([len(graph.features[4]) for graph in graphs])]
    tensor = lambda values: torch.as_tensor(values, device=device)

    store = SimpleNamespace(
        nptr=nptr,
        eptr=eptr,
        node=tensor(np.concatenate([
            g.features[2]
            for g in graphs
        ])),
        edge=tensor(np.concatenate([
            g.features[3]
            for g in graphs
        ])),
        src=tensor(np.concatenate([
            (g.features[4] + nptr[i])
            for (i, g) in enumerate(graphs)
        ])),
        dst=tensor(np.concatenate([
            (g.features[5] + nptr[i])
            for (i, g) in enumerate(graphs)
        ])),
        y=torch.zeros(int(nptr[-1]), dtype=torch.float32, device=device),
        mask=torch.zeros(int(nptr[-1]), dtype=torch.bool, device=device),
        solvent=np.asarray([
            solvents.ID[g.result.normalized_solvent]
            for g in graphs
        ], dtype=np.int8),
    )

    encodings = [_rwse_and_spd((g.size, g.features[4], g.features[5], 16, 20)) for g in graphs]

    pe = {
        "rwse": np.concatenate([
            pair[0]
            for pair in encodings
        ]),
        "spd": np.concatenate([
            pair[1]
            for pair in encodings
        ]),
        "spd_ptr": np.r_[0, np.cumsum([
            (g.size**2)
            for g in graphs
        ])],
    }

    return (store, pe)
