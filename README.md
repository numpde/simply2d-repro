# Simply2D NMR provider

Hub provider integration of **Simply2D**, developed by **Nicolas Kratena,
Pia Gartlgruber, David Fröschl and Peter Gärtner (TU Wien / KratenaLab)**.

Six-nucleus chemical-shift prediction from an ordered collection of molecular
structures and reported conditions. Carbon results identify carbon atoms;
hydrogen results are attached-proton means; F/P/B/Si results identify native
symmetry groups. The implementation is qualified on CPU against all six released
checkpoints. Native CUDA BF16 remains unqualified.

The authoritative scientific scope is in
[the implementation brief](notes/000_implementation_brief.txt). The
[layout and qualification note](notes/001_repository_layout.txt) distinguish proposed
interfaces from implemented and qualified behavior.

## Attribution and licences

The Simply2D authors developed the scientific method, native code and released
models. This repository supplies the Hub provider integration.

- **Upstream code — MIT:** https://github.com/KratenaLab/simply2d,
  pinned by the `model/upstream` Gitlink. The original copyright and MIT notice
  remain with the source:
  https://github.com/KratenaLab/simply2d/blob/f9f4a6042d333ae41dbfbc167164d0c98185003f/LICENSE.
- **Data and model weights — CC BY 4.0:**
  https://researchdata.tuwien.ac.at/records/3grjr-bv496;
  release DOI: https://doi.org/10.48436/3grjr-bv496.
  Licence: https://creativecommons.org/licenses/by/4.0/.
  The authors request citation of their associated paper and this release.
- **Source datasets:** NMRexp-C derives from NMRexp (Wang et al., 2025;
  CC BY 4.0; https://doi.org/10.5281/zenodo.17296666). The ³¹P corpus also
  includes Ilm-NMR-P31 (Hack et al., 2023; BSD-3-Clause), as credited in the
  upstream README:
  https://github.com/KratenaLab/simply2d/blob/f9f4a6042d333ae41dbfbc167164d0c98185003f/README.md#licence.

The worker image carries the upstream MIT notice and README at
`/usr/share/doc/simply2d/`. Reports identify the exact verified model members.
These upstream terms do not select a licence for newly authored integration code.

## Setup

`make help` lists the maintained workflows. Host science dependencies are unnecessary.
After cloning, initialize the exact source and install the authenticated shared hub:

```sh
make upstream/init
make hub/setup
```

The committed locks are operator inputs. Resolve new dependencies only when
maintaining those locks (`packages/stage`, review, then `packages/apply`). Normal
setup acquires the exact locked bytes and builds offline:

Replace the example Docker context, network interface and wheel cache below
with your own selections.

```sh
simply2d_docker_context=your-docker-context
simply2d_network_interface=your-network-interface
simply2d_wheelhouse=/path/to/wheelhouse

make images/acquire DOCKER_CONTEXT="$simply2d_docker_context" NETWORK_INTERFACE="$simply2d_network_interface"
make packages/acquire PROFILE=provider DOCKER_CONTEXT="$simply2d_docker_context" WHEELHOUSE="$simply2d_wheelhouse" NETWORK_INTERFACE="$simply2d_network_interface"
make packages/acquire PROFILE=worker-cuda DOCKER_CONTEXT="$simply2d_docker_context" WHEELHOUSE="$simply2d_wheelhouse" NETWORK_INTERFACE="$simply2d_network_interface"
make weights/download DOCKER_CONTEXT="$simply2d_docker_context" NETWORK_INTERFACE="$simply2d_network_interface"
make build PROFILE=provider DOCKER_CONTEXT="$simply2d_docker_context" WHEELHOUSE="$simply2d_wheelhouse"
make build PROFILE=worker-cuda DOCKER_CONTEXT="$simply2d_docker_context" WHEELHOUSE="$simply2d_wheelhouse"
make test/provider DOCKER_CONTEXT="$simply2d_docker_context"
make test/unit DOCKER_CONTEXT="$simply2d_docker_context"
make test/model DOCKER_CONTEXT="$simply2d_docker_context"
```

Choose the actual Docker context and wheel pool for your host; acquisition
commands that expose `NETWORK_INTERFACE` require its explicit selection.
`upstream/init` uses Git's host-network configuration.
`worker-cuda` names the locked Torch build; CPU qualification uses that same image
without a GPU grant. `test/model` needs all six acquired checkpoints, compares
independent native CPU predictions and exercises the SDK runner. It does not
establish parity with the published heteronuclear CUDA BF16 route. Default
provider/unit tests need no checkpoints, credentials or GPUs.

Assets and resumable partials stay in `data/checkpoints`, outside transient runs.
`weights/download` resumes through the shared transfer owner; completed files are
verified and preserved. `make weights/check DOCKER_CONTEXT="$simply2d_docker_context"` verifies them
offline. Runs retain their evidence under `tmp/`; use the shared cleanup commands.

## Localhost deployment

The localhost deployment runs on CPU. Before API startup, use your API
deployment's provisioning workflow to create the API credential, trust
certificate and shared proxy/outbox grants referenced by
`deployments/localhost/provider.yaml`. Keep credentials outside Git.

The provider also needs a chat endpoint for plain English requests. Provision
the endpoint TOML and its sibling key file at the locations configured by
the deployment. Mounts are read-only. The SDK reads the files at startup
and uses the shared proxy for interpreter requests.

Run `make interpreter/model-behavior DOCKER_CONTEXT="$simply2d_docker_context"` to check the
[prose examples](tests/README.md#live-interpreter) against that endpoint
without starting services or submitting Jobs. `make test/provider` stays offline.

Prepare the public startup files' permissions on each deployment host; Git does
not preserve group-write permissions. `qualify` runs the selected deployment's
image admission and startup probes without changing deployed services.

```sh
chmod 0644 deployments/localhost/config/provider.toml model/release.toml
make config DEPLOYMENT=localhost DOCKER_CONTEXT="$simply2d_docker_context"
make qualify DEPLOYMENT=localhost DOCKER_CONTEXT="$simply2d_docker_context"
make up DEPLOYMENT=localhost DOCKER_CONTEXT="$simply2d_docker_context"
make status DEPLOYMENT=localhost DOCKER_CONTEXT="$simply2d_docker_context"
make down DEPLOYMENT=localhost DOCKER_CONTEXT="$simply2d_docker_context"
```

The shared deployment owner runs offline admission before replacing a service.
Normal status, cooperative shutdown, delivery recovery and confirmed admission
retries stay with the SDK. Scientific failures are never automatically replayed.

## Request and result

Submit a `peaks_from_mol` Job in plain English or JSON. For example,

> Predict ¹³C, ¹H and ¹⁹F shifts for COc1ccc(F)cc1 in CDCl3. Use maximum detail and five significant digits.

The equivalent JSON is

```json
{"entries":[{"smiles":"COc1ccc(F)cc1","nuclei":["13C","1H","19F"],"solvent":"CDCl3"}],"output":{"verbosity":"max","shift_significant_digits":5}}
```

The collection preserves repeated structures and labels under separate conditions:

```json
{"entries":[
  {"entry_id":"candidate-7","smiles":"CCO","nuclei":["13C","1H"],"solvent":"CDCl3"},
  {"entry_id":"candidate-7","smiles":"CCO","nuclei":["13C","1H"],"solvent":"DMSO-d6"}
]}
```

The language model extracts the entries from prose. For several samples,
give each one a line with its full SMILES, isotopes and solvent. JSON
bypasses the language model. A leading `{` or `[` selects the JSON decoder.
For a SMILES starting with a bracket, start the sentence with “Predict”.
Both routes use the same SDK schema. It rejects unknown fields and nuclei.
Native solvent normalization distinguishes unknown, named and other/mixed solvents.
Each model reports whether it uses the solvent.

`simply2d.prediction.v2` returns one entry outcome per occurrence, in input order.
The optional `output` object controls the public report only. The default is
`medium` with four significant digits. Set `shift_significant_digits` to an
integer from 1 through 10. Published shifts are JSON numbers in ppm, rounded
after inference. Trailing zeros carry no meaning. The report records both
effective settings.

| `verbosity` | Report contents |
| --- | --- |
| `low` | All outcomes, mappings, conditions, limitations and verified model identities |
| `medium` | Also the exact `source_smiles` list in occurrence order |
| `max` | Also the worker's device and library versions in `runtime` |

Unselected `source_smiles` and `runtime` fields are null. Admission reserves
space for the largest report at every level.

Each prepared entry accounts for every selected nucleus. Unsupported molecules
retain explicit entry rejections; absent target sites produce `no_eligible_sites`.
A nonfinite scientific value produces `model_failed` for its nucleus, without
clipping neighboring predictions. Uncertain worker completion remains unresolved
through SDK handling.

Site `atom_refs` resolve to generated map numbers in `mapped_smiles`. Source atom
indices are zero-based RDKit parse indices with explicit H retained; original
caller maps remain separate metadata and do not influence scientific features.
Removed explicit H indices are attached to their surviving parent. Implicit H
has a parent/count, without invented source indices. Carbon sites carry atom
shifts, H sites carry attached-proton means including H-bearing heteroatoms, and
F/P/B/Si sites carry means over native symmetry-equivalent target atoms. These
are not resolved proton assignments, J couplings, multiplets or peak matching.

The current CPU policy permits 32 entries, 4,096 SMILES bytes per entry, 128 source
atoms and graph nodes per molecule, and 1,024 total graph nodes. It also bounds
preparation by the sum of cubed graph sizes (8,388,608), route-specific padded
attention pairs (1,048,576), batch size (8), encoded process input (65,536 bytes)
and result bytes (786,432). These allowances combine; satisfying the entry count
alone does not guarantee admission. Actual checkpoint checks passed three 128-node
graphs on all six routes, an eight-graph 800-node batch near the preparation cap,
and 32 entries totalling 1,024 nodes on the C/H routes. Observed qualification
process peak RSS was about 2.66 GiB within the 8 GiB container grant. These are
measured boundary workloads, not an exhaustive saturation of every byte limit.
