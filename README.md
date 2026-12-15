# Simply2D NMR provider

Six-nucleus chemical-shift prediction from an ordered collection of molecular
structures and reported conditions. Carbon results identify carbon atoms;
hydrogen results are attached-proton means; F/P/B/Si results identify native
symmetry groups. The implementation is qualified on CPU against all six released
checkpoints. Native CUDA BF16 remains unqualified.

The authoritative scientific scope is in
[the implementation brief](notes/000_implementation_brief.txt). The
[layout and panel record](notes/001_repository_layout.txt) distinguish proposed
interfaces from implemented and qualified behavior.

`make help` lists the maintained workflows. Host science dependencies are unnecessary.
After cloning, initialize the exact source and install the authenticated shared hub:

```sh
make upstream/init
make hub/setup
```

The committed locks are operator inputs. Resolve new dependencies only when
maintaining those locks (`packages/stage`, review, then `packages/apply`). Normal
setup acquires the exact locked bytes and builds offline:

```sh
make images/acquire DOCKER_CONTEXT=science NETWORK_INTERFACE=tun0
make packages/acquire PROFILE=provider DOCKER_CONTEXT=science WHEELHOUSE=/home/ra/Downloads/wheelhouse NETWORK_INTERFACE=tun0
make packages/acquire PROFILE=worker-cuda DOCKER_CONTEXT=science WHEELHOUSE=/home/ra/Downloads/wheelhouse NETWORK_INTERFACE=tun0
make weights/download DOCKER_CONTEXT=science NETWORK_INTERFACE=tun0
make build PROFILE=provider DOCKER_CONTEXT=science WHEELHOUSE=/home/ra/Downloads/wheelhouse
make build PROFILE=worker-cuda DOCKER_CONTEXT=science WHEELHOUSE=/home/ra/Downloads/wheelhouse
make test/provider DOCKER_CONTEXT=science
make test/unit DOCKER_CONTEXT=science
make test/model DOCKER_CONTEXT=science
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
verified and preserved. `make weights/check DOCKER_CONTEXT=science` verifies them
offline. Runs retain their evidence under `tmp/`; use the shared cleanup commands.

## Localhost deployment

The localhost deployment runs on CPU. Before API startup,
provision its API credential at
`/home/ra/.local/share/nmr/credentials/nmr.localhost/dev-local/simply2d-fw-a/credential.json`,
the API trust certificate at `secrets/localhost/api-ca.pem`, and the shared API
proxy/outbox volumes named in `deployments/localhost/provider.yaml`.

The provider also needs a chat endpoint for plain English requests. Provision
`interpreters/provider/openai-chat-completions.d/` next to `credential.json`
with the endpoint TOML and its sibling key file. Mounts are read-only. The SDK
reads the files at startup and uses the shared proxy for interpreter requests.

Run `make interpreter/model-behavior DOCKER_CONTEXT=science` to check the
[prose examples](tests/README.md#live-interpreter) against that endpoint
without starting services or submitting Jobs. `make test/provider` stays offline.

Prepare the public startup files' permissions on each deployment host; Git does
not preserve group-write permissions. `qualify` runs the selected deployment's
image admission and startup probes without changing deployed services.

```sh
chmod 0644 deployments/localhost/config/provider.toml model/release.toml
make config DEPLOYMENT=localhost DOCKER_CONTEXT=science
make qualify DEPLOYMENT=localhost DOCKER_CONTEXT=science
make up DEPLOYMENT=localhost DOCKER_CONTEXT=science
make status DEPLOYMENT=localhost DOCKER_CONTEXT=science
make down DEPLOYMENT=localhost DOCKER_CONTEXT=science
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

## Source and attribution

Native source: https://github.com/KratenaLab/simply2d at the committed
`model/upstream` Gitlink. Its MIT notice remains with the source.
Released models: https://researchdata.tuwien.ac.at/records/3grjr-bv496,
under the publisher's CC BY 4.0 data/model terms. The worker image carries the upstream MIT notice and README at
`/usr/share/doc/simply2d/`. Reports identify the exact verified model members.
The publisher and authors retain attribution for the models; see the record above
and https://creativecommons.org/licenses/by/4.0/. These upstream terms do not select
a licence for newly authored integration code.
