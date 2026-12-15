# Contract tests

The normative and adversarial suites exercise the actual scientific adapter and
Attempt session against `notes/000_implementation_brief.txt`. Contract violations
fail the suite; cases are not skipped or marked as expected failures.

Run the focused additions through the normal test lanes after the selected
Simply2D images have been built:

```bash
make test/unit DOCKER_CONTEXT=science TEST_PATTERN='test_*contract.py'
make test/provider DOCKER_CONTEXT=science TEST_PATTERN='test_session_contract.py'
```

`unit/scientific_cases.py` replaces numerical model ports for route checks; native
graph preparation, positional encoding, packing and result assembly stay real.
Checkpoint cases create small real Torch checkpoints in temporary directories.
`provider/session_cases.py` uses the real Session, SDK conversation, codecs and
verified Job input. It scripts chat replies and replaces the scientific call.
The provider suite checks that every expected proposal in
[`model_behavior/cases/`](model_behavior/cases/) passes preparation.

These cases require no downloaded checkpoints, GPU, network, API credentials or
external interpreter. They establish adapter contracts; numerical agreement with
the six published checkpoints belongs to the model qualification lane.

## Live interpreter

After changing the prompt, tool schema or chat model, use the current provider
image and the [localhost interpreter settings](../deployments/localhost/config/provider.toml).

```sh
make interpreter/model-behavior DOCKER_CONTEXT=science
```

This sends the synthetic specifications through the shared proxy to the configured
chat endpoint. Each JSON file in `model_behavior/cases/` starts a separate
conversation. Only `specification` goes to the interpreter.

Use one file per case. Give a complete request its equivalent JSON in
`expected`. The test compares typed inputs, including order, conditions and
output defaults. For a request that should be declined, write the reason in
`problem`. The test requires an explicit problem report and leaves its wording
to the model. An endpoint failure fails the run.

The test runs without an API signing credential, Job, worker or checkpoints.
The dated test record under `tmp/` lists the cases and any differences.
