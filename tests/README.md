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
`provider/session_cases.py` uses the real Session, SDK request/result codecs and
verified Job input, replacing only the scientific-call boundary. Package markers
allow provider subdirectories to be discovered by the existing provider lane.

These cases require no downloaded checkpoints, GPU, network, API credentials or
external interpreter. They establish adapter contracts; numerical agreement with
the six published checkpoints belongs to the model qualification lane.
