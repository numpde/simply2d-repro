"""Capture one release selection and open its SDK-owned resident worker."""

from contextlib import asynccontextmanager
from dataclasses import dataclass
from provider_core.execution_setup import ExecutionSettings

from binding import Simply2D, construct
from wire import WorkLimits


@dataclass
class Provider:
    inference: object


def open_provider(deployment, *, selection, load_reporting=None):
    models = selection["models"]

    if [item["nucleus"] for item in models] != ["13C", "1H", "19F", "31P", "11B", "29Si"]:
        raise ValueError("Cannot configure Simply2D: select the complete ordered six-nucleus release.")

    limits = WorkLimits(**deployment["model"]["limits"])

    if limits.max_result_bytes > deployment["execution"]["operation_policy"]["reject_encoded_result_over_bytes"]:
        raise ValueError("Cannot configure Simply2D: scientific results exceed the execution result budget.")

    startup = {key: value for (key, value) in deployment["model"].items() if key != "release_file"}
    startup["models"] = models
    execution = ExecutionSettings(deployment["execution"])

    inference = execution.open_process_call(
        runner=deployment["runner"],
        contribution_type=Simply2D,
        constructor=construct,
        startup=startup,
        method=Simply2D.predict,
        load_reporting=load_reporting,
    )

    @asynccontextmanager
    async def resources():
        async with inference:
            yield Provider(inference)

    return resources()
