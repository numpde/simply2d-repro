"""Capture one release selection and open its SDK-owned resident worker."""

from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass

from binding import Simply2D, construct
from provider_core.diagnostic_reporting import ReportingSettings
from provider_core.execution_setup import ExecutionSettings
from provider_core.process_call import ProcessCall
from wire import WorkLimits


@dataclass
class Provider:
    """Keep one SDK-managed scientific call resident across Hub attempts."""

    inference: ProcessCall
    max_result_bytes: int


def open_provider(
    *,
    deployment: Mapping,
    release_document: Mapping,
    load_reporting: Callable[[], ReportingSettings] | None = None,
) -> AbstractAsyncContextManager[Provider]:
    """Validate captured scientific settings before entering the SDK host."""
    selected_checkpoints = release_document["models"]

    selected_nuclei = [checkpoint["nucleus"] for checkpoint in selected_checkpoints]

    if selected_nuclei != ["13C", "1H", "19F", "31P", "11B", "29Si"]:
        raise ValueError(f"Cannot configure Simply2D with {selected_nuclei=}: select the complete ordered six-nucleus release.")

    limits = WorkLimits(**deployment["model"]["limits"])

    scientific_result_bytes = limits.max_result_bytes
    encoded_result_bytes = deployment["execution"]["operation_policy"]["reject_encoded_result_over_bytes"]

    if scientific_result_bytes > encoded_result_bytes:
        raise ValueError(f"Cannot configure Simply2D: {scientific_result_bytes=} exceeds {encoded_result_bytes=}.")

    worker_settings = {key: value for (key, value) in deployment["model"].items() if key != "release_file"}
    worker_settings["models"] = selected_checkpoints
    execution_settings = ExecutionSettings(deployment["execution"])

    prediction_call = execution_settings.open_process_call(
        runner=deployment["runner"],
        contribution_type=Simply2D,
        constructor=construct,
        startup=worker_settings,
        method=Simply2D.predict,
        load_reporting=load_reporting,
    )

    @asynccontextmanager
    async def resources() -> AsyncIterator[Provider]:
        async with prediction_call:
            yield Provider(prediction_call, scientific_result_bytes)

    return resources()
