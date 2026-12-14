"""Qualify this binding through the actual SDK runner, warm calls and retirement."""

import asyncio
import json
import signal
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from unittest import IsolatedAsyncioTestCase

from binding import Simply2D, construct
from provider_core.execution_setup import ExecutionSettings
from wire import PredictionEntry, PredictionRequest, require_complete_result


class ManagedCPUChecks(IsolatedAsyncioTestCase):
    """Observe resident scientific calls through the installed SDK supervisor."""

    async def test_actual_binding_reuses_worker_and_joins_retirement(self) -> None:
        """Retire only after two calls have reused the same worker operation."""

        with Path("/config/provider.toml").open("rb") as provider_configuration_file:
            provider_configuration = tomllib.load(provider_configuration_file)

        with Path(provider_configuration["model"]["release_file"]).open("rb") as release_selection_file:
            release_selection = tomllib.load(release_selection_file)

        with tempfile.TemporaryDirectory() as runner_directory_path:
            runner_directory = Path(runner_directory_path)

            for runner_subdirectory in ("endpoint", "scratch", "status"):
                (runner_directory / runner_subdirectory).mkdir(mode=0o700)

            owner_lease = runner_directory / "endpoint/.owner-session.lock"

            owner_lease.touch(mode=0o600)
            runner_socket = runner_directory / "endpoint/runner.sock"

            # Start the installed supervisor; all scientific child creation,
            # control, interruption and retirement stay in the SDK.
            runner_process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "provider_core.runner",
                    "--role",
                    "simply2d",
                    "--socket",
                    str(runner_socket),
                    "--scratch",
                    str(runner_directory / "scratch"),
                    "--status-directory",
                    str(runner_directory / "status"),
                    "--owner-session-lifetime",
                    "--startup-seconds",
                    "30",
                    "--terminate-seconds",
                    "10",
                    "--kill-seconds",
                    "5",
                    "--cleanup-seconds",
                    "10",
                    "--",
                    sys.executable,
                    "-m",
                    "provider_core.process_worker",
                ]
            )

            try:
                startup_settings = {
                    setting_name: setting_value
                    for (setting_name, setting_value) in provider_configuration["model"].items()
                    if setting_name != "release_file"
                }

                startup_settings["models"] = release_selection["models"]

                runner_settings = {
                    **provider_configuration["runner"],
                    "socket": str(runner_socket),
                    "lease_file": str(owner_lease),
                }

                prediction_call = ExecutionSettings(provider_configuration["execution"]).open_process_call(
                    runner=runner_settings,
                    contribution_type=Simply2D,
                    constructor=construct,
                    startup=startup_settings,
                    method=Simply2D.predict,
                )

                async with prediction_call:
                    worker_host = prediction_call.host
                    worker_operation = worker_host.session.operation

                    prediction_request = PredictionRequest(
                        [
                            PredictionEntry("COc1ccc(F)cc1", ["13C", "1H", "19F"]),
                            PredictionEntry("CP(C)(C)=O.B(O)(O)O.C[Si](C)(C)C", ["31P", "11B", "29Si"]),
                        ]
                    )

                    first_report = await prediction_call(scientific_input=prediction_request)
                    second_report = await prediction_call(scientific_input=prediction_request)

                    require_complete_result(prediction_request, first_report)
                    self.assertEqual(first_report, second_report)
                    self.assertIs(prediction_call.host, worker_host)
                    self.assertEqual(worker_host.session.operation, worker_operation)

                worker_retirement = worker_host.session.retirement

                self.assertIsNotNone(worker_retirement)
                self.assertTrue(worker_retirement.scratch_released)
                self.assertEqual([], list((runner_directory / "scratch").iterdir()))

                print(
                    json.dumps(
                        {
                            "phase": "managed-cpu-reuse",
                            "runtime": first_report.runtime,
                            "same_worker_operation": worker_operation,
                            "retired": True,
                            "scratch_released": worker_retirement.scratch_released,
                        }
                    ),
                    flush=True,
                )
            finally:
                runner_process.send_signal(signal.SIGINT)
                await asyncio.to_thread(runner_process.wait, 30)

            self.assertEqual(0, runner_process.returncode)
