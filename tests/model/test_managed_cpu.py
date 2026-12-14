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
    async def test_actual_binding_reuses_worker_and_joins_retirement(self) -> None:
        with Path("/deployment.toml").open("rb") as source:
            deployment = tomllib.load(source)

        with Path("/release.toml").open("rb") as source:
            selection = tomllib.load(source)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            for name in ("endpoint", "scratch", "status"):
                (root / name).mkdir(mode=0o700)

            lease = root / "endpoint/.owner-session.lock"

            lease.touch(mode=0o600)
            socket = root / "endpoint/runner.sock"

            # Start the installed supervisor; all scientific child creation,
            # control, interruption and retirement stay in the SDK.
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "provider_core.runner",
                    "--role",
                    "simply2d",
                    "--socket",
                    str(socket),
                    "--scratch",
                    str(root / "scratch"),
                    "--status-directory",
                    str(root / "status"),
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
                startup = {key: value for (key, value) in deployment["model"].items() if key != "release_file"}
                startup["models"] = selection["models"]
                runner = {**deployment["runner"], "socket": str(socket), "lease_file": str(lease)}

                call = ExecutionSettings(deployment["execution"]).open_process_call(
                    runner=runner,
                    contribution_type=Simply2D,
                    constructor=construct,
                    startup=startup,
                    method=Simply2D.predict,
                )

                async with call:
                    host = call.host
                    operation = host.session.operation

                    request = PredictionRequest(
                        [
                            PredictionEntry("COc1ccc(F)cc1", ["13C", "1H", "19F"]),
                            PredictionEntry("CP(C)(C)=O.B(O)(O)O.C[Si](C)(C)C", ["31P", "11B", "29Si"]),
                        ]
                    )

                    first = await call(scientific_input=request)
                    second = await call(scientific_input=request)

                    require_complete_result(request, first)
                    self.assertEqual(first, second)
                    self.assertIs(call.host, host)
                    self.assertEqual(host.session.operation, operation)

                retirement = host.session.retirement

                self.assertIsNotNone(retirement)
                self.assertTrue(retirement.scratch_released)
                self.assertEqual([], list((root / "scratch").iterdir()))

                print(
                    json.dumps(
                        {
                            "phase": "managed-cpu-reuse",
                            "runtime": first.runtime,
                            "same_worker_operation": operation,
                            "retired": True,
                            "scratch_released": retirement.scratch_released,
                        }
                    ),
                    flush=True,
                )
            finally:
                process.send_signal(signal.SIGINT)
                await asyncio.to_thread(process.wait, 30)

            self.assertEqual(0, process.returncode)
