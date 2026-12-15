"""Check each CPU deployment's nested budgets before engine effects."""

import tomllib
from pathlib import Path
from unittest import TestCase


class CpuDeploymentTests(TestCase):
    def test_result_budgets_and_scientific_retry_policy(self) -> None:
        for deployment in ("localhost", "nmr-dapp32-com"):
            with self.subTest(deployment=deployment):
                self._check_cpu_configuration(Path("deployments", deployment, "config", "provider.toml"))

    def _check_cpu_configuration(self, configuration_path: Path) -> None:
        with configuration_path.open("rb") as provider_file:
            provider = tomllib.load(provider_file)

        scientific_result_bytes = provider["model"]["limits"]["max_result_bytes"]
        execution = provider["execution"]
        encoded_result_bytes = execution["operation_policy"]["reject_encoded_result_over_bytes"]

        self.assertLessEqual(scientific_result_bytes, encoded_result_bytes)
        self.assertLessEqual(encoded_result_bytes, execution["host"]["result_bytes"])
        self.assertGreater(provider["service"]["maximum_terminal_bytes"], scientific_result_bytes)
        self.assertEqual("cpu", provider["model"]["device"])
        self.assertFalse(execution["error_policy"]["retry_scientific_failures"])
