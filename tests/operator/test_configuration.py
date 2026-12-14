"""Check the shipped CPU configuration's nested budgets before engine effects."""

import subprocess
import tomllib
from pathlib import Path
from unittest import TestCase


class ConfigurationTests(TestCase):
    def test_result_allowances_fit_their_enclosing_owners(self) -> None:
        with Path("deployments/localhost/config/provider.toml").open("rb") as source:
            config = tomllib.load(source)

        scientific = config["model"]["limits"]["max_result_bytes"]
        encoded = config["execution"]["operation_policy"]["reject_encoded_result_over_bytes"]

        self.assertLessEqual(scientific, encoded)
        self.assertLessEqual(encoded, config["execution"]["host"]["result_bytes"])
        self.assertLessEqual(scientific, 786432)
        self.assertGreater(config["service"]["maximum_terminal_bytes"], scientific)
        self.assertEqual("cpu", config["model"]["device"])
        self.assertFalse(config["execution"]["error_policy"]["retry_scientific_failures"])

    def test_help_discovers_the_authored_model_recipes(self) -> None:
        result = subprocess.run(["make", "help"], capture_output=True, text=True, check=True)

        for command in ("weights/download", "weights/check", "test/model", "packages/acquire", "status"):
            self.assertIn(command, result.stdout)

        self.assertNotIn("weights/extract", result.stdout)
