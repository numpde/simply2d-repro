"""Check the shipped CPU configuration's nested budgets before engine effects."""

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
        self.assertGreater(config["service"]["maximum_terminal_bytes"], scientific)
        self.assertEqual("cpu", config["model"]["device"])
        self.assertFalse(config["execution"]["error_policy"]["retry_scientific_failures"])
