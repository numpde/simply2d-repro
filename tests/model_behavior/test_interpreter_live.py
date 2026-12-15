"""Compare live Simply2D interpretations with the equivalent typed JSON requests."""

import json
from pathlib import Path
from unittest import IsolatedAsyncioTestCase

from job_input import INPUT_TOOL, interpret
from main import load_interpreter_settings
from provider_core.configuration import ConfigurationSnapshot
from provider_core.diagnostic_reporting import ReportingSettings
from provider_core.interpreter import InterpretationFailed, ModelReportedInterpretationProblem


class LiveInterpreterTests(IsolatedAsyncioTestCase):
    """Exercise the installed prompt and tools without submitting a Job."""

    async def test_interpretation(self) -> None:
        """Only an explicit problem report can satisfy a refusal case."""
        deployment = ConfigurationSnapshot.load("/config/provider.toml").document
        reporting = ReportingSettings.from_config(deployment)
        interpreter_settings = load_interpreter_settings(deployment["interpreter"])
        case_paths = sorted(Path(__file__).with_name("cases").glob("*.json"))

        self.assertTrue(case_paths, "The interpreter corpus is empty.")

        for case_path in case_paths:
            print(f"Interpreting {case_path.name}", flush=True)
            prose_case = json.loads(case_path.read_text(encoding="utf-8"))

            self.assertNotEqual("expected" in prose_case, "problem" in prose_case, case_path.name)

            expected_input = None

            if "expected" in prose_case:
                expected_input = INPUT_TOOL.decode(name=INPUT_TOOL.name, arguments=prose_case["expected"])

            try:
                interpreted_input = await interpret(
                    interpreter_settings.new_interpreter(reporting=reporting),
                    prose_case["specification"],
                    require_execution=lambda: None,
                )
            except InterpretationFailed as interpretation_error:
                if not (
                    interpretation_error.failures and
                    all(
                        isinstance(model_error, ModelReportedInterpretationProblem)
                        for (_, model_error) in interpretation_error.failures
                    )
                ):
                    raise

                interpreted_input = None

            with self.subTest(sample=case_path.name):
                self.assertEqual(
                    expected_input,
                    interpreted_input,
                    f"{expected_input=} {prose_case.get('problem', '')}\n"
                    f"{interpreted_input=}",
                )
