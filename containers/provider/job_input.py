"""Public Job settings share the worker's molecular collection contract."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from provider_core.conversation import ToolFinished, ToolRejected
from provider_core.input_tool import InputToolDefinition
from provider_core.interpreter import ModelReportedInterpretationProblem
from provider_core.interpreter_settings import InterpreterSettings, ManagedInterpreter
from provider_core.payload import JsonDataclassCodec, PayloadRejected
from provider_core.result_verbosity import ResultVerbosity
from wire import PredictionRequest


@dataclass(frozen=True)
class OutputSettings:
    """Select reporting detail and significant figures independently of inference."""

    verbosity: ResultVerbosity = ResultVerbosity.MEDIUM
    shift_significant_digits: int = 4

    def __post_init__(self) -> None:
        """Bound report precision independently of the checkpoint precision."""
        maximum_digits = 10

        if not (1 <= self.shift_significant_digits <= maximum_digits):
            raise ValueError(f"Cannot display shifts with {self.shift_significant_digits=}: select 1 through {maximum_digits}.")


@dataclass(frozen=True)
class JobInput(PredictionRequest):
    """Accept the same ordered entries with optional public presentation settings."""

    output: OutputSettings = OutputSettings()


@dataclass(frozen=True)
class InterpretationProblem:
    """A model's explanation is an unverified claim about the source."""

    explanation: str

    def __post_init__(self) -> None:
        if not (self.explanation.strip() and ("\0" not in self.explanation)):
            raise ValueError("Explain the missing or ambiguous input in nonblank, NUL-free text.")


INPUT_TOOL = InputToolDefinition(
    name="submit_input",
    description="Submit the ordered structures, requested nuclei, conditions and optional report settings.",
    codec=JsonDataclassCodec.for_type(JobInput),
)

PROBLEM_TOOL = InputToolDefinition(
    name="report_interpretation_problem",
    description="Explain which missing or ambiguous facts prevent a complete submission.",
    codec=JsonDataclassCodec.for_type(InterpretationProblem),
)

INTERPRETER_PROMPT = Path(__file__).with_name("prompts").joinpath("interpreter.md").read_text(encoding="utf-8")


def requires_interpreter(specification: str) -> bool:
    """Keep malformed structured requests on the direct JSON path."""

    return not specification.lstrip().startswith(("{", "["))


def input_pre_start_delay_seconds(interpreter_settings: InterpreterSettings, specification_bytes: bytes) -> float:
    """Only prose needs an available interpreter before accepting work."""

    if not requires_interpreter(specification_bytes.decode("utf-8")):
        return 0.0

    return min(interpreter_service.retry_seconds for interpreter_service in interpreter_settings.services)


async def interpret(
    interpreter: ManagedInterpreter,
    specification: str,
    *,
    require_execution: Callable[[], None],
) -> JobInput:
    """Allow proposal corrections without granting an interpreter any scientific calls."""

    async def dispatch(name: str, arguments: dict[str, object], *, not_after: float) -> ToolFinished:
        require_execution()

        try:
            if name == PROBLEM_TOOL.name:
                reported_problem = PROBLEM_TOOL.decode(name=name, arguments=arguments)

                raise ModelReportedInterpretationProblem(model_summary=reported_problem.explanation)

            job_input = INPUT_TOOL.decode(name=name, arguments=arguments)
        except PayloadRejected as invalid_proposal:
            raise ToolRejected(invalid_proposal) from invalid_proposal

        remaining_text = specification
        previous_smiles = None

        for molecule in job_input.entries:
            # One structure may be requested under several consecutive conditions.
            if molecule.smiles == previous_smiles:
                continue

            source_match = re.search(
                rf"""(?:^|[\s,;:="'`“])\(?{re.escape(molecule.smiles)}\)?[.!?]?(?=$|[\s,;"'`”])""",
                remaining_text,
            )

            if not (molecule.smiles.strip() and source_match):
                raise ToolRejected("Copy each complete SMILES in source order or report the missing structure.")

            remaining_text = remaining_text[source_match.end() :]
            previous_smiles = molecule.smiles

        return ToolFinished(job_input)

    require_execution()

    interpretation = await interpreter.run(
        messages=[{"role": "system", "content": INTERPRETER_PROMPT}, {"role": "user", "content": specification}],
        tools=[INPUT_TOOL.definition, PROBLEM_TOOL.definition],
        dispatch=dispatch,
    )

    return interpretation.value
