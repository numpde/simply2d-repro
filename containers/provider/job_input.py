"""Public Job settings share the worker's molecular collection contract."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import get_args
from unicodedata import normalize

from provider_core.conversation import ToolFinished, ToolRejected
from provider_core.input_tool import InputToolDefinition
from provider_core.interpreter import ModelReportedInterpretationProblem
from provider_core.interpreter_settings import InterpreterSettings, ManagedInterpreter
from provider_core.payload import JsonDataclassCodec, PayloadRejected
from provider_core.result_verbosity import ResultVerbosity
from wire import Nucleus, PredictionEntry, PredictionRequest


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
ISOTOPE = re.compile(r"(?<![\w\[])(" + "|".join(get_args(Nucleus)) + r")\b")


def requires_interpreter(specification: str) -> bool:
    """Keep malformed structured requests on the direct JSON path."""

    return not specification.lstrip().startswith(("{", "["))


def input_pre_start_delay_seconds(interpreter_settings: InterpreterSettings, specification_bytes: bytes) -> float:
    """Only prose needs an available interpreter before accepting work."""

    if not requires_interpreter(specification_bytes.decode("utf-8")):
        return 0.0

    return min(interpreter_service.retry_seconds for interpreter_service in interpreter_settings.services)


def require_source_evidence(request_text: str, molecules: list[PredictionEntry]) -> None:
    """Check explicit molecular facts before accepting a model proposal."""
    source_text = normalize("NFKC", request_text)
    source_nuclei = set(ISOTOPE.findall(source_text))
    proposed_nuclei = {nucleus for molecule in molecules for nucleus in molecule.nuclei}

    if source_nuclei and (source_nuclei != proposed_nuclei):
        raise ToolRejected("Match the isotope labels in the request exactly.")

    # Match the proposed structures literally. Only isotope and condition text
    # can be normalized without changing the meaning of a SMILES string.
    proposed_smiles = {molecule.smiles for molecule in molecules}

    structures = "|".join(re.escape(smiles) for smiles in sorted(proposed_smiles, key=len, reverse=True))
    occurrences = iter(re.findall(rf"""(?:^|[\s,;:="'`“])\(?({structures})\)?[.!?]?(?=$|[\s,;"'`”])""", request_text))
    next_smiles = next(occurrences, None)
    previous_smiles = None
    reported_solvents = set()

    for molecule in molecules:
        solvent = normalize("NFKC", molecule.solvent) if molecule.solvent is not None else None
        entry_label = normalize("NFKC", molecule.entry_id) if molecule.entry_id is not None else None

        for supplied_text in (solvent, entry_label):
            if supplied_text is None:
                continue

            if not (supplied_text.strip() and re.search(rf"(?<!\w){re.escape(supplied_text)}(?!\w)", source_text)):
                raise ToolRejected("Copy solvent names and entry labels from the request. Omit missing values.")

        if molecule.smiles.strip() and (molecule.smiles == next_smiles):
            previous_smiles = next_smiles
            next_smiles = next(occurrences, None)

            reported_solvents.clear()
        elif not (
            (molecule.smiles == previous_smiles) and
            (solvent is not None) and
            (None not in reported_solvents) and
            (solvent not in reported_solvents)
        ):
            raise ToolRejected("Copy complete SMILES in order. Reuse one occurrence only for distinct supplied solvents.")

        reported_solvents.add(solvent)

    if next_smiles is not None:
        raise ToolRejected("Include every occurrence of a repeated structure, in order.")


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

        require_source_evidence(specification, job_input.entries)

        # Independently specified samples must not borrow each other's conditions.
        sample_lines = [line for line in specification.splitlines() if ISOTOPE.search(normalize("NFKC", line))]

        if len(sample_lines) > 1:
            if not (len(sample_lines) == len(job_input.entries)):
                raise ToolRejected("Submit one entry for each sample line containing isotope labels, in order.")

            for (sample_line, molecule) in zip(sample_lines, job_input.entries, strict=True):
                require_source_evidence(sample_line, [molecule])

        return ToolFinished(job_input)

    require_execution()

    interpretation = await interpreter.run(
        messages=[{"role": "system", "content": INTERPRETER_PROMPT}, {"role": "user", "content": specification}],
        tools=[INPUT_TOOL.definition, PROBLEM_TOOL.definition],
        dispatch=dispatch,
    )

    return interpretation.value
