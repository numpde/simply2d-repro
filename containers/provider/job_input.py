"""Public Job settings share the worker's molecular collection contract."""

from dataclasses import dataclass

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
