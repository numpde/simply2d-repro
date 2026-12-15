"""Map one Hub Attempt to the typed collection call and SDK result delivery."""

from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from enum import auto
from functools import partial
from hashlib import sha256

from job_input import INPUT_TOOL, interpret, requires_interpreter
from prediction_report import encode_report
from provider import Provider, open_provider

from provider_core.analysis import (
    AnalysisFailure,
    AnalysisOutcomeUnresolved,
    AnalysisSuccess,
    PreparedAnalysis,
    ReportCondition,
)

from provider_core.attempt_record import AcknowledgedAttempt, ProtectedEvidence
from provider_core.contribution_errors import ErrorCode, ScientificRejection
from provider_core.diagnostic_reporting import ReportingSettings
from provider_core.interpreter import InterpretationFailed, InterpretationInputRejected
from provider_core.interpreter_settings import InterpreterSettings
from provider_core.payload import PayloadRejected
from provider_core.validation.upstream.nmr.v1.job_input import VerifiedJobInput
from wire import PredictionRequest, require_complete_result


DISPLAY_NAME = "Simply2D"
CONSUMER_ID = "simply2d"


class FailureCode(ErrorCode):
    """Public refusals whose original diagnostics remain owned by the SDK."""

    INVALID_INPUT = auto()
    INTERPRETATION_FAILED = auto()
    INPUT_REJECTED = auto()


def open_application(
    *,
    deployment: Mapping,
    release_document: Mapping,
    interpreter_settings: InterpreterSettings,
    load_reporting: Callable[[], ReportingSettings] | None = None,
) -> AbstractAsyncContextManager:
    """Own scientific residence and construct one typed session per Attempt."""

    configured_provider = open_provider(
        deployment=deployment,
        release_document=release_document,
        load_reporting=load_reporting
    )

    @asynccontextmanager
    async def resources() -> AsyncIterator[tuple[Provider, Callable[..., Session]]]:
        async with configured_provider as provider:
            new_session = partial(
                Session,
                provider,
                interpreter_settings=interpreter_settings,
                load_reporting=load_reporting
            )

            yield (provider, new_session)

    return resources()


class Session:
    """Own one Attempt's prepared input and complete scientific report."""

    def __init__(
        self,
        provider: Provider,
        *,
        interpreter_settings: InterpreterSettings,
        load_reporting: Callable[[], ReportingSettings] | None = None,
    ) -> None:
        self.provider = provider
        self.reporting = ReportingSettings.load() if load_reporting is None else load_reporting()
        self.interpreter_settings = interpreter_settings
        self.interpreter = None
        self.job_input = None
        self.prepared = None

    async def prepare(
        self,
        acknowledged: AcknowledgedAttempt,
        instructions: VerifiedJobInput,
        *,
        report_condition: ReportCondition,
    ) -> PreparedAnalysis | AnalysisFailure:
        """Decode the collection without dispatch and retain a single-use handle."""

        try:
            specification = instructions.specification_text

            if requires_interpreter(specification):
                self.interpreter = self.interpreter_settings.new_interpreter(reporting=self.reporting)

                job_input = await interpret(
                    self.interpreter,
                    specification,
                    require_execution=report_condition.require_execution
                )
            else:
                job_input = INPUT_TOOL.codec.decode(instructions.specification_bytes)
        except PayloadRejected as invalid_input:
            return AnalysisFailure(
                code=FailureCode.INVALID_INPUT,
                message="Check the Simply2D entries, selected nuclei and optional output settings.",
                error=invalid_input,
                reporting=self.reporting,
                diagnostic_secrets=self.interpreter_settings.diagnostic_secrets,
            )
        except (InterpretationFailed, InterpretationInputRejected) as interpretation_error:
            return AnalysisFailure(
                code=FailureCode.INTERPRETATION_FAILED,
                message="Could not interpret the requested structures and nuclei. Supply explicit SMILES and nuclei or submit entries as JSON.",
                error=interpretation_error,
                reporting=self.reporting,
                diagnostic_secrets=self.interpreter_settings.diagnostic_secrets,
            )

        report_condition.require_execution()
        self.job_input = job_input

        self.prepared = PreparedAnalysis(
            ProtectedEvidence("simply2d.input_digest.v1", sha256(instructions.specification_bytes).hexdigest().encode())
        )

        return self.prepared

    async def execute(
        self,
        prepared: PreparedAnalysis,
        *,
        report_condition: ReportCondition,
    ) -> AnalysisSuccess | AnalysisFailure:
        """Dispatch once and publish only a report matching the issued collection."""

        if (prepared is None) or (prepared is not self.prepared):
            raise ValueError("Cannot execute Simply2D: this session requires its unused prepared input.")

        self.prepared = None

        scientific_request = PredictionRequest(self.job_input.entries)

        try:
            scientific_report = await self.provider.inference(
                scientific_input=scientific_request,
                require_execution=report_condition.require_execution
            )

            require_complete_result(scientific_request, scientific_report)
            public_report = encode_report(self.job_input, scientific_report, self.provider.max_result_bytes)
        except ScientificRejection as scientific_refusal:
            return AnalysisFailure(
                code=FailureCode.INPUT_REJECTED,
                message="The collection exceeds Simply2D's configured scientific work or result allowance.",
                error=scientific_refusal,
                reporting=self.reporting,
                diagnostic_secrets=self.interpreter_settings.diagnostic_secrets,
            )
        except Exception as error:
            raise AnalysisOutcomeUnresolved("Simply2D did not return a verified scientific report") from error

        return AnalysisSuccess(
            result=public_report,
            evidence=ProtectedEvidence("simply2d.result_digest.v1", sha256(public_report.content).hexdigest().encode()),
        )

    async def retire(self) -> None:
        """Release this Attempt's input while the SDK owns scientific settlement."""
        self.prepared = None
        self.job_input = None

        if self.interpreter is not None:
            await self.interpreter.retire()
