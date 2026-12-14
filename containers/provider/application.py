"""Map one Hub Attempt to the typed collection call and SDK result delivery."""

from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from enum import auto
from functools import partial
from hashlib import sha256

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
from provider_core.payload import EncodedPayload, JsonDataclassCodec, PayloadRejected
from provider_core.validation.upstream.nmr.v1.job_input import VerifiedJobInput
from wire import PredictionRequest, PredictionResult, require_complete_result

from provider import Provider, open_provider

DISPLAY_NAME = "Simply2D"
CONSUMER_ID = "simply2d"


class FailureCode(ErrorCode):
    """Public refusals whose original diagnostics remain owned by the SDK."""

    INVALID_INPUT = auto()
    INPUT_REJECTED = auto()


def open_application(
    *,
    deployment: Mapping,
    release_document: Mapping,
    load_reporting: Callable[[], ReportingSettings] | None = None,
) -> AbstractAsyncContextManager:
    """Own scientific residence and construct one typed session per Attempt."""

    configured_provider = open_provider(
        deployment=deployment,
        release_document=release_document,
        load_reporting=load_reporting
    )

    @asynccontextmanager
    async def resources() -> AsyncIterator[tuple[Provider, Callable[..., Session], None]]:
        async with configured_provider as provider:
            yield (provider, partial(Session, provider, load_reporting=load_reporting), None)

    return resources()


class Session:
    """Own one Attempt's prepared input and complete scientific report."""

    def __init__(self, provider: Provider, *, load_reporting: Callable[[], ReportingSettings] | None = None) -> None:
        self.provider = provider
        self.reporting = ReportingSettings.load() if load_reporting is None else load_reporting()
        self.codec = JsonDataclassCodec(format="simply2d.request.v1", value_type=PredictionRequest)
        self.request = None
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
            self.request = self.codec.decode(instructions.specification_bytes)
        except PayloadRejected as error:
            return AnalysisFailure(
                code=FailureCode.INVALID_INPUT,
                message="Simply2D requires an entries collection with SMILES and selected nuclei.",
                error=error,
                reporting=self.reporting,
            )

        report_condition.require_execution()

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

        try:
            result = await self.provider.inference(
                scientific_input=self.request,
                require_execution=report_condition.require_execution
            )

            require_complete_result(self.request, result)
        except ScientificRejection as error:
            return AnalysisFailure(
                code=FailureCode.INPUT_REJECTED,
                message="The collection exceeds Simply2D's configured scientific work or result allowance.",
                error=error,
                reporting=self.reporting,
            )
        except Exception as error:
            raise AnalysisOutcomeUnresolved("Simply2D did not return a verified scientific report") from error

        payload = EncodedPayload(
            codec=JsonDataclassCodec(format="simply2d.prediction.v1", value_type=PredictionResult),
            value=result
        )

        return AnalysisSuccess(
            result=payload,
            evidence=ProtectedEvidence("simply2d.result_digest.v1", sha256(payload.content).hexdigest().encode()),
        )

    async def retire(self) -> None:
        """Release this Attempt's input while the SDK owns scientific settlement."""
        self.prepared = None
        self.request = None
