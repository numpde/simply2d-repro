"""Map one Hub Attempt to the typed collection call and SDK result delivery."""

from contextlib import asynccontextmanager
from enum import auto
from functools import partial
from hashlib import sha256

from provider_core.analysis import AnalysisFailure, AnalysisOutcomeUnresolved, AnalysisSuccess, PreparedAnalysis
from provider_core.attempt_record import ProtectedEvidence
from provider_core.contribution_errors import ErrorCode, ScientificRejection
from provider_core.diagnostic_reporting import ReportingSettings
from provider_core.payload import EncodedPayload, JsonDataclassCodec, PayloadRejected

from provider import open_provider
from wire import PredictionRequest, PredictionResult, require_complete_result

DISPLAY_NAME = "Simply2D"
CONSUMER_ID = "simply2d"


class FailureCode(ErrorCode):
    INVALID_INPUT = auto()
    INPUT_REJECTED = auto()


def open_application(deployment, *, clients, selection, load_reporting=None):
    configured = open_provider(deployment, selection=selection, load_reporting=load_reporting)

    @asynccontextmanager
    async def resources():
        async with configured as provider:
            yield (provider, partial(Session, provider, load_reporting=load_reporting), None)

    return resources()


class Session:
    def __init__(self, provider, *, load_reporting=None):
        self.provider = provider
        self.reporting = ReportingSettings.load() if load_reporting is None else load_reporting()
        self.codec = JsonDataclassCodec(format="simply2d.request.v1", value_type=PredictionRequest)
        self.request = None
        self.prepared = None

    async def prepare(self, acknowledged, instructions, *, report_condition):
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

    async def execute(self, prepared, *, report_condition):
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

    async def retire(self):
        self.prepared = None
        self.request = None
