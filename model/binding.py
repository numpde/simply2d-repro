"""Declare typed science; the SDK owns startup, scheduling, errors and retirement."""

from collections.abc import Mapping

import provider_core.scientific as sdk
from wire import PredictionRequest, PredictionResult, WorkLimits


class Simply2D(sdk.Contribution):
    """Expose the complete predictor through the SDK's serialized operation."""

    def __init__(self, *, startup: Mapping) -> None:
        super().__init__()
        self.startup = startup
        self.predictor = None

    def initialize(self, *, assets: sdk.AssetAccess) -> None:
        """Import science in the worker and retain partial state for SDK cleanup."""
        from prediction import Predictor

        self.predictor = Predictor(
            models=self.startup["models"],
            directory=self.startup["directory"],
            device=self.startup["device"],
            limits=WorkLimits(**self.startup["limits"]),
        )

        self.predictor.load()

    def close(self) -> None:
        """Release the retained predictor, including incomplete initialization."""

        if self.predictor is not None:
            self.predictor.close()
            self.predictor = None

    @sdk.operation()
    def predict(self, *, request: PredictionRequest) -> PredictionResult:
        """Execute one ordered candidate collection through the loaded models."""

        if self.predictor is None:
            raise RuntimeError("Simply2D must be initialized before prediction.")

        return self.predictor.predict(request)


def construct(*, startup: Mapping) -> Simply2D:
    """Construct without loading; initialization remains the SDK's responsibility."""

    return Simply2D(startup=startup)
