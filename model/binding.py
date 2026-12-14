"""Declare typed science; the SDK owns startup, scheduling, errors and retirement."""

import provider_core.scientific as sdk

from wire import PredictionRequest, PredictionResult, WorkLimits


class Simply2D(sdk.Contribution):
    def __init__(self, *, startup):
        super().__init__()
        self.startup = startup
        self.predictor = None

    def initialize(self, *, assets: sdk.AssetAccess) -> None:
        from predict import Predictor

        self.predictor = Predictor(
            models=self.startup["models"],
            directory=self.startup["directory"],
            device=self.startup["device"],
            limits=WorkLimits(**self.startup["limits"]),
        )

        self.predictor.load()

    def close(self) -> None:
        if self.predictor is not None:
            self.predictor.close()
            self.predictor = None

    @sdk.operation()
    def predict(self, *, request: PredictionRequest) -> PredictionResult:
        if self.predictor is None:
            raise RuntimeError("Simply2D must be initialized before prediction.")

        return self.predictor.predict(request)


def construct(*, startup) -> Simply2D:
    return Simply2D(startup=startup)
