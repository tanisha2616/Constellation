class ConstellationError(Exception):
    def __init__(self, operation: str, value: object, fix: str):
        self.operation = operation
        self.value = value
        self.fix = fix
        super().__init__(f"{operation} failed (value={value!r}). Suggested fix: {fix}")


class AudioError(ConstellationError):
    pass


class TransformError(ConstellationError):
    pass


class PeakError(ConstellationError):
    pass


class FingerprintError(ConstellationError):
    pass


class SynthesisError(ConstellationError):
    pass


class PlotError(ConstellationError):
    pass
