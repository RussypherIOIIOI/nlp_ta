"""Errors raised by the pipeline.

Every error carries a stable machine-readable `code` and a message for a
person. Messages never quote transcript content: they may be logged or shown
in places that must not hold personal data.
"""

from __future__ import annotations


class NlpTaError(Exception):
    """Base class; `code` is stable across versions, the message is not."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def as_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


class InputError(NlpTaError):
    """The input cannot be analysed: wrong format, too large, empty or undecodable."""


class ProviderUnavailable(NlpTaError):
    """No provider is installed for a stage, so the stage cannot run."""
