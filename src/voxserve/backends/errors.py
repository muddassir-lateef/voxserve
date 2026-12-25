"""Errors raised by the registry. All of them are loud by design."""


class BackendError(Exception):
    """Base class for registry errors."""


class UnknownBackend(BackendError):
    """No backend is registered under this name for this leg."""


class UnsupportedCapability(BackendError):
    """The chosen backend cannot do what the config or request needs."""


class BackendUnavailable(BackendError):
    """The backend exists, but its runtime is not installed here."""


class BackendContractError(BackendError):
    """A backend broke the contract: a bug in the backend, not in the config."""
