"""Typed exceptions for Compliance Planner Agent REST API and transport failures."""


class ComplianceAgentError(Exception):
    retryable = False

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_type: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type
        self.retry_after = retry_after


class APIConnectionError(ComplianceAgentError):
    retryable = True


class APITimeoutError(ComplianceAgentError):
    retryable = True


class ResponseError(ComplianceAgentError):
    pass


class InvalidRequestError(ComplianceAgentError):
    pass


class BudgetExceededError(ComplianceAgentError):
    pass


class RateLimitedError(ComplianceAgentError):
    retryable = True


class ServiceUnavailableError(ComplianceAgentError):
    retryable = True


class UpstreamTimeoutError(ComplianceAgentError):
    retryable = True


class UpstreamError(ComplianceAgentError):
    retryable = True


class UpstreamRejectedError(UpstreamError):
    retryable = False


class ModelOutputInvalidError(UpstreamError):
    retryable = False


class ServerError(ComplianceAgentError):
    retryable = True
