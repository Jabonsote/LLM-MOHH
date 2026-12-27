"""Typed candidate-generation failures safe to retry without assigning fitness."""


def classify_operator_failure(error: BaseException) -> str:
    """Map sandbox contract failures to the repairable operator category."""
    message = str(error).lower()
    if "timed out" in message and (
        "sandbox" in message
        or "workerfailure" in message
        or "isolated execution" in message
    ):
        return "SandboxTimeout"
    if "sandbox" in message and (
        "crossover" in message or "permutation" in message or "output" in message
    ):
        return "SandboxedOperatorError"
    return type(error).__name__


class ProbeFailure(ValueError):
    """A preflight failure, distinct from fitness and from optional diagnostics."""

    def __init__(self, cause_type: str, message: str):
        self.cause_type = cause_type
        super().__init__(message)


class InvalidProposalError(ValueError):
    """The generated response could not be turned into a valid candidate."""

    def __init__(
        self,
        stage: str,
        cause_type: str,
        request_id: str | None = None,
        response_received: bool = False,
        retryable: bool | None = None,
    ):
        if stage not in ("validation", "parsing", "provider"):
            raise ValueError("invalid proposal failure stage")
        if not isinstance(cause_type, str) or not cause_type:
            raise ValueError("proposal failure cause type is required")
        self.stage = stage
        self.cause_type = cause_type
        self.request_id = request_id
        self.response_received = response_received
        if retryable is not None and type(retryable) is not bool:
            raise ValueError("proposal retryable status must be boolean or unknown")
        self.retryable = retryable
        super().__init__(f"proposal {stage} failed ({cause_type})")


class LLaMEAEvaluationError(RuntimeError):
    """A cohort could not be scored; callers must not invent candidate fitness."""

    def __init__(
        self,
        candidate_ids: tuple[str, ...],
        cause_type: str,
        retryable: bool | None = None,
    ) -> None:
        if (
            not isinstance(candidate_ids, tuple)
            or not candidate_ids
            or any(
                not isinstance(candidate_id, str) or not candidate_id.strip()
                for candidate_id in candidate_ids
            )
        ):
            raise ValueError("evaluation failure candidate IDs are invalid")
        if not isinstance(cause_type, str) or not cause_type.strip():
            raise ValueError("evaluation failure cause type is required")
        self.candidate_ids = candidate_ids
        self.cause_type = cause_type
        if retryable is not None and type(retryable) is not bool:
            raise ValueError("evaluation retryable status must be boolean or unknown")
        self.retryable = retryable
        super().__init__(f"candidate cohort evaluation failed ({cause_type})")
