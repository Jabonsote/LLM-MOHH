"""A failed LLaMEA proposal generation attempt."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ProposalGenerationFailure:
    """A failed proposal or its evaluation; it has no score."""

    iteration: int
    retry: int
    stage: str
    cause_type: str
    request_id: str | None = None
    response_received: bool = False
    retryable: bool | None = None

    def __post_init__(self) -> None:
        if type(self.iteration) is not int or self.iteration < 0:
            raise ValueError("proposal failure iteration must be non-negative")
        if type(self.retry) is not int or self.retry < 0:
            raise ValueError("proposal failure retry must be non-negative")
        if self.stage not in ("validation", "parsing", "provider", "evaluation"):
            raise ValueError("proposal failure stage is invalid")
        if not isinstance(self.cause_type, str) or not self.cause_type:
            raise ValueError("proposal failure cause type is required")
        if self.request_id is not None and (
            not isinstance(self.request_id, str) or not self.request_id.strip()
        ):
            raise ValueError("proposal failure request identity is invalid")
        if type(self.response_received) is not bool:
            raise ValueError("proposal failure response status must be boolean")
        if self.retryable is not None and type(self.retryable) is not bool:
            raise ValueError("proposal failure retryable status must be boolean")
        if self.response_received and self.request_id is None:
            raise ValueError("received response requires a request identity")
