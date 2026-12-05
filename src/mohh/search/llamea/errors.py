"""Typed candidate-generation failures safe to retry without assigning fitness."""


class InvalidProposalError(ValueError):
    """The generated response could not be turned into a valid candidate."""

    def __init__(
        self,
        stage: str,
        cause_type: str,
        request_id: str | None = None,
        response_received: bool = False,
    ):
        if stage not in ("validation", "parsing"):
            raise ValueError("invalid proposal failure stage")
        if not isinstance(cause_type, str) or not cause_type:
            raise ValueError("proposal failure cause type is required")
        self.stage = stage
        self.cause_type = cause_type
        self.request_id = request_id
        self.response_received = response_received
        super().__init__(f"proposal {stage} failed ({cause_type})")
