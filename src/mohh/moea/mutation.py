"""Small pymoo mutation adapters."""

from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]


class NoMutation(Mutation):  # type: ignore[misc]
    """Explicit null object for experiments without mutation."""

    def _do(self, problem, values, **kwargs):  # type: ignore[no-untyped-def]
        return values
