"""Thin command-line facade over framework use cases."""

from typing import Sequence

from mohh._cli_dispatch import dispatch
from mohh.cli_parser import build_parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        dispatch(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0
