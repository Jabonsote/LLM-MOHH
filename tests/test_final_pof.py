"""Line-by-line POF format tests for Morales-compatible final fronts."""

import numpy as np
import pytest

from mohh.experiments.final_pof import pof_bytes, pof_rows


def test_pof_bytes_matches_morales_numeric_format():
    front = np.asarray([[0.0, 1.0], [-1.234567, 1000.0]])

    content = pof_bytes(front).decode("utf-8")

    assert content == ("# 2 2\n0.000000e+00 1.000000e+00\n-1.234567e+00 1.000000e+03\n")


def test_pof_rows_returns_header_and_exact_tokens():
    content = ("# 2 2\n0.000000e+00 1.000000e+00\n-1.234567e+00 1.000000e+03\n").encode(
        "utf-8"
    )

    n, m, rows = pof_rows(content)

    assert (n, m) == (2, 2)
    assert rows == (
        ("0.000000e+00", "1.000000e+00"),
        ("-1.234567e+00", "1.000000e+03"),
    )


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"", "empty"),
        (b"2 2\n1.000000e+00 1.000000e+00\n", "header"),
        (b"# x 2\n1.000000e+00\n", "counts"),
        (b"# 1 2\n1.000000e+00\n", "objective count"),
        (b"# 1 2\n1.000000e+00 2.000000e+00 3.000000e+00\n", "objective count"),
    ],
)
def test_pof_rows_rejects_corrupt_files(content, message):
    with pytest.raises(ValueError, match=message):
        pof_rows(content)
