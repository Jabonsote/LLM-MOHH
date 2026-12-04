"""Static safety checks for generated source."""

import pytest

from mohh.infrastructure import extract_source, validate_source


def test_extract_source_accepts_one_python_fence():
    assert extract_source("answer\n```python\ndef op(x):\n    return x\n```") == (
        "def op(x):\n    return x"
    )


def test_validation_reports_functions_without_execution():
    result = validate_source("def op(x, y):\n    return x\n")
    assert result.function_names == ("op",)
    assert result.imports == ()


@pytest.mark.parametrize(
    "source",
    [
        "import os\ndef op(x):\n    return x",
        "def op(x):\n    return eval(x)",
        "def op(x):\n    return __import__('os')",
        "def op(x):\n    return x.system()",
        "def op(x):\n    return getattr(x, 'system')",
        "def op(x):\n    return x.__class__",
    ],
)
def test_validation_rejects_unsafe_source(source):
    with pytest.raises(ValueError):
        validate_source(source)


def test_validation_rejects_multiple_blocks_and_missing_function():
    with pytest.raises(ValueError, match="multiple"):
        validate_source("```python\ndef a(): pass\n```\n```python\ndef b(): pass\n```")
    with pytest.raises(ValueError, match="define a function"):
        validate_source("x = 1")
