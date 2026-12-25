"""An example names the device it embeds on (#729).

Without one, sentence-transformers picks the GPU of a Mac, where a call can time out on a virtual machine such as a CI runner.
"""

import ast
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
MODEL_LOADS = [
    pytest.param(call, id=f"{path.name}:{call.lineno}")
    for path in sorted(EXAMPLES.glob("*.py"))
    for call in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
    if isinstance(call, ast.Call) and ast.unparse(call.func) == "SentenceTransformer"
]


def test_the_examples_load_embedding_models():
    assert MODEL_LOADS  # else the test below checks nothing


@pytest.mark.parametrize("call", MODEL_LOADS)
def test_an_embedding_model_is_loaded_on_a_named_device(call):
    assert "device" in [keyword.arg for keyword in call.keywords], ast.unparse(call)
