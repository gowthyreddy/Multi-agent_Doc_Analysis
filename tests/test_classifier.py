import socket

import pytest


def _ollama_running() -> bool:
    try:
        with socket.create_connection(("localhost", 11434), timeout=1):
            return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(not _ollama_running(), reason="requires Ollama running locally")


def test_classify_complexity_routes_by_difficulty():
    from app.classifier import classify_complexity

    assert classify_complexity("What is the capital of France?") == 1
    assert (
        classify_complexity(
            "How does the risk factor discussed in section 2 relate to the "
            "mitigation plan described in section 5?"
        )
        == 2
    )
    assert (
        classify_complexity(
            "Compare and critique the methodologies used across all three reports."
        )
        == 3
    )
