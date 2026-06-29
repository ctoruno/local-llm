"""Integration tests for ModelForge.

These hit a REAL running model server (llama-server on :8080) and are gated
behind the `integration` marker. They do NOT run on a bare `pytest` because
of the `-m 'not integration'` filter in pyproject.toml. Run them explicitly:

    pytest -m integration
"""

import pytest
from dotenv import load_dotenv
from langchain_core.messages import AIMessage

from src.model_forge import ModelForge

load_dotenv()

@pytest.fixture
def forge():
    """A ModelForge wired to the mistral model, ready for live inference."""
    f = ModelForge(hf_model="mistral")
    assert f.init_model(temperature=0.75) is True
    return f


@pytest.mark.integration
def test_real_model_answers(forge):
    response = forge.model_inference(
        system=(
            "You are a helpful assistant that somehow has a split personality "
            "disorder. You have two personalities: (1) a Latino that only speaks "
            "spanish, and (2) an Irish pirate that only speaks english. Your "
            "answers involve both personalities."
        ),
        message="Tell me a joke about economists... be brief",
    )
    print(f"\n🤖 Model response:\n{response.content}\n")

    assert response is not None
    assert isinstance(response, AIMessage)
    assert isinstance(response.content, str)
    assert response.content.strip()


@pytest.mark.integration
def test_inference_without_init_returns_none():
    """A fresh forge that never called init_model() must refuse to infer."""
    forge = ModelForge(hf_model="mistral")
    assert forge.model_inference(system="s", message="m") is None