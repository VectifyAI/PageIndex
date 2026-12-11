"""Offline contract for NVIDIA NIM model names (issue #734).

PageIndex documents NVIDIA NIM models with LiteLLM's ``nvidia_nim/`` prefix
and ``NVIDIA_NIM_API_KEY``. Both SDK lanes must hand that name to LiteLLM
unchanged: the model string is a routing token, not something PageIndex
rewrites. No API key, network call, or LiteLLM install is needed here.
"""

from pageindex.client import _agents_sdk_model_name

NIM_MODEL = "nvidia_nim/nvidia/nemotron-3.5-super-vl-120b-a12b"


def test_nim_model_reaches_litellm_unchanged_on_index_lane():
    """The index lane wraps an unknown provider prefix in ``litellm/``
    without touching the model id after it (client._agents_sdk_model_name)."""
    wire = _agents_sdk_model_name(NIM_MODEL)
    assert wire == "litellm/" + NIM_MODEL
    # Removing the routing wrapper must give back the exact documented name.
    assert wire.removeprefix("litellm/") == NIM_MODEL


def test_nim_prefix_is_not_a_passthrough_prefix():
    """``nvidia_nim/`` is a LiteLLM route, unlike ``litellm/`` and ``openai/``
    which the SDK passes straight through (client.passthrough_prefixes)."""
    assert _agents_sdk_model_name(NIM_MODEL) != NIM_MODEL
    assert _agents_sdk_model_name("litellm/" + NIM_MODEL) == "litellm/" + NIM_MODEL
    assert _agents_sdk_model_name("openai/" + NIM_MODEL) == "openai/" + NIM_MODEL


def test_readme_documents_nvidia_nim_row():
    """The provider table in the README must carry the NIM row so users do
    not have to derive the prefix and key variable from LiteLLM's docs."""
    from pathlib import Path

    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    assert "| NVIDIA NIM |" in readme
    assert NIM_MODEL in readme
    assert "`NVIDIA_NIM_API_KEY`" in readme
    assert "NVIDIA_NIM_API_BASE" in readme
