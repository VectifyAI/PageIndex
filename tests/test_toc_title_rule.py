"""The no-TOC prompts ask for a short verbatim title, not a whole sentence (#341)."""
from unittest.mock import patch

from pageindex.page_index_classic import (
    _TITLE_RULE,
    generate_toc_continue,
    generate_toc_init,
)

TOC = '[{"structure": "1", "title": "Intro", "physical_index": "<physical_index_1>"}]'


def _captured_prompt(fn, *args):
    seen = {}

    def fake_llm(model=None, prompt=None, **kwargs):
        seen["prompt"] = prompt
        return TOC, "finished"

    with patch("pageindex.page_index_classic.llm_completion", fake_llm):
        fn(*args)
    return seen["prompt"]


def test_init_prompt_asks_for_a_short_verbatim_title():
    prompt = _captured_prompt(generate_toc_init, "<physical_index_1>\nbody\n<physical_index_1>")
    assert _TITLE_RULE in prompt
    assert "at most 12 words" in prompt
    assert "Never paraphrase" in prompt


def test_continue_prompt_asks_for_a_short_verbatim_title():
    prompt = _captured_prompt(
        generate_toc_continue, [{"structure": "1", "title": "Intro"}],
        "<physical_index_2>\nbody\n<physical_index_2>",
    )
    assert _TITLE_RULE in prompt
    assert "at most 12 words" in prompt


def test_the_original_title_instruction_is_kept():
    # Documents that do have a heading must still get it verbatim.
    assert "extract the original title from the text" in _TITLE_RULE
    assert "only fix the space inconsistency" in _TITLE_RULE


def test_each_prompt_states_the_title_rule_once():
    init = _captured_prompt(generate_toc_init, "<physical_index_1>\nx\n<physical_index_1>")
    cont = _captured_prompt(
        generate_toc_continue, [{"structure": "1", "title": "A"}],
        "<physical_index_2>\nx\n<physical_index_2>",
    )
    assert init.count("For the title, you need to extract") == 1
    assert cont.count("For the title, you need to extract") == 1
