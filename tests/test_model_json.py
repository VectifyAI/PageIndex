"""Reading JSON out of a model reply, and what the no-TOC steps do when there is none
(#99, #39)."""
import json
from unittest.mock import Mock, patch

import pytest

import pageindex.page_index_classic as classic
from pageindex.utils import extract_json, parse_model_json

SECTIONS = json.dumps([{"structure": "1", "title": "Intro", "physical_index": "<physical_index_1>"}])


# --- a reply that is valid JSON comes back as written ---------------------------

@pytest.mark.parametrize("reply, expected", [
    ('{"t": "None of the Above", "n": null}', {"t": "None of the Above", "n": None}),
    ('{"t": "Nonequilibrium  Methods"}', {"t": "Nonequilibrium  Methods"}),
    ('{"t": "a,}b", "u": "c,]d"}', {"t": "a,}b", "u": "c,]d"}),
    ('{"t": "True or False"}', {"t": "True or False"}),
    ('{"t": "line1\\nline2"}', {"t": "line1\nline2"}),
])
def test_valid_json_is_not_rewritten(reply, expected):
    assert parse_model_json(reply) == expected
    assert extract_json(reply) == expected


# --- slips repaired outside strings only ----------------------------------------

@pytest.mark.parametrize("reply, expected", [
    ('{"a": None}', {"a": None}),
    ('{"a": True, "b": False}', {"a": True, "b": False}),
    ('{"a": 1, }', {"a": 1}),
    ('{"a": [1, 2,\n  ],\n}', {"a": [1, 2]}),
    ('[{"x": 1},]', [{"x": 1}]),
])
def test_common_slips_are_repaired(reply, expected):
    assert parse_model_json(reply) == expected


def test_repair_leaves_strings_alone_when_something_else_needs_it():
    reply = '{"t": "None  of, }the Above", "n": None,}'
    assert parse_model_json(reply) == {"t": "None  of, }the Above", "n": None}


def test_a_raw_line_break_inside_a_string_becomes_a_space():
    assert parse_model_json('{"t": "line1\nline2"}') == {"t": "line1 line2"}


# --- where the JSON sits ---------------------------------------------------------

@pytest.mark.parametrize("reply", [
    '```json\n{"a": 1}\n```',
    '```\n{"a": 1}\n```',
    '```JSON\n{"a": 1}\n```',
    '```json\n{"a": 1}',                       # fence never closed
    'Sure, here it is:\n{"a": 1}\nHope that helps.',
    'Here:\n```json\n{"a": 1}\n```\nand ```x``` more',
    '  \n{"a": 1}\n  ',
])
def test_json_is_found_in_a_fence_or_among_prose(reply):
    assert parse_model_json(reply) == {"a": 1}


def test_a_fence_inside_a_json_string_is_not_the_reply_fence():
    reply = '{"summary": "run ```py\\nx = 1``` first"}'
    assert parse_model_json(reply) == {"summary": "run ```py\nx = 1``` first"}
    nested = '{"summary": "see ```{\\"a\\": 1}```"}'
    assert parse_model_json(nested) == {"summary": 'see ```{"a": 1}```'}


def test_a_fenced_reply_may_hold_a_fence_in_a_string():
    reply = '```json\n{"summary": "run ```py\\nx = 1``` first", "n": 2}\n```'
    assert parse_model_json(reply) == {"summary": "run ```py\nx = 1``` first", "n": 2}
    prose = 'Here it is:\n{"summary": "a ``` True"}\nDone.'
    assert parse_model_json(prose) == {"summary": "a ``` True"}


def test_a_scalar_read_from_prose_is_not_a_reply():
    for reply in ("None at all.", "True, it is.", "3 sections follow"):
        with pytest.raises(ValueError):
            parse_model_json(reply)
        assert extract_json(reply) == {}


def test_a_list_reply_is_kept_as_a_list():
    assert parse_model_json('Result: [{"x": 1}, {"x": 2}]') == [{"x": 1}, {"x": 2}]


# --- no JSON ---------------------------------------------------------------------

@pytest.mark.parametrize("reply", ["I cannot help with that.", "", "   ", None, 7, '{"a": '])
def test_no_json_raises_for_parse_and_strict(reply):
    with pytest.raises(ValueError):
        parse_model_json(reply)
    with pytest.raises(ValueError):
        extract_json(reply, strict=True)


@pytest.mark.parametrize("reply", ["I cannot help with that.", "", None])
def test_lenient_extract_json_still_returns_an_empty_dict(reply):
    assert extract_json(reply) == {}


def test_lenient_extract_json_logs_the_reply_it_could_not_read(caplog):
    extract_json("I cannot help with that.")
    assert "I cannot help with that." in caplog.text


# --- the no-TOC steps ------------------------------------------------------------

def _replies(*replies, finish="finished"):
    calls = []
    queue = list(replies)

    def fake(model=None, prompt=None, **kwargs):
        calls.append(prompt)
        return queue.pop(0), finish

    return fake, calls


@pytest.mark.parametrize("step, args", [
    (classic.generate_toc_init, ("<physical_index_1>\nx\n<physical_index_1>",)),
    (classic.generate_toc_continue, ([{"structure": "1", "title": "A"}], "<physical_index_2>\nx\n<physical_index_2>")),
])
class TestNoTocSteps:
    def test_a_parsable_reply_costs_one_call(self, step, args):
        fake, calls = _replies(SECTIONS)
        with patch.object(classic, "llm_completion", fake):
            assert step(*args)[0]["title"] == "Intro"
        assert len(calls) == 1

    def test_an_unparsable_reply_is_asked_for_once_more(self, step, args):
        fake, calls = _replies("Sorry, no.", SECTIONS)
        with patch.object(classic, "llm_completion", fake):
            assert step(*args)[0]["title"] == "Intro"
        assert len(calls) == 2

    def test_two_unparsable_replies_raise_with_the_reply(self, step, args):
        fake, calls = _replies("Sorry, no.", "Still no.")
        with patch.object(classic, "llm_completion", fake), pytest.raises(ValueError, match="Still no"):
            step(*args)
        assert len(calls) == 2

    @pytest.mark.parametrize("not_a_list", ["{}", '{"x": 1}', '{"table_of_contents": []}'])
    def test_an_object_is_not_a_list_of_sections_and_is_asked_for_once_more(self, step, args, not_a_list):
        fake, calls = _replies(not_a_list, SECTIONS)
        with patch.object(classic, "llm_completion", fake):
            assert step(*args)[0]["title"] == "Intro"
        assert len(calls) == 2

    def test_two_objects_raise(self, step, args):
        fake, calls = _replies("{}", "{}")
        with patch.object(classic, "llm_completion", fake), pytest.raises(ValueError, match="not a list"):
            step(*args)
        assert len(calls) == 2

    def test_an_empty_list_is_a_valid_answer_and_costs_one_call(self, step, args):
        fake, calls = _replies("[]")
        with patch.object(classic, "llm_completion", fake):
            assert step(*args) == []
        assert len(calls) == 1

    def test_a_reply_that_did_not_finish_raises_without_a_retry(self, step, args):
        fake, calls = _replies(SECTIONS, finish="length")
        with patch.object(classic, "llm_completion", fake), pytest.raises(Exception, match="finish reason: length"):
            step(*args)
        assert len(calls) == 1


def test_process_no_toc_does_not_drop_a_chunk_it_could_not_read():
    # Before: the second chunk's reply was prose, extract_json gave {}, and
    # extend({}) added nothing, so the document came back without that chunk.
    fake, _ = _replies(SECTIONS, "No sections here.", "None at all.")
    with patch.object(classic, "llm_completion", fake), \
         patch.object(classic, "count_tokens", return_value=1), \
         patch.object(classic, "page_list_to_group_text", return_value=["<physical_index_1>", "<physical_index_2>"]):
        with pytest.raises(ValueError):
            classic.process_no_toc([["p1"], ["p2"]], logger=Mock())


def test_process_no_toc_does_not_drop_a_chunk_whose_reply_was_an_empty_object():
    # An object parses, so it used to pass: extend({}) added nothing and the
    # second chunk's sections were gone without a sign.
    fake, _ = _replies(SECTIONS, "{}", "{}")
    with patch.object(classic, "llm_completion", fake), \
         patch.object(classic, "count_tokens", return_value=1), \
         patch.object(classic, "page_list_to_group_text", return_value=["<physical_index_1>", "<physical_index_2>"]):
        with pytest.raises(ValueError, match="not a list"):
            classic.process_no_toc([["p1"], ["p2"]], logger=Mock())


def test_process_no_toc_accepts_an_empty_list_for_a_chunk_with_no_new_heading():
    fake, _ = _replies(SECTIONS, "[]")
    with patch.object(classic, "llm_completion", fake), \
         patch.object(classic, "count_tokens", return_value=1), \
         patch.object(classic, "page_list_to_group_text", return_value=["<physical_index_1>", "<physical_index_2>"]):
        result = classic.process_no_toc([["p1"], ["p2"]], logger=Mock())
    assert [s["title"] for s in result] == ["Intro"]


def test_yes_no_probes_keep_their_default_on_an_unreadable_reply():
    with patch.object(classic, "llm_completion", lambda **kw: "I cannot help"):
        assert classic.toc_detector_single_page("some page", model="m") == "no"
