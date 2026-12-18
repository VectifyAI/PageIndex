"""JSON repairs for the broken output small local models produce (#195).

qwen2.5:7b behind Ollama, and models of its size, emit trailing commas
before closing brackets and braces — nested, and often with whitespace
between the comma and the closer (`…, }`, `…, ]`). The cleanup in
`extract_json` and `_reply_json` must repair those forms, and must leave
replies that parse as written untouched.
"""
from pageindex.utils import extract_json, parse_summary, parse_title


class TestExtractJsonTrailingCommas:
    def test_bare_trailing_commas_still_repaired(self):
        # The forms the cleanup always handled: ",}" and ",]" with no space.
        content = '{"toc": [{"title": "A", "page": 1,},]}'
        assert extract_json(content) == {"toc": [{"title": "A", "page": 1}]}

    def test_trailing_comma_with_whitespace_before_closer(self):
        # The old replace(",]", …).replace(",}", …) pair missed these.
        content = '{"toc": [{"title": "A", "page": 1, }, {"title": "B", "page": 2, }]}'
        assert extract_json(content) == {
            "toc": [{"title": "A", "page": 1}, {"title": "B", "page": 2}]}

    def test_nested_trailing_commas_everywhere(self):
        content = '{"a": {"b": [1, 2, ], }, "c": 3, }'
        assert extract_json(content) == {"a": {"b": [1, 2]}, "c": 3}

    def test_trailing_comma_inside_fenced_json_block(self):
        content = 'Here is the index:\n```json\n{"title": "A", "nodes": [], }\n```\nHope that helps.'
        assert extract_json(content) == {"title": "A", "nodes": []}

    def test_valid_json_is_never_rewritten(self):
        # The cleanup runs only after the first parse fails, so a valid object
        # whose string value contains ", ]" survives untouched.
        content = '{"note": "items, ] done", "ok": true}'
        assert extract_json(content) == {"note": "items, ] done", "ok": True}

    def test_unparseable_reply_still_returns_empty_object(self):
        assert extract_json("not json at all") == {}


class TestReplyJsonTrailingCommas:
    def test_parse_summary_repairs_trailing_comma_with_space(self):
        assert parse_summary('{"summary": "A short summary.", }') == "A short summary."

    def test_parse_title_repairs_trailing_comma_with_space(self):
        assert parse_title('```json\n{"title": "Chapter One", }\n```') == "Chapter One"

    def test_parse_summary_without_trailing_comma_is_unchanged(self):
        assert parse_summary('{"summary": "A short summary."}') == "A short summary."