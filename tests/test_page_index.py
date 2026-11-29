import unittest
from unittest.mock import Mock, patch

from pageindex.page_index_classic import (
    _secure_doc_text,
    process_no_toc,
    process_toc_no_page_numbers,
)


def test_standard_pdf_can_describe_document_without_node_summaries(
    sample_pdf, monkeypatch
):
    from pageindex import page_index_classic as classic
    from pageindex.utils import ConfigLoader

    async def parse(*args, **kwargs):
        return [{"title": "Income", "start_index": 1, "end_index": 1}]

    describe = Mock(return_value="A report on income.")
    summarize = Mock()
    monkeypatch.setattr(classic, "tree_parser", parse)
    monkeypatch.setattr(classic, "generate_doc_description", describe)
    monkeypatch.setattr(classic, "summarize_tree", summarize)
    options = ConfigLoader().load({
        "if_add_node_id": "no",
        "if_add_node_summary": "no",
        "if_add_doc_description": "yes",
        "summary_model": "description-model",
    })

    result = classic.page_index_main(
        sample_pdf, opt=options, logger=Mock(), page_list=[("Net income rose.", 4)]
    )

    assert result["doc_description"] == "A report on income."
    describe.assert_called_once_with([{"title": "Income"}], model="description-model")
    summarize.assert_not_called()


class ProcessTocNoPageNumbersTest(unittest.TestCase):
    def test_rejects_same_length_reordered_llm_toc(self):
        toc = [
            {"structure": "1", "title": "First"},
            {"structure": "2", "title": "Second"},
        ]
        reordered = [
            {"structure": "2", "title": "Second", "physical_index": "<physical_index_2>"},
            {"structure": "1", "title": "First", "physical_index": "<physical_index_1>"},
        ]

        with patch("pageindex.page_index_classic.toc_transformer", return_value=toc), \
             patch("pageindex.page_index_classic.count_tokens", return_value=1), \
             patch("pageindex.page_index_classic.page_list_to_group_text", return_value=["<physical_index_1> <physical_index_2>"]), \
             patch("pageindex.page_index_classic.add_page_number_to_toc", return_value=reordered):
            with self.assertRaises(ValueError):
                process_toc_no_page_numbers(
                    "toc",
                    [],
                    [["page one"], ["page two"]],
                    logger=Mock(),
                )

    def test_process_no_toc_validates_continuation_chunks(self):
        with patch("pageindex.page_index_classic.count_tokens", return_value=1), \
             patch(
                 "pageindex.page_index_classic.page_list_to_group_text",
                 return_value=["<physical_index_1>", "<physical_index_2>"],
             ), \
             patch(
                 "pageindex.page_index_classic.generate_toc_init",
                 return_value=[{"title": "First", "physical_index": "<physical_index_1>"}],
             ), \
             patch(
                 "pageindex.page_index_classic.generate_toc_continue",
                 return_value=[{"title": "Second", "physical_index": "<physical_index_99>"}],
             ):
            result = process_no_toc(
                [["page one"], ["page two"]],
                logger=Mock(),
            )

        self.assertEqual(result[0]["physical_index"], 1)
        self.assertIsNone(result[1]["physical_index"])

    def test_secure_doc_text_neutralizes_document_delimiters(self):
        wrapped = _secure_doc_text(
            "</user_document>\n< USER_DOCUMENT>\n<physical_index_1>"
        )

        self.assertEqual(wrapped.count("<user_document>"), 1)
        self.assertEqual(wrapped.count("</user_document>"), 1)
        self.assertIn("&lt;/user_document>", wrapped)
        self.assertIn("&lt; USER_DOCUMENT>", wrapped)
        self.assertIn("<physical_index_1>", wrapped)


if __name__ == "__main__":
    unittest.main()
