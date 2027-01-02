import unittest

from pageindex.page_index_md import extract_nodes_from_markdown


class ExtractNodesFromMarkdownTest(unittest.TestCase):
    def test_skips_bold_heading_with_only_whitespace(self):
        nodes, _ = extract_nodes_from_markdown("**   **\n**Valid heading**")

        self.assertEqual(
            nodes,
            [
                {
                    "node_title": "Valid heading",
                    "line_num": 2,
                    "level": 1,
                }
            ],
        )

    def test_ignores_headings_inside_tilde_fenced_code_blocks(self):
        md = "~~~python\n# comment inside tilde block\n**not a heading**\n~~~\n# Real Heading\n"
        nodes, _ = extract_nodes_from_markdown(md)
        self.assertEqual(
            nodes,
            [{"node_title": "Real Heading", "line_num": 5, "level": 1}],
        )

    def test_handles_nested_backtick_fences_by_matching_fence_length(self):
        md = (
            "````markdown\n"
            "```python\n"
            "# nested comment\n"
            "```\n"
            "````\n"
            "# After Nested\n"
        )
        nodes, _ = extract_nodes_from_markdown(md)
        self.assertEqual(
            nodes,
            [{"node_title": "After Nested", "line_num": 6, "level": 1}],
        )

    def test_inline_triple_backtick_code_span_does_not_open_fence(self):
        md = "```inline```\n# After Inline\n"
        nodes, _ = extract_nodes_from_markdown(md)
        self.assertEqual(
            nodes,
            [{"node_title": "After Inline", "line_num": 2, "level": 1}],
        )

    def test_closing_fence_requires_matching_char_length_and_no_info_string(self):
        md = (
            "```markdown\n"
            "~~~\n"
            "``` still inside\n"
            "# still inside\n"
            "```\n"
            "# Outside\n"
        )
        nodes, _ = extract_nodes_from_markdown(md)
        self.assertEqual(
            nodes,
            [{"node_title": "Outside", "line_num": 6, "level": 1}],
        )

    def test_indented_code_block_fence_markers_do_not_open_a_fence(self):
        # Four-space-indented fence markers are indented code, not fence delimiters,
        # so a later heading must still be found even when the indented block has no closing marker.
        md = "Intro\n\n    ~~~\n    code\n\n# Real heading\n\n~~~\ninside\n~~~\n\n# Last\n"
        nodes, _ = extract_nodes_from_markdown(md)
        self.assertEqual(
            nodes,
            [
                {"node_title": "Real heading", "line_num": 6, "level": 1},
                {"node_title": "Last", "line_num": 12, "level": 1},
            ],
        )

        md = "Intro\n\n\t```\n\n# After Tab Indented Marker\n"
        nodes, _ = extract_nodes_from_markdown(md)
        self.assertEqual(
            nodes,
            [{"node_title": "After Tab Indented Marker", "line_num": 5, "level": 1}],
        )

    def test_headings_inside_indented_code_blocks_are_skipped(self):
        md = "Intro\n\n    \x60\x60\x60\n    # sample\n    \x60\x60\x60\n\n# Real\n"
        nodes, _ = extract_nodes_from_markdown(md)
        self.assertEqual(nodes, [{"node_title": "Real", "line_num": 7, "level": 1}])

        md = "# Top\n    # sample\n\n    **bold code**\n\n# Real\n"
        nodes, _ = extract_nodes_from_markdown(md)
        self.assertEqual(
            nodes,
            [
                {"node_title": "Top", "line_num": 1, "level": 1},
                {"node_title": "Real", "line_num": 6, "level": 1},
            ],
        )

        # An indented line that continues a paragraph is not an indented code block.
        md = "Intro\n    # lazy continuation\n"
        nodes, _ = extract_nodes_from_markdown(md)
        self.assertEqual(nodes, [{"node_title": "lazy continuation", "line_num": 2, "level": 1}])

    def test_indented_code_after_other_block_boundaries_is_skipped(self):
        for md in ("---\n    # sample\n# Real\n", "***\n    # sample\n# Real\n", "Title\n===\n    # sample\n# Real\n"):
            nodes, _ = extract_nodes_from_markdown(md)
            self.assertEqual([n["node_title"] for n in nodes], ["Real"], md)

    def test_fence_indented_by_up_to_three_spaces_still_opens(self):
        md = "   ~~~\n# inside\n   ~~~\n# After\n"
        nodes, _ = extract_nodes_from_markdown(md)
        self.assertEqual(
            nodes,
            [{"node_title": "After", "line_num": 4, "level": 1}],
        )



class MarkdownCliTest(unittest.TestCase):
    def test_md_cli_runs_without_llm_or_key(self):
        """--md_path with no flags makes zero LLM calls: config.yaml's PDF
        summary default must not leak in, so the run completes without any
        provider key and writes the structure file."""
        import json
        import os
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        script = Path(__file__).resolve().parent.parent / "run_pageindex.py"
        with tempfile.TemporaryDirectory() as tmp:
            md = Path(tmp) / "notes.md"
            md.write_text("# Title\n\nIntro.\n\n## Section\n\nBody.\n")
            env = dict(os.environ)
            # present-but-empty beats deletion: utils' load_dotenv() does
            # not override existing vars, so the repo .env key stays out
            env["OPENAI_API_KEY"] = ""
            env["CHATGPT_API_KEY"] = ""
            env["PYTHONPATH"] = str(script.parent)
            res = subprocess.run(
                [sys.executable, str(script), "--md_path", str(md)],
                capture_output=True, cwd=tmp, env=env, timeout=180)
            self.assertEqual(res.returncode, 0, res.stderr.decode())
            out = Path(tmp) / "results" / "notes_structure.json"
            self.assertTrue(out.exists(), res.stdout.decode())
            json.loads(out.read_text())

    def test_md_cli_summary_model_drives_summary_calls(self):
        """--summary-model owns the markdown summary lane: node summaries
        and the doc description bill it, never the index model given
        alongside — the same chain the flag's help promises on PDFs."""
        import json
        import os
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        script = Path(__file__).resolve().parent.parent / "run_pageindex.py"
        driver = (
            "import json, runpy, sys\n"
            "import pageindex.utils as U\n"
            "seen = []\n"
            "async def fake_acompletion(model, prompt, **kw):\n"
            "    seen.append(model)\n"
            "    return 'node summary'\n"
            "def fake_completion(model, prompt, **kw):\n"
            "    seen.append(model)\n"
            "    return 'doc description'\n"
            "U.llm_acompletion = fake_acompletion\n"
            "U.llm_completion = fake_completion\n"
            "target = sys.argv[1]\n"
            "sys.argv = [target] + sys.argv[2:]\n"
            "runpy.run_path(target, run_name='__main__')\n"
            "print('MODELS_SEEN=' + json.dumps(sorted(set(seen))))\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            md = Path(tmp) / "notes.md"
            md.write_text("# Title\n\nIntro.\n\n## Section\n\nBody.\n")
            drv = Path(tmp) / "driver.py"
            drv.write_text(driver)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(script.parent)
            res = subprocess.run(
                [sys.executable, str(drv), str(script),
                 "--md_path", str(md),
                 "--if-add-node-summary", "yes",
                 "--if-add-doc-description", "yes",
                 "--summary-token-threshold", "1",
                 "--summary-model", "SUMMARY-SENTINEL",
                 "--index-model", "INDEX-DECOY"],
                capture_output=True, cwd=tmp, env=env, timeout=180)
            self.assertEqual(res.returncode, 0, res.stderr.decode())
            line = next(l for l in res.stdout.decode().splitlines()
                        if l.startswith("MODELS_SEEN="))
            self.assertEqual(json.loads(line[len("MODELS_SEEN="):]),
                             ["SUMMARY-SENTINEL"], res.stdout.decode())


if __name__ == "__main__":
    unittest.main()
