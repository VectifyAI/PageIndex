"""What `pip install pageindex` exposes: 0.2.8 helper compat and import cost."""
import os
import subprocess
import sys

import pytest

from pageindex.utils import (create_node_mapping, get_node, get_node_map,
                             get_node_parent, get_node_path, print_tree,
                             remove_fields)

TREE = [
    {"title": "Root", "node_id": "0000", "page_index": 1,
     "text": "root text",
     "nodes": [
         {"title": "Child", "node_id": "0001", "page_index": 3,
          "text": "child text"},
     ]},
    {"title": "Tail", "node_id": "0002", "page_index": 5, "text": "tail text"},
]


# ── the published 0.2.8 pageindex.utils surface, as the cookbooks call it ──

def test_remove_fields_max_len():
    out = remove_fields({"keep": "x" * 50, "text": "gone"}, max_len=10)
    assert out == {"keep": "x" * 10 + "..."}
    assert remove_fields({"keep": "short"}, max_len=10) == {"keep": "short"}


def test_create_node_mapping_flat():
    mapping = create_node_mapping(TREE)
    assert set(mapping) == {"0000", "0001", "0002"}
    assert mapping["0001"]["title"] == "Child"


def test_create_node_mapping_page_ranges():
    mapping = create_node_mapping(TREE, include_page_ranges=True, max_page=9)
    assert mapping["0000"] == {"node": TREE[0], "start_index": 1, "end_index": 3}
    assert mapping["0001"]["start_index"] == 3
    assert mapping["0001"]["end_index"] == 5
    assert mapping["0002"] == {"node": TREE[1], "start_index": 5, "end_index": 9}


def test_print_tree_exclude_fields(capsys):
    print_tree(TREE, exclude_fields=["text"])
    out = capsys.readouterr().out
    assert "Root" in out and "'text'" not in out

    print_tree(TREE)
    assert "[0000] Root" in capsys.readouterr().out


# ── tree navigation ──

def test_node_navigation():
    root, child, tail = TREE[0], TREE[0]["nodes"][0], TREE[1]
    assert get_node(TREE, "0001") is child
    assert get_node(TREE, "9999") is None
    assert get_node_parent(TREE, "0001") is root
    assert get_node_parent(TREE, "0002") is None
    assert get_node_path(TREE, "0001") == [root, child]
    assert get_node_path(TREE, "0002") == [tail]
    assert get_node_path(TREE, "9999") == []
    assert get_node(root, "0001") is child
    assert get_node_map(TREE) == {"0000": root, "0001": child, "0002": tail}
    leaf = {"node_id": "0000", "nodes": None}
    assert get_node_map([leaf]) == {"0000": leaf}


def test_node_navigation_rejects_wrong_input():
    envelope = {"doc_id": "d", "status": "completed", "result": TREE}
    with pytest.raises(TypeError, match="got dict"):
        get_node(envelope, "0001")
    with pytest.raises(TypeError, match="got dict"):
        get_node_map(envelope)
    with pytest.raises(TypeError, match="got NoneType"):
        get_node_map(None)
    with pytest.raises(TypeError, match="node_id"):
        get_node(TREE, 1)


# ── import cost: the SDK must not pay for the indexing stack ──

def test_import_pageindex_is_lazy():
    probe = (
        "import sys; import pageindex; "
        "heavy = [m for m in ('pageindex.page_index_classic', 'pageindex.flash', "
        "'pageindex.utils', 'pageindex.tree_optimize', "
        "'pageindex.local_chat', 'numpy', 'PyPDF2', "
        "'agents', 'litellm', 'openai', 'anthropic', 'yaml') "
        "if m in sys.modules]; "
        "print(','.join(heavy) or 'clean'); "
        "print(type(pageindex.page_index_main).__name__)"
    )
    out = subprocess.run([sys.executable, "-c", probe],
                         capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["clean", "function"]


def test_yaml_writes_a_chat_object_as_a_mapping_through_any_dumper():
    """local_chat registers the rule when it loads: through any dumper, a
    caller's made earlier included, a ChatObject writes exactly as the
    plain dict with its contents, the dumper's own dict rule applied (an
    exact one, as every dumper but a bare BaseDumper's has, keeps the
    alias where it repeats); no class gains a table, so later
    registrations still reach every one."""
    probe = (
        "import enum, yaml\n"
        "from yaml.representer import SafeRepresenter\n"
        "class Early(yaml.SafeDumper): pass\n"
        "class EarlyOwn(yaml.SafeDumper): pass\n"
        "EarlyOwn.add_multi_representer(frozenset, lambda d, x: d.represent_list(sorted(x)))\n"
        "class Mine(yaml.SafeDumper): pass\n"
        "Mine.add_representer(dict, lambda d, x: d.represent_mapping('!mine', x))\n"
        "class Bare(yaml.BaseDumper): pass\n"
        "Bare.add_multi_representer(dict, lambda d, x: d.represent_mapping('!map', x))\n"
        "Bare.add_multi_representer(object, lambda d, x: d.represent_scalar('!s', str(x)))\n"
        "import pageindex.local_chat as lc\n"
        "obj = lc._ChatCompletion({'z': 1, 'a': lc._ChatCompletion({'k': 2})})\n"
        "plain = {'z': 1, 'a': {'k': 2}}\n"
        "dumpers = [yaml.SafeDumper, yaml.Dumper, Early, EarlyOwn, Mine]\n"
        "assert all(yaml.dump([obj, obj], Dumper=d, sort_keys=False)\n"
        "           == yaml.dump([plain, plain], Dumper=d, sort_keys=False)\n"
        "           for d in dumpers)\n"
        "assert yaml.dump(obj, Dumper=Mine).startswith('!mine')\n"
        "assert yaml.dump(obj, Dumper=Bare) == yaml.dump(plain, Dumper=Bare)\n"
        "assert 'yaml_multi_representers' not in vars(Early)\n"
        "assert 'yaml_multi_representers' not in vars(SafeRepresenter)\n"
        "class Color(enum.Enum): RED = 1\n"
        "yaml.SafeDumper.add_multi_representer(Color, lambda d, x: d.represent_str(x.name))\n"
        "print(yaml.dump(Color.RED, Dumper=Early).split()[0])\n"
    )
    out = subprocess.run([sys.executable, "-c", probe],
                         capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["RED"]


def test_public_method_type_hints_resolve_at_runtime():
    """Tools that introspect signatures at runtime (agents' function_tool,
    pydantic, doc generators) evaluate the annotations: every public
    method's hints must resolve, ChatStream included."""
    import inspect
    import typing
    import pageindex
    from pageindex import ChatStream, PageIndexClient
    hints = {name: typing.get_type_hints(fn) for name, fn
             in inspect.getmembers(PageIndexClient, inspect.isfunction)
             if not name.startswith("_")}
    assert len(hints) > 10, f"public-method walk collapsed: {sorted(hints)}"
    assert ChatStream in typing.get_args(hints["chat"]["return"])
    assert pageindex.local_chat.ChatStream is ChatStream, (
        "the import path the class shipped under in 0.2.11-0.2.14")


def test_sdk_submodules_reachable_and_dunder_probes_stay_lazy():
    """The 0.2.10 modules resolve as attributes, and underscore probes (the
    frequent unknown names: copy/pickle/inspect dunders) raise without
    dragging in the indexing stack. A non-underscore unknown name still
    raises AttributeError — after the compat fallthrough's one classic
    import, which is the pre-0.2.10 behavior."""
    probe = (
        "import sys, pageindex\n"
        "pageindex.agent_tools; pageindex.local_chat\n"
        "pageindex.mcp_bridge; pageindex.integrations; pageindex.retry\n"
        "assert not hasattr(pageindex, '__wrapped__')\n"
        "heavy = [m for m in ('pageindex.page_index_classic', "
        "'pageindex.flash', 'pageindex.utils') if m in sys.modules]\n"
        "print(','.join(heavy) or 'clean')\n"
        "try:\n"
        "    pageindex.definitely_missing\n"
        "    raise SystemExit('no AttributeError')\n"
        "except AttributeError:\n"
        "    pass\n"
    )
    out = subprocess.run([sys.executable, "-c", probe],
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "clean"


def test_classic_compat_surface_still_reachable():
    """The pre-0.2.10 catch-all made every classic/utils public name a
    package attribute; dropping it broke `from pageindex import
    ConfigLoader` on upgrade with no deprecation path."""
    probe = (
        "import pageindex\n"
        "assert callable(pageindex.count_tokens)\n"
        "assert isinstance(pageindex.ConfigLoader, type)\n"
        "from pageindex import check_toc  # noqa: F401\n"
        "print('ok')\n"
    )
    out = subprocess.run([sys.executable, "-c", probe],
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "ok"


def test_import_leaves_litellm_env_untouched(tmp_path):
    """Importing the package must not configure litellm for the host
    process; constructing a local client (which will use litellm) does."""
    env = {k: v for k, v in os.environ.items()
           if k != "LITELLM_LOCAL_MODEL_COST_MAP"}
    probe = (
        "import os, pageindex\n"
        "assert 'LITELLM_LOCAL_MODEL_COST_MAP' not in os.environ, "
        "'stamped at import'\n"
        f"pageindex.PageIndexLocalClient(storage_path={str(tmp_path / 's')!r})\n"
        "assert os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] == 'True'\n"
        "print('ok')\n"
    )
    out = subprocess.run([sys.executable, "-c", probe], env=env,
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "ok"


def test_utils_import_keeps_litellm_off_the_network():
    """utils' import sets litellm's no-fetch default; an explicit choice wins."""
    probe = ("import os, pageindex.utils; "
             "print(os.environ['LITELLM_LOCAL_MODEL_COST_MAP'])")
    env = {k: v for k, v in os.environ.items()
           if k != "LITELLM_LOCAL_MODEL_COST_MAP"}
    fresh = subprocess.run([sys.executable, "-c", probe], env=env,
                           capture_output=True, text=True, check=True)
    assert fresh.stdout.strip() == "True"
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "False"
    chosen = subprocess.run([sys.executable, "-c", probe], env=env,
                            capture_output=True, text=True, check=True)
    assert chosen.stdout.strip() == "False"


def test_a_spawned_worker_inherits_the_no_fetch_default_as_the_sdks():
    """A worker started from a process that imported utils inherits its
    no-fetch default and still learns the published map; a value the
    caller set stays theirs, in the worker too."""
    probe = ("import subprocess, sys, pageindex.utils as u\n"
             "child = 'import pageindex.utils as u; print(u._MAP_SET_BY_USER)'\n"
             "print(u._MAP_SET_BY_USER, subprocess.run([sys.executable, '-c', child],"
             " capture_output=True, text=True, check=True).stdout)")
    env = {k: v for k, v in os.environ.items()
           if k not in ("LITELLM_LOCAL_MODEL_COST_MAP", "_PAGEINDEX_LOCAL_MODEL_MAP")}
    for chosen, expected in ((None, ["False", "False"]), ("False", ["True", "True"])):
        out = subprocess.run([sys.executable, "-c", probe],
                             env={**env, **({"LITELLM_LOCAL_MODEL_COST_MAP": chosen}
                                            if chosen else {})},
                             capture_output=True, text=True, check=True)
        assert out.stdout.split() == expected, chosen


def test_get_page_tokens_pymupdf_handles_pathlike_closes_doc_and_validates(
    tmp_path, monkeypatch
):
    from io import BytesIO
    from types import SimpleNamespace
    from pageindex.utils import get_page_tokens

    closed = []
    opened = []

    class FakePage:
        def __init__(self, text):
            self._text = text

        def get_text(self):
            return self._text

    class FakeDoc:
        def __init__(self, pages):
            self._pages = pages

        def __iter__(self):
            return iter(self._pages)

        def close(self):
            closed.append(True)

    def fake_open(*args, **kwargs):
        opened.append((args, kwargs))
        return FakeDoc([FakePage("hello world")])

    monkeypatch.setitem(sys.modules, "pymupdf", SimpleNamespace(open=fake_open))

    pdf_file = tmp_path / "doc.pdf"
    pdf_file.write_bytes(b"%PDF-1.4")
    tokens = get_page_tokens(pdf_file, pdf_parser="PyMuPDF")
    assert len(tokens) == 1 and tokens[0][0] == "hello world"
    assert opened[-1] == ((str(pdf_file),), {})
    assert len(closed) == 1

    stream = BytesIO(b"%PDF-1.4")
    tokens = get_page_tokens(stream, pdf_parser="PyMuPDF")
    assert len(tokens) == 1 and tokens[0][0] == "hello world"
    assert opened[-1] == ((), {"stream": stream, "filetype": "pdf"})
    assert len(closed) == 2

    with pytest.raises(FileNotFoundError):
        get_page_tokens(tmp_path / "missing.pdf", pdf_parser="PyMuPDF")

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="\\.pdf"):
        get_page_tokens(txt_file, pdf_parser="PyMuPDF")

    with pytest.raises(TypeError):
        get_page_tokens(123, pdf_parser="PyMuPDF")

