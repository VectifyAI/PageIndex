"""Word and PowerPoint files in a local library."""
import json
import os
import re
import warnings
import zipfile

import pypdfium2
import pytest

from pageindex import PageIndexAPIError, PageIndexClient, office
from pageindex.local_api import LocalAPI

TREE = [{"title": "Harvest", "node_id": "0000", "start_index": 1, "end_index": 1,
         "nodes": []}]
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
LINES = [f"Paragraph {n} is about the harvest of apples." for n in range(100)]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(LocalAPI, "_index_flash", lambda self, path: (
        json.loads(json.dumps(TREE)), None))
    return PageIndexClient(storage_path=str(tmp_path / "store"))


def _docx(path, *paragraphs):
    """Only what the check reads: each paragraph is text, or its XML."""
    body = "".join(text if text.startswith("<") else f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>"
                   for text in paragraphs)
    with zipfile.ZipFile(path, "w") as file:
        file.writestr("word/document.xml",
                      f'<w:document xmlns:w="{W}" xmlns:m="{M}">{body}</w:document>')
    return str(path)


def _word(path, *paragraphs):
    document = pytest.importorskip("rdocx").Document()
    for text in paragraphs:
        document.add_paragraph(text)
    document.save(str(path))
    return str(path)


def _deck(path, *titles, edit=lambda name, data: data):
    deck = pytest.importorskip("rpptx").Presentation()
    for title in titles:
        deck.slides.add_slide(deck.slide_layouts[5]).shapes.title.text = title
    made = path.with_suffix(".made")
    deck.save(str(made))
    with zipfile.ZipFile(made) as source, zipfile.ZipFile(path, "w") as target:
        for name in source.namelist():
            target.writestr(name, edit(name, source.read(name)))
    return str(path)


def _pages(client, doc_id):
    return [page["text"] for page in client.get_page_content(doc_id, "1-9")]


# ── submitting ──

def test_a_word_file(client, tmp_path):
    file = _word(tmp_path / "Report 季度.docx", "The harvest costs of apples", "苹果的收成")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Report 季度.docx: found no Chinese")
        sent = client.submit_document(file)
        assert sent["name"] == "Report 季度.docx"
        text, = _pages(client, sent["doc_id"])
        assert "The harvest costs of apples" in text and "苹果的收成" in text
        assert client.submit_document(file)["doc_id"] == sent["doc_id"]
    assert len(client.list_documents()["documents"]) == 1


def test_a_deck_has_a_page_for_each_slide(client, tmp_path):
    def edit(name, data):
        if name == "ppt/slides/slide2.xml":
            return data.replace(b"<p:sld ", b'<p:sld show="0" ', 1)
        if name == "ppt/presentation.xml":  # the last slide is removed, and its part left
            return re.sub(rb"<p:sldId [^>]*/>(?=\s*</p:sldIdLst>)", b"", data)
        return data

    file = _deck(tmp_path / "talk.pptx", "Apples in spring", "Hidden pears", "Removed plums",
                 edit=edit)
    pages = _pages(client, client.submit_document(file)["doc_id"])
    assert len(pages) == 2
    assert "Apples in spring" in pages[0] and "Hidden pears" in pages[1]


def test_a_path_ends_as_the_file_does(client, tmp_path):
    file = _word(tmp_path / "report.docx", "The harvest costs of apples")
    papers = client.create_collection("Papers")["collection"]["id"]
    with pytest.raises(PageIndexAPIError, match='does not end in ".docx"') as raised:
        client.submit_document(file, collection_id=papers, path="2024/costs.pdf")
    assert raised.value.status_code == 400
    doc_id = client.submit_document(
        file, collection_id=papers, path="2024/costs.docx")["doc_id"]
    with pytest.raises(PageIndexAPIError, match='does not end in ".docx"'):
        client.update_document(doc_id, path="2025/costs.pdf", collection_id=papers)
    moved = client.update_document(doc_id, path="2025/costs.docx", collection_id=papers)
    assert moved["path"] == "2025/costs.docx"


def test_a_file_that_loses_text_is_not_kept(client, tmp_path, monkeypatch):
    file = _word(tmp_path / "report.docx", "The harvest costs of apples")
    monkeypatch.setattr(office, "_paragraphs", lambda source: ["Something about 7 quinces"])
    with pytest.raises(PageIndexAPIError, match="such as 'Something about 7 quinces'") as raised:
        client.submit_document(file)
    assert raised.value.status_code == 400
    assert client.list_documents()["documents"] == []


def test_a_damaged_file(client, tmp_path):
    pytest.importorskip("rdocx")
    (tmp_path / "report.docx").write_text("not a Word file")
    with pytest.raises(PageIndexAPIError, match="report.docx could not be converted") as raised:
        client.submit_document(str(tmp_path / "report.docx"))
    assert raised.value.status_code == 400


def test_without_the_extra(client, tmp_path, monkeypatch):
    monkeypatch.setattr(office, "find_spec", lambda name: None)
    with pytest.raises(PageIndexAPIError, match=r"pip install 'pageindex\[office\]'"):
        client.submit_document(_docx(tmp_path / "report.docx", "Apples"))


def test_an_old_format_is_named(client, tmp_path):
    (tmp_path / "talk.ppt").write_bytes(b"old")
    with pytest.raises(PageIndexAPIError, match="Save the .ppt file as .pptx") as raised:
        client.submit_document(str(tmp_path / "talk.ppt"))
    assert raised.value.status_code == 400


@pytest.mark.parametrize("child, reason", [
    ("import os; os._exit(3)", "exit code 3"),
    ("raise ValueError('no such style')", "ValueError: no such style"),
    ("import time; time.sleep(60)", "it took over 1 seconds")])
def test_a_converter_that_fails(tmp_path, monkeypatch, child, reason):
    monkeypatch.setattr(office, "find_spec", lambda name: True)
    monkeypatch.setattr(office, "_CHILD", child)
    monkeypatch.setattr(office, "_TIMEOUT", 1.0 if "sleep" in child else 60.0)
    with pytest.raises(PageIndexAPIError, match=reason):
        with office.as_pdf(str(tmp_path / "report.docx")):
            pass


@pytest.mark.parametrize("make, name", [(_word, "report.docx"), (_deck, "talk.PPTX")])
def test_converting_in_this_process(tmp_path, monkeypatch, make, name):
    file = make(tmp_path / name, "The harvest costs of apples")
    monkeypatch.setattr(office.subprocess, "run", None)
    office.convert(file, str(tmp_path / "out.pdf"))
    pdf = pypdfium2.PdfDocument(tmp_path / "out.pdf")
    assert "The harvest costs of apples" in pdf[0].get_textpage().get_text_range()


# ── what the PDF lacks ──

def test_text_that_is_missing(tmp_path):
    file = _docx(tmp_path / "report.docx", *LINES)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        office.check(file, "\n".join(LINES))
    with pytest.raises(PageIndexAPIError, match="part of its text would be lost"):
        office.check(file, "\n".join(LINES[:98]))
    short = _docx(tmp_path / "labels.docx", *LINES, "Quinces")
    with pytest.warns(UserWarning, match="a little of its text .* such as 'Quinces'"):
        office.check(short, "\n".join(LINES))


@pytest.mark.parametrize("paragraph, kept", [
    ("Harvest costs of all the apples", "Harvest costs 12 Notes of all the apples"),
    ("Baumwollernte im Herbst", "Baum im wollernte Herbst"),
    ("هَذا تقرير", "هذا تقرير"),
    ("ﬁne ﬂour", "fine FLOUR"),
    (f'<w:p><w:r><w:t>Shown</w:t></w:r><w:del><w:r><w:t>struck out</w:t></w:r></w:del></w:p>',
     "Shown"),
    ("<w:p><w:r><w:rPr><w:vanish/></w:rPr><w:t>hidden words</w:t></w:r></w:p>", ""),
    ("<w:p><m:oMath><m:r><m:t>x=y+z</m:t></m:r></m:oMath></w:p>", "")])
def test_text_that_is_not_missing(tmp_path, paragraph, kept):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        office.check(_docx(tmp_path / "report.docx", paragraph), kept)


def test_smartart_text_that_is_missing(tmp_path):
    def links(kind, target):
        return f'<Relationships><Relationship Id="rId1" Type="x/{kind}" Target="{target}"/></Relationships>'

    def diagram(text):
        return f'<d:dataModel xmlns:d="d" xmlns:a="a"><a:p><a:r><a:t>{text}</a:t></a:r></a:p></d:dataModel>'

    with zipfile.ZipFile(tmp_path / "talk.pptx", "w") as file:
        file.writestr("ppt/presentation.xml", '<p:sldId xmlns:p="p" xmlns:r="r" id="256" r:id="rId1"/>')
        file.writestr("ppt/_rels/presentation.xml.rels", links("slide", "slides/slide1.xml"))
        for n, text in ((1, "Quinces are picked first"), (2, "Plums of a removed slide")):
            file.writestr(f"ppt/slides/slide{n}.xml", "<sld/>")
            file.writestr(f"ppt/slides/_rels/slide{n}.xml.rels",
                          links("diagramData", f"../diagrams/data{n}.xml"))
            file.writestr(f"ppt/diagrams/data{n}.xml", diagram(text))
    with zipfile.ZipFile(_docx(tmp_path / "report.docx"), "a") as file:
        file.writestr("word/diagrams/data1.xml", diagram("Quinces are picked first"))
    for name in ("talk.pptx", "report.docx"):
        with pytest.raises(PageIndexAPIError, match="such as 'Quinces are picked first'"):
            office.check(str(tmp_path / name), "Unsupported SmartArt")
        office.check(str(tmp_path / name), "Quinces are picked first")


def test_a_machine_without_east_asian_fonts(tmp_path, monkeypatch):
    fonts = tmp_path / "fonts" / "noto"
    fonts.mkdir(parents=True)
    monkeypatch.setattr(office, "_FONT_FOLDERS", (str(tmp_path / "gone"), str(tmp_path / "fonts")))
    file = _docx(tmp_path / "report.docx", "苹果的收成")
    with pytest.warns(UserWarning, match="found no Chinese, Japanese or Korean font"):
        office.check(file, "苹果的收成")
    (fonts / "NotoSansCJK-Regular.ttc").write_bytes(b"font")
    (fonts / "Broken.ttf").write_bytes(b"")
    assert [os.path.basename(font) for font in office._fonts()] == ["NotoSansCJK-Regular.ttc"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        office.check(file, "苹果的收成")
