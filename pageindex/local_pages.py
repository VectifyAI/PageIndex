"""The PDFs of local documents, kept in a PageDB folder beside the document store,
which draws their pages: ``pip install "pageindex[pagedb]"``. With each PDF's name and
outline there, the folder is a library that ``pageindex mcp`` serves."""
from __future__ import annotations

import base64
from importlib.util import find_spec
from pathlib import Path

from .errors import PageIndexAPIError

_COLLECTION = "documents"
# The cloud's sizes: a page as its chat sees it, and the most it draws a part at.
_PAGE_SIDE = 1320
LARGE = {"dpi": 400, "max_side": 1568}


def installed() -> bool:
    spec = find_spec("pagedb")
    # A folder of that name, as under storage_path=".", imports with no origin.
    return spec is not None and spec.origin is not None


def draw(document, name: str, page: int, box=None) -> list:
    """A label and the picture of a page or, with ``box``, of that part."""
    row = document.get_page(page)
    if box is None:
        part = ""
        # As on the cloud, only the pages that read as pictures are stored.
        picture = row.image if row.read_as == "image" else row.render()
    else:
        part = ", x0 {:g}, y0 {:g}, x1 {:g}, y1 {:g}".format(*box)
        picture = row.render(region=box, **LARGE)
    return [{"type": "text", "text": f"Page {page} of {name}{part}:"},
            {"type": "image", "mimeType": picture.media_type,
             "data": base64.b64encode(picture.data).decode("ascii")}]


def _sections(structure: list) -> list:
    """A tree with what an outline needs: no texts or summaries."""
    return [{**{key: node.get(key) for key in ("title", "start_index", "end_index")},
             "nodes": _sections(node.get("nodes") or [])} for node in structure]


def library_path(storage_path) -> Path:
    """The collection's folder, for a store at ``storage_path``."""
    return Path(storage_path).expanduser() / "pagedb" / _COLLECTION


class LocalPages:
    """Opens the folder for each call, which takes under a millisecond, so a
    client stays picklable and safe to fork."""

    def __init__(self, storage_path: str):
        self._root = library_path(storage_path).parent

    def _collection(self):
        import pagedb
        return pagedb.PageDB(self._root).create_collection(_COLLECTION, exist_ok=True)

    def add(self, doc_id: str, file_path: str, page_count: int) -> "list[str | None]":
        """Keeps the PDF, and the picture of each page that reads as one, under
        the document's id until ``publish`` gives it its name.
        Returns the pages' texts as the cloud has them: tables are Markdown."""
        pages = self._collection()
        pages.configure(max_side=_PAGE_SIDE)
        document = pages.add_document(file_path, id=doc_id, path=f"{doc_id}.pdf")
        if document.page_count != page_count:
            pages.delete_document(doc_id)
            raise PageIndexAPIError(f"PageDB reads {document.page_count} pages "
                                    f"where the index has {page_count}")
        return [page.text for page in document]

    def publish(self, doc_id: str, name: str, structure: list) -> None:
        """Gives the document the name it has in the store, which is its path in
        the library, and its outline."""
        document = self._collection().get_document(doc_id)
        document.set_outline(_sections(structure))
        document.move(name)

    def get(self, doc_id: str):
        """The document in PageDB, or None when its pages have no pictures:
        pagedb is not installed, or was not when the document was submitted."""
        if not (installed() and (self._root / _COLLECTION).is_dir()):
            return None
        import pagedb
        try:
            return self._collection().get_document(doc_id)
        except pagedb.NotFoundError:
            return None

    def delete(self, doc_id: str) -> None:
        if not installed():
            raise PageIndexAPIError(
                f"Failed to delete document: its PDF is in {self._root}, "
                'which only pagedb can open. pip install "pageindex[pagedb]" '
                "and delete it again.")
        self._collection().delete_document(doc_id)
