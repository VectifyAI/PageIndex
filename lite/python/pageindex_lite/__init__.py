"""PageIndex Lite: a flat outline of a PDF from its layout, without a model.

The Rust port of ``pageindex.flash``, with its own PDF reader::

    from pageindex_lite import extract_toc
    result = extract_toc(open("report.pdf", "rb").read(), "report.pdf")

``extract_toc`` returns what ``pageindex.flash.main.extract_toc`` does:
``doc_name``, ``doc_title``, ``structure`` (flat entries: ``title``,
``node_id``, ``start_index``, ``end_index``),
``has_abstract_or_references_section``, ``page_texts`` and ``toc_source``.
It releases the GIL while it runs; pages are read and laid out in parallel
(``threads=0``, the default, uses every core; ``1`` runs sequentially).
"""

from ._native import extract_toc, __version__

__all__ = ["extract_toc", "__version__"]
