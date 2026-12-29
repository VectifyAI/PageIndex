"""Page Outline: a PDF's outline, its headings in reading order, made without
keeping the PDF as a document."""
import os
import time
from functools import partial
from typing import Any, Literal, Optional, Union

from .client import (_NO_KEY, PageIndexClient, _declared_mode, _env_key, _known_format,
                     _read_gap, _start_job)
from .errors import PageIndexAPIError


class PageOutlineClient:
    """
    Page Outline: a PDF's outline, its headings in reading order, made
    without keeping the PDF as a document.

        client = PageOutlineClient()   # reads PAGEINDEX_API_KEY
        job = client.outline("report.pdf", tier="pro")
        print(job["result"]["outline"])

        PageOutlineClient(mode="local").outline("report.pdf")   # Flash, on this machine

    In the cloud a job makes the outline: the PDF is deleted 48 hours after
    the job ends, and the job, with its outline, 7 days after, or kept until
    you delete it with ``persist_results=True``; ``delete_outline()``
    deletes both sooner. Locally Flash reads the PDF on your machine, with
    no model, and nothing is stored.

    Args:
        api_key (str, optional): Your PageIndex API key, for the cloud.
            Defaults to the PAGEINDEX_API_KEY environment variable, as Page
            Search's, Page Extract's, Page Classify's and Page Split's
            clients do; with no key there, raises PageIndexAPIError.
        base_url (str, optional): The PageIndex API's address, for the
            cloud. Defaults to https://api.pageindex.ai.
        client (PageIndexClient, optional): A ``PageIndexClient`` to work
            through, in place of ``api_key`` and ``base_url``: a cloud one
            for the cloud, a local one (``PageIndexClient()``) for local
            mode.
        mode (str, optional): "local" makes outlines on this machine and
            reads no key from the environment; "cloud" needs a key. Must
            agree with ``api_key`` and ``client``.
    """

    def __init__(self, api_key: Optional[str] = None, *,
                 base_url: Optional[str] = None,
                 client: Optional[PageIndexClient] = None,
                 mode: Optional[Literal["cloud", "local"]] = None):
        from .cloud_api import CloudAPI
        if client is not None and (api_key is not None or base_url is not None):
            raise PageIndexAPIError(
                "PageOutlineClient takes api_key and base_url, or client, not both.")
        mode = _declared_mode(mode, "PageOutlineClient")
        if client is None and (mode != "local" or api_key is not None):
            key = api_key if api_key is not None else _env_key()
            if not key:
                raise PageIndexAPIError(
                    _NO_KEY.format("PageOutlineClient") + ' Or pass mode="local" '
                    "to outline with Flash on this machine, free.")
            client = PageIndexClient(key, base_url=base_url)
        elif base_url is not None:
            raise PageIndexAPIError(
                'base_url is the PageIndex API\'s address, and mode="local" '
                "makes outlines on this machine. Drop one of them.")
        self._api = (client._api if client is not None
                     and isinstance(client._api, CloudAPI) else None)
        if mode is not None and (mode == "local") != (self._api is None):
            raise PageIndexAPIError(
                f'mode="{mode}" disagrees with the '
                f'{"client" if api_key is None else "api_key"} given, which is '
                f'{"local" if self._api is None else "cloud"}. Drop one of them.')
        self._documents = client if self._api is not None else None

    def outline(
        self,
        document: Union[str, os.PathLike],
        *,
        tier: Optional[Literal["lite", "standard", "pro"]] = None,
        outline_structure: Optional[Literal["flat", "hierarchical"]] = None,
        format: Literal["json", "text"] = "text",
        wait: bool = True,
        timeout: float = 3600.0,
        cache: bool = True,
        persist_results: bool = False,
    ) -> dict[str, Any]:
        """
        Outline a PDF.

            job = client.outline("2023-annual-report.pdf", tier="pro",
                                 outline_structure="hierarchical")
            job["result"]["outline"]

        Args:
            document (str): A PDF's path. In the cloud it is sent with the
                job and kept until 48 hours after the job ends. Or, in the
                cloud, the ``doc_id`` of an uploaded document: one still
                processing is waited for first, and with ``wait=False``
                raises PageIndexAPIError (HTTP 409). The outline is the
                job's; the document's own, which
                ``PageIndexClient.get_outline()`` reads, is not changed.
            tier (str, optional): What finds the headings. "lite", flat
                only, reads the PDF's text layer with Flash and no model, at
                $0.50 per 1,000 pages; a PDF it finds no headings in, as a
                scan, raises PageIndexAPIError. "standard", a model reading
                each page, at $1 flat and $2 hierarchical. "pro", our most
                accurate model, at $3 flat and $5 hierarchical. In the cloud
                "standard" is the default, and a job is charged once its
                outline is made; one that fails is not. Locally only "lite"
                runs, free.
            outline_structure (str, optional): "flat" (the default) lists
                the headings at one level; "hierarchical" nests them, each
                with its level.
            format (str): "text" (the default) gives the headings as lines
                of text, about half the tokens of the list, as
                ``PageIndexClient.get_outline(format="text")`` gives them;
                "json" as a list. With ``wait=False``, pass it to
                ``wait_outline()`` or ``get_outline()``.
            wait (bool): Cloud: return the job once it is completed
                (default), up to ``timeout`` seconds; raises
                PageIndexAPIError if it failed or is not done in time (it
                goes on running: read it with ``get_outline()``). False
                returns it pending: ``wait_outline()`` waits for it later.
                Local: the outline is made in this call.
            timeout (float): Cloud: seconds to wait. Defaults to 1 hour.
            cache (bool): Cloud: the same PDF sent again, or the same
                document, with the same ``tier`` and ``outline_structure``,
                within 7 days of the job that made its outline, gets that
                outline at once, free (default). False makes the outline
                again, charged.
            persist_results (bool): Cloud: keep the job, with its outline,
                until you delete it with ``delete_outline()``, at no charge,
                and read it any time with ``get_outline(job_id)``. False
                (default) deletes it 7 days after it ends. The PDF is deleted
                48 hours after the job ends either way. Locally nothing is
                stored, so True raises PageIndexAPIError.

        Returns:
            dict: The job: {'id', 'status', 'doc_id', 'outline_structure',
            'tier', 'persist_results', 'created_at', 'updated_at'}; 'doc_id'
            is None for a PDF sent. 'status' is "pending", "running",
            "completed" or "failed". Completed, it also has 'result',
            {'pages', 'outline'}: the page count and the headings, one
            string, or with format="json" a list, each {'title', 'level',
            'page'}, without 'level' when flat; and 'usage', {'pages',
            'credits'}.
            Failed, 'error_message'. Locally {'status': "completed",
            'outline_structure': "flat", 'tier': "lite", 'result'}.
        """
        _known_format(format)
        document = os.fspath(document)
        if self._api is None or self._documents is None:
            if not os.path.isfile(document):
                raise FileNotFoundError(document)
            if persist_results:
                raise PageIndexAPIError(
                    "persist_results is cloud-only: locally outline() returns "
                    "the outline itself, and nothing is stored.")
            return _local_outline(document, tier, outline_structure, format)
        deadline = time.monotonic() + timeout
        create = partial(self._api.create_outline_job, outline_structure=outline_structure,
                         tier=tier, cache=cache, persist_results=persist_results)
        job = _start_job(create, self._documents, document, wait, deadline)
        if not wait:
            return job
        if job["status"] == "completed" and format == "text":
            # An outline made before comes back with the job, as JSON
            job = self._api.get_outline_job(job["id"], format)
        return self._done(job, format, deadline, timeout)

    def _cloud(self, method: str):
        if self._api is None:
            raise PageIndexAPIError(
                f"{method} is cloud-only: locally outline() returns the "
                "outline itself.")
        return self._api

    def _done(self, job: dict, format: str, deadline: float,
              timeout: float) -> dict:
        import requests
        poll_failures = 0
        started = time.monotonic()
        while job["status"] in ("pending", "running"):
            if time.monotonic() > deadline:
                raise PageIndexAPIError(
                    f"Outline job {job['id']} is still {job['status']} after "
                    f"{int(timeout)}s. It goes on running in the cloud — read "
                    "it with get_outline(job_id).")
            time.sleep(_read_gap(started))
            try:
                job = self._cloud("wait_outline").get_outline_job(job["id"], format)
                poll_failures = 0
            except (PageIndexAPIError, requests.RequestException) as exc:
                poll_failures += 1
                if poll_failures < 3 and getattr(
                        exc, "status_code", None) not in (401, 403, 404):
                    continue
                raise PageIndexAPIError(
                    f"Could not read outline job {job['id']}: {exc}. It may "
                    "still be running in the cloud — read it with "
                    "get_outline(job_id).",
                    status_code=getattr(exc, "status_code", None)) from exc
        if job["status"] != "completed":
            raise PageIndexAPIError(
                f"Outline job {job['id']} {job['status']}"
                + (f": {job['error_message']}" if job.get("error_message") else "."))
        return job

    def wait_outline(self, job_id: str, timeout: float = 3600.0,
                     format: Literal["json", "text"] = "text") -> dict[str, Any]:
        """
        Wait for an outline job, and return it once it is completed: the
        dict ``outline()`` returns. Raises PageIndexAPIError if it failed or
        is not done within ``timeout`` seconds (it goes on running).
        Cloud-only.
        """
        api = self._cloud("wait_outline")
        return self._done(api.get_outline_job(job_id, _known_format(format)), format,
                          time.monotonic() + timeout, timeout)

    def get_outline(self, job_id: str,
                    format: Literal["json", "text"] = "text") -> dict[str, Any]:
        """
        Get an outline job, with its outline once it is completed: the dict
        ``outline()`` returns. A job is deleted 7 days after it ends, unless
        it persists its results: then this raises PageIndexAPIError (HTTP
        404). Cloud-only.
        """
        return self._cloud("get_outline").get_outline_job(job_id, _known_format(format))

    def delete_outline(self, job_id: str) -> dict[str, Any]:
        """
        Delete an outline job that has ended, its outline and its PDF, before
        they are deleted on their own; a job that persists its results goes
        only this way. One still pending or running raises PageIndexAPIError
        (HTTP 409). Cloud-only.

        Returns:
            dict: {'id', 'deleted': True}.
        """
        return self._cloud("delete_outline").delete_outline_job(job_id)


def _local_outline(pdf: str, tier: Optional[str],
                   outline_structure: Optional[str], format: str) -> dict:
    """Lite's outline, made by Flash on this machine: the headings printed on
    the pages, not the PDF's bookmarks."""
    if tier not in (None, "lite"):
        raise PageIndexAPIError(
            f'tier="{tier}" is cloud-only: locally Flash makes the outline, '
            f'tier="lite". PageOutlineClient(api_key=...) runs the {tier} '
            "tier in the cloud.")
    if outline_structure not in (None, "flat"):
        raise PageIndexAPIError(
            'tier="lite" makes flat outlines only: '
            "PageOutlineClient(api_key=...) makes a hierarchical one in the "
            "cloud.")
    import pypdfium2 as pdfium

    from .flash import page_index_flash
    from .utils import outline_headings, outline_text
    tree = page_index_flash(pdf, summary=False, optimize=False,
                            use_embedded_toc=False, flat=True, intros=False)
    # Finding no structure, Flash titles each page "Page N": no headings
    outline = [] if tree.get("toc_source") == "pages" else [
        {"title": h["title"], "page": h["page"]}
        for h in outline_headings(tree["structure"])]
    if not outline:
        raise PageIndexAPIError(
            "Lite found no headings in the PDF's text layer, which a scan "
            "does not have; the standard or pro tier reads the pages in the "
            "cloud.")
    document = pdfium.PdfDocument(pdf)
    try:
        pages = len(document)
    finally:
        document.close()
    return {
        "status": "completed",
        "outline_structure": "flat",
        "tier": "lite",
        "result": {
            "pages": pages,
            "outline": outline_text(outline, flat=True) if format == "text" else outline,
        },
    }
