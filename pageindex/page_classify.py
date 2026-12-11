"""Page Classify: the type of a PDF, or of each of its pages, among the types
you name."""
import os
import time
from functools import partial
from typing import Any, Iterable, Mapping, Optional, Union

from .client import (PageIndexClient, _cloud_client, _page_range, _start_job,
                     _warn_job_keeps_no_file)
from .errors import PageIndexAPIError

Types = Union[Mapping[str, Optional[str]], Iterable[Union[str, Mapping[str, Any]]]]
_OPTIONS = ("granularity", "pages", "wait", "timeout", "persist_results",
            "collection", "folder_id")


def _types(types: Types) -> list[dict]:
    """The API's types: [{"name", "description"}]."""
    if isinstance(types, str):
        types = [types]
    if isinstance(types, Mapping):
        if types.keys() & {"name", "description"}:
            raise PageIndexAPIError(
                'types {"name": ...} could be one type or types named "name" '
                'or "description": pass one type in a list, [{"name": ..., '
                '"description": ...}], and a type with such a name as '
                '[{"name": "name", "description": ...}].')
        option = next((key for key in types if key in _OPTIONS), None)
        if option:
            raise PageIndexAPIError(
                f'types has "{option}", an option of classify(): pass it as '
                f'classify(document, types, {option}=...), and a type of that '
                f'name as [{{"name": "{option}", "description": ...}}].')
        return [{"name": name, **({"description": about} if about else {})}
                for name, about in types.items()]
    return [dict(t) if isinstance(t, Mapping) else {"name": t} for t in types]


class PageClassifyClient:
    """
    Page Classify over your PDFs and PageIndex cloud documents. Cloud-only.

        client = PageClassifyClient()   # reads PAGEINDEX_API_KEY
        job = client.classify("invoice.pdf", {
            "invoice": "A bill asking for payment",
            "receipt": "Proof of a purchase already paid",
        })
        job["type"]

    A PDF given by its path is sent with the job and read for it alone: it is
    not kept as a document, and is deleted 48 hours after the job ends. The
    job, with its result, is kept 7 days, or until you delete it with
    ``persist_results=True``. ``client.documents`` is the ``PageIndexClient``
    over your documents, the ones every other client sees with the same key.

    Args:
        api_key (str, optional): Your PageIndex API key. Defaults to the
            PAGEINDEX_API_KEY environment variable.
        base_url (str, optional): The PageIndex API's address. Defaults to
            https://api.pageindex.ai.
        client (PageIndexClient, optional): A cloud ``PageIndexClient`` to
            work through, in place of ``api_key`` and ``base_url``.
    """

    def __init__(self, api_key: Optional[str] = None, *,
                 base_url: Optional[str] = None,
                 client: Optional[PageIndexClient] = None):
        self.documents = _cloud_client(api_key, client, "PageClassifyClient",
                                       None, base_url)

    def classify(
        self,
        document: Union[str, os.PathLike],
        types: Types,
        *,
        granularity: str = "document",
        pages: Union[str, int, tuple[int, int], None] = None,
        wait: bool = True,
        timeout: float = 1800.0,
        persist_results: bool = False,
        collection: Optional[str] = None,
        folder_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Classify a PDF, or each of its pages, among ``types``.

            job = client.classify("packet.pdf", types, granularity="page")
            [(p["page"], p["type"]) for p in job["pages"]]

        Args:
            document (str): A PDF's path: the file is sent with the job,
                read for it alone and deleted 48 hours after it ends; it is
                not kept as a document. Or the ``doc_id`` of an uploaded
                document: one still processing is waited for first, and with
                ``wait=False`` raises PageIndexAPIError (HTTP 409). Only the
                classification is charged, once the job completes; a job
                that fails is not charged.
            types (dict | list | str): The types, by name: {name:
                description} (a description may be None), a list of names,
                one name, or a list of {"name", "description"}. 1 to 50;
                names and descriptions hold at most 8,000 characters, all
                told.
            granularity (str): "document" (default): one type for the
                document, from its first 5 pages unless ``pages`` names
                others. "page": a type for each page, every page unless
                ``pages`` names fewer.
            pages (str | int | tuple, optional): Read these pages only:
                "3-9", (3, 9) or 3.
            wait (bool): Return the job once it is completed (default), up to
                ``timeout`` seconds; raises PageIndexAPIError if it failed,
                could not read some of its pages, or is not done in time (it
                goes on running). Read such a job with ``get_classify()``.
                False returns it pending once it starts: ``wait_classify()``
                waits for it later.
            timeout (float): Seconds to wait, a document still processing
                included. Defaults to 30 minutes.
            persist_results (bool): Keep the job, with its result, until you
                delete it with ``delete_classify()``, at no charge, and read
                it any time with ``get_classify(job_id)``. False (default)
                deletes it 7 days after it ends.
            collection, folder_id: No longer used, with a FutureWarning:
                they placed the document a PDF sent was kept as. To keep a
                PDF, upload it with ``PageSearchClient.upload()`` and pass
                its ``doc_id``; ``upload()`` takes a collection by ID, which
                ``documents.get_collection_id(name)`` looks up.

        Returns:
            dict: The job: {'id', 'status', 'doc_id', 'configuration',
            'persist_results', 'created_at', 'updated_at'}; 'doc_id' is None
            for a PDF sent. 'status' is "pending", "running",
            "completed" or "failed". Completed, it also has 'type' and
            'confidence' ("document"), or 'pages', each {'page', 'type',
            'confidence'} ("page"); a type is None for a document or page of
            none of the types. And 'failed_pages' and 'usage' ({'pages',
            'credits'}); failed, 'error_message'. Classifying costs $1 per
            1,000 pages read.
        """
        api = self.documents._api
        configuration: dict[str, Any] = {
            "types": _types(types), "granularity": granularity}
        if isinstance(pages, tuple):
            pages = "{}-{}".format(*_page_range(pages))
        if pages is not None:
            configuration["target_pages"] = str(pages)
        _warn_job_keeps_no_file("classify", collection, folder_id)
        deadline = time.monotonic() + timeout
        create = partial(api.create_classify, configuration,
                         persist_results=persist_results)
        job = _start_job(create, self.documents, os.fspath(document), wait, deadline)
        return self._done(job, deadline, timeout) if wait else job

    def _done(self, job: dict, deadline: float, timeout: float) -> dict:
        import requests
        api = self.documents._api
        poll_failures = 0
        while job["status"] in ("pending", "running"):
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(1, remaining))
            if time.monotonic() >= deadline:
                raise PageIndexAPIError(
                    f"Classify job {job['id']} is still {job['status']} after "
                    f"{timeout:g}s. It goes on running in the cloud — read "
                    "it with get_classify(job_id).")
            try:
                job = api.get_classify(job["id"])
                poll_failures = 0
            except (PageIndexAPIError, requests.RequestException) as exc:
                poll_failures += 1
                if poll_failures < 3 and getattr(
                        exc, "status_code", None) not in (401, 403, 404):
                    continue
                raise PageIndexAPIError(
                    f"Could not read classify job {job['id']}: {exc}. It may "
                    "still be running in the cloud — read it with "
                    "get_classify(job_id).",
                    status_code=getattr(exc, "status_code", None)) from exc
        if job["status"] != "completed":
            raise PageIndexAPIError(
                f"Classify job {job['id']} {job['status']}"
                + (f": {job['error_message']}" if job.get("error_message") else "."))
        if job.get("failed_pages"):
            raise PageIndexAPIError(
                f"Classify job {job['id']} has pages it could not read: "
                f"{', '.join(map(str, job['failed_pages']))}. Its result leaves "
                "them out: read it with get_classify(job_id).")
        return job

    def wait_classify(self, job_id: str, timeout: float = 1800.0) -> dict[str, Any]:
        """
        Wait for a classify job, and return it once it is completed: the dict
        ``classify()`` returns. Raises PageIndexAPIError if it failed, could
        not read some of its pages, or is not done within ``timeout`` seconds
        (it goes on running).
        """
        deadline = time.monotonic() + timeout
        return self._done(self.documents._api.get_classify(job_id), deadline, timeout)

    def get_classify(self, job_id: str) -> dict[str, Any]:
        """
        Get a classify job, with its result once it is completed: the dict
        ``classify()`` returns. A job is deleted 7 days after it ends, unless
        it persists its results: then this raises PageIndexAPIError (HTTP
        404).
        """
        return self.documents._api.get_classify(job_id=job_id)

    def delete_classify(self, job_id: str) -> dict[str, Any]:
        """
        Delete a classify job that has ended, its result and a PDF sent with
        it, before they are deleted on their own; a job that persists its
        results goes only this way. One still pending or running raises
        PageIndexAPIError (HTTP 409). A document it read stays.

        Returns:
            dict: {'id', 'deleted': True}.
        """
        return self.documents._api.delete_classify(job_id)
