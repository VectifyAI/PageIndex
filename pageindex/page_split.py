"""Page Split: the documents a PDF bundles, each with its pages and its type
among the types you name."""
import os
import time
from functools import partial
from typing import Any, Iterable, Mapping, Optional, Union

from .client import (PageIndexClient, _cloud_client, _start_job,
                     _warn_job_keeps_no_file)
from .errors import PageIndexAPIError

Types = Union[Mapping[str, Optional[str]], Iterable[Union[str, Mapping[str, Any]]]]
_OPTIONS = ("rules", "wait", "timeout", "persist_results", "collection", "folder_id")


def _types(types: Types) -> list[dict]:
    """The API's types: [{"name", "description", "identifier_key"}]."""
    if isinstance(types, str):
        types = [types]
    if isinstance(types, Mapping):
        if types.keys() & {"name", "description", "identifier_key", "identifier"}:
            raise PageIndexAPIError(
                'types {"name": ...} could be one type or types named "name", '
                '"description", "identifier_key" or "identifier": pass one '
                'type in a list, [{"name": ..., "identifier_key": ...}], and a '
                'type with such a name as [{"name": "name", "description": ...}].')
        option = next((key for key in types if key in _OPTIONS), None)
        if option:
            raise PageIndexAPIError(
                f'types has "{option}", an option of split(): pass it as '
                f'split(document, {option}=...), and a type of that name as '
                f'[{{"name": "{option}", "description": ...}}].')
        return [{"name": name, **({"description": about} if about else {})}
                for name, about in types.items()]
    return [dict(t) if isinstance(t, Mapping) else {"name": t} for t in types]


class PageSplitClient:
    """
    Page Split over your PDFs and PageIndex cloud documents. Cloud-only.

        client = PageSplitClient()   # reads PAGEINDEX_API_KEY
        job = client.split("bundle.pdf", {
            "invoice": "A bill asking for payment",
            "receipt": "Proof of a purchase already paid",
        })
        [(d["start_page"], d["end_page"], d["type"]) for d in job["documents"]]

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
        self.documents = _cloud_client(api_key, client, "PageSplitClient",
                                       None, base_url)

    def split(
        self,
        document: Union[str, os.PathLike],
        types: Optional[Types] = None,
        *,
        rules: Optional[str] = None,
        wait: bool = True,
        timeout: float = 3600.0,
        persist_results: bool = False,
        collection: Optional[str] = None,
        folder_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Split a PDF that bundles several documents into those documents.

            job = client.split("returns.pdf", [
                {"name": "Form 1040", "description": "An individual return"},
                {"name": "Schedule K-1", "description": "A partner's share",
                 "identifier_key": "the partner the K-1 is for"},
            ], rules="Keep each state's forms with its return.")
            job["documents"]

        Args:
            document (str): A PDF's path: the file is sent with the job,
                read for it alone and deleted 48 hours after it ends; it is
                not kept as a document. Or the ``doc_id`` of an uploaded
                document: one still processing is waited for first, and with
                ``wait=False`` raises PageIndexAPIError (HTTP 409). Every
                page is read. Only the split is charged, once the job
                completes; a job that fails is not charged.
            types (dict | list | str, optional): The types to label the
                documents with: {name: description} (a description may be
                None), a list of names, one name, or a list of {"name",
                "description", "identifier_key"}. "identifier_key" says what
                tells two documents of that type apart: two with different
                identifiers are split.
                Without types the PDF is split and every document's type is
                None. 100 at most; the types and ``rules`` hold at most
                50,000 characters, all told.
            rules (str, optional): How you want your documents split, in
                your words.
            wait (bool): Return the job once it is completed (default), up to
                ``timeout`` seconds; raises PageIndexAPIError if it failed or
                is not done in time (it goes on running). Read such a job
                with ``get_split()``. False returns it pending once it
                starts: ``wait_split()`` waits for it later.
            timeout (float): Seconds to wait, a document still processing
                included. Defaults to 1 hour.
            persist_results (bool): Keep the job, with its result, until you
                delete it with ``delete_split()``, at no charge, and read it
                any time with ``get_split(job_id)``. False (default) deletes
                it 7 days after it ends.
            collection, folder_id: No longer used, with a FutureWarning:
                they placed the document a PDF sent was kept as. To keep a
                PDF, upload it with ``PageSearchClient.upload()`` and pass
                its ``doc_id``; ``upload()`` takes a collection by ID, which
                ``documents.get_collection_id(name)`` looks up.

        Returns:
            dict: The job: {'id', 'status', 'doc_id', 'configuration',
            'persist_results', 'created_at', 'updated_at'}; 'doc_id' is None
            for a PDF sent. 'status' is "pending", "running",
            "completed" or "failed". Completed, it also has 'documents', in
            page order, each {'start_page', 'end_page', 'type'} (a type is
            None for a document none of the types fits) with its
            'identifier' (for a type with an identifier_key; left out when
            none is read), and 'usage' ({'pages', 'credits'}); failed,
            'error_message'. Splitting costs $5 per 1,000 pages.
        """
        api = self.documents._api
        configuration: dict[str, Any] = {}
        if types:
            configuration["types"] = _types(types)
        if rules:
            configuration["rules"] = rules
        _warn_job_keeps_no_file("split", collection, folder_id)
        deadline = time.monotonic() + timeout
        create = partial(api.create_split, configuration,
                         persist_results=persist_results)
        job = _start_job(create, self.documents, os.fspath(document), wait, deadline)
        return self._done(job, deadline, timeout) if wait else job

    def _done(self, job: dict, deadline: float, timeout: float) -> dict:
        import requests
        api = self.documents._api
        interval = 2.0
        poll_failures = 0
        while job["status"] in ("pending", "running"):
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(interval, remaining))
            if time.monotonic() >= deadline:
                raise PageIndexAPIError(
                    f"Split job {job['id']} is still {job['status']} after "
                    f"{int(timeout)}s. It goes on running in the cloud — read "
                    "it with get_split(job_id).")
            interval = min(interval * 1.5, 15.0)
            try:
                job = api.get_split(job["id"])
                poll_failures = 0
            except (PageIndexAPIError, requests.RequestException) as exc:
                poll_failures += 1
                if poll_failures < 3 and getattr(
                        exc, "status_code", None) not in (401, 403, 404):
                    continue
                raise PageIndexAPIError(
                    f"Could not read split job {job['id']}: {exc}. It may "
                    "still be running in the cloud — read it with "
                    "get_split(job_id).",
                    status_code=getattr(exc, "status_code", None)) from exc
        if job["status"] != "completed":
            raise PageIndexAPIError(
                f"Split job {job['id']} {job['status']}"
                + (f": {job['error_message']}" if job.get("error_message") else "."))
        return job

    def wait_split(self, job_id: str, timeout: float = 3600.0) -> dict[str, Any]:
        """
        Wait for a split job, and return it once it is completed: the dict
        ``split()`` returns. Raises PageIndexAPIError if it failed or is not
        done within ``timeout`` seconds (it goes on running).
        """
        deadline = time.monotonic() + timeout
        return self._done(self.documents._api.get_split(job_id), deadline, timeout)

    def get_split(self, job_id: str) -> dict[str, Any]:
        """
        Get a split job, with its result once it is completed: the dict
        ``split()`` returns. A job is deleted 7 days after it ends, unless it
        persists its results: then this raises PageIndexAPIError (HTTP 404).
        """
        return self.documents._api.get_split(job_id=job_id)

    def delete_split(self, job_id: str) -> dict[str, Any]:
        """
        Delete a split job that has ended, its result and a PDF sent with it,
        before they are deleted on their own; a job that persists its results
        goes only this way. One still pending or running raises
        PageIndexAPIError (HTTP 409). A document it read stays.

        Returns:
            dict: {'id', 'deleted': True}.
        """
        return self.documents._api.delete_split(job_id)
