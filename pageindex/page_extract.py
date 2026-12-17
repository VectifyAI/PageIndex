"""Page Extract: JSON that fits a schema, extracted from a PDF."""
import os
import time
from functools import partial
from typing import Any, Optional, Union

from .client import (PageIndexClient, _cloud_client, _page_range, _pageindex_alias,
                     _start_job, _warn_job_keeps_no_file)
from .errors import PageIndexAPIError


class PageExtractClient:
    """
    Page Extract over your PDFs and PageIndex cloud documents. Cloud-only.

        client = PageExtractClient()   # reads PAGEINDEX_API_KEY
        job = client.extract("invoice.pdf", schema)
        job["extract_result"]

    A PDF given by its path is sent with the job and read for it alone: it is
    not kept as a document, and is deleted 48 hours after the job ends. The
    job, with its result, is kept 7 days, or until you delete it with
    ``persist_results=True``. ``client.documents`` is the ``PageIndexClient``
    over your documents, the ones every other client sees with the same key.

    Args:
        api_key (str, optional): Your PageIndex API key. Defaults to the
            PAGEINDEX_API_KEY environment variable, then to
            PAGEINDEX_EXTRACT_API_KEY, where Page Extract's SDK read its key.
        base_url (str, optional): The PageIndex API's address. Defaults to
            https://api.pageindex.ai.
        client (PageIndexClient, optional): A cloud ``PageIndexClient`` to
            work through, in place of ``api_key`` and ``base_url``.
    """

    def __init__(self, api_key: Optional[str] = None, *,
                 base_url: Optional[str] = None,
                 client: Optional[PageIndexClient] = None):
        self.documents = _cloud_client(api_key, client, "PageExtractClient",
                                       "PAGEINDEX_EXTRACT_API_KEY", base_url)

    pageindex = _pageindex_alias("PageExtractClient")

    def extract(
        self,
        document: Union[str, os.PathLike],
        schema: Any,
        *,
        model: Optional[str] = None,
        tier: Optional[str] = None,
        pages: Union[str, int, tuple[int, int], None] = None,
        cite_sources: Union[bool, str] = False,
        confidence_scores: bool = False,
        system_prompt: Optional[str] = None,
        wait: bool = True,
        timeout: float = 3600.0,
        persist_results: bool = False,
        collection: Optional[str] = None,
        folder_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Extract JSON that fits ``schema`` from a PDF.

            job = client.extract("invoice.pdf", schema)
            job["extract_result"]

        Args:
            document (str): A PDF's path: the file is sent with the job,
                read for it alone and deleted 48 hours after it ends; it is
                not kept as a document. Or the ``doc_id`` of an uploaded
                document: one still processing is waited for first, and with
                ``wait=False`` raises PageIndexAPIError (HTTP 409). Only the
                extraction is charged, once the job completes; a job that
                fails or is cancelled is not charged.
            schema (dict | type): A JSON Schema whose top is an object or an
                array, or a Pydantic model class.
            model (str, optional): The version of Page Extract that runs the
                job: "page-extract-2" (default), the most accurate, which has
                no tiers, or "page-extract-1", which has.
            tier (str, optional): page-extract-1's tier: "standard" (its
                default, $0.03 a page), "pro" ($0.05) or "max" ($0.10, the
                most accurate). It needs ``model="page-extract-1"``.
            pages (str | int | tuple, optional): Extract from these pages
                only: "3-9", (3, 9) or 3. The extraction is charged for them
                alone.
            cite_sources (bool | str): True or "page" gives the page each
                value was read on, under 'extract_metadata'. "box" also gives
                its box on that page, as in chat citations; it needs
                page-extract-2, the default.
            confidence_scores (bool): Give each value a score from 0 to 1,
                under 'extract_metadata'. The scores rank a job's values for
                review, the lowest first; they are not probabilities. It
                needs page-extract-2, the default.
            system_prompt (str, optional): Your own instructions for the
                extraction.
            wait (bool): Return the job once it is completed (default), up to
                ``timeout`` seconds; raises PageIndexAPIError if it failed or
                was cancelled, or is not done in time (it goes on running:
                read it with ``get_extract()``). False returns it pending
                once it starts: ``wait_extract()`` waits for it later.
            timeout (float): Seconds to wait, a document still processing
                included. Defaults to 1 hour.
            persist_results (bool): Keep the job, with its result, until you
                delete it with ``delete_extract()``, at no charge, and read it
                any time with ``get_extract(job_id)``. False (default) deletes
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
            "completed", "failed" or "cancelled". Completed, it also has
            'extract_result' (the JSON that fits the schema),
            'extract_metadata' ({'field_metadata': {...}}, with
            ``cite_sources`` the page of each value by its JSON Pointer, as
            ``{"/rows/0/total": {"page": 3}}``; with "box" also its
            ``"box"``, [left, top, right, bottom] in fractions of the page
            from its top left, which ``page_image(box=)`` takes; with
            ``confidence_scores`` each value's ``"confidence"``) and 'usage'
            ({'pages', 'credits'}); failed, 'error_message'.
        """
        api = self.documents._api
        if isinstance(schema, dict):
            data_schema = schema
        elif hasattr(schema, "model_json_schema"):
            data_schema = schema.model_json_schema()
        else:
            raise PageIndexAPIError(
                "schema must be a JSON Schema (a dict) or a Pydantic model class.")
        # The API runs a job that names no model on page-extract-2.
        configuration: dict[str, Any] = {"data_schema": data_schema}
        if model:
            configuration["model"] = model
        if tier:
            configuration["tier"] = tier
        if isinstance(pages, tuple):
            pages = "{}-{}".format(*_page_range(pages))
        if pages is not None:
            configuration["target_pages"] = str(pages)
        if cite_sources:
            configuration["cite_sources"] = cite_sources
        if confidence_scores:
            configuration["confidence_scores"] = True
        if system_prompt:
            configuration["system_prompt"] = system_prompt
        _warn_job_keeps_no_file("extract", collection, folder_id)
        deadline = time.monotonic() + timeout
        create = partial(api.create_extract, configuration,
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
                time.sleep(min(3, remaining))
            if time.monotonic() >= deadline:
                raise PageIndexAPIError(
                    f"Extract job {job['id']} is still {job['status']} after "
                    f"{timeout:g}s. It goes on running in the cloud — read "
                    "it with get_extract(job_id), or stop it with "
                    "cancel_extract(job_id).")
            try:
                job = api.get_extract(job["id"])
                poll_failures = 0
            except (PageIndexAPIError, requests.RequestException) as exc:
                poll_failures += 1
                if poll_failures < 3 and getattr(
                        exc, "status_code", None) not in (401, 403, 404):
                    continue
                raise PageIndexAPIError(
                    f"Could not read extract job {job['id']}: {exc}. It may "
                    "still be running in the cloud — read it with "
                    "get_extract(job_id), or stop it with "
                    "cancel_extract(job_id).",
                    status_code=getattr(exc, "status_code", None)) from exc
        if job["status"] != "completed":
            raise PageIndexAPIError(
                f"Extract job {job['id']} {job['status']}"
                + (f": {job['error_message']}" if job.get("error_message") else "."))
        return job

    def wait_extract(self, job_id: str, timeout: float = 3600.0) -> dict[str, Any]:
        """
        Wait for an extract job, and return it once it is completed: the
        dict ``extract()`` returns. Raises PageIndexAPIError if it failed or
        was cancelled, or is not done within ``timeout`` seconds (it goes on
        running).
        """
        deadline = time.monotonic() + timeout
        return self._done(self.documents._api.get_extract(job_id), deadline, timeout)

    def get_extract(self, job_id: str) -> dict[str, Any]:
        """
        Get an extract job, with its result once it is completed: the dict
        ``extract()`` returns. A job is deleted 7 days after it ends, unless
        it persists its results: then this raises PageIndexAPIError (HTTP
        404).
        """
        return self.documents._api.get_extract(job_id=job_id)

    def list_extracts(self, limit: int = 20,
                      after: Optional[str] = None) -> dict[str, Any]:
        """
        List your extract jobs, newest first, without their results.

        Args:
            limit (int): Maximum jobs to return (1-100).
            after (str, optional): The last page's 'next', for the page after
                it.

        Returns:
            dict: {'jobs': [...], 'next'}; 'next' is the id to pass as
            ``after``, or None on the last page.
        """
        return self.documents._api.list_extracts(limit=limit, after=after)

    def cancel_extract(self, job_id: str) -> dict[str, Any]:
        """
        Stop an extract job that is pending or running: nothing is charged.
        One that has already ended raises PageIndexAPIError (HTTP 409).

        Returns:
            dict: The job, cancelled.
        """
        return self.documents._api.cancel_extract(job_id=job_id)

    def delete_extract(self, job_id: str) -> dict[str, Any]:
        """
        Delete an extract job, its result and a PDF sent with it, before
        they are deleted on their own; a job that persists its results goes
        only this way. A document it read stays.

        Returns:
            dict: {'id', 'deleted': True}.
        """
        return self.documents._api.delete_extract(job_id=job_id)
