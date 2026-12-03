"""Page Classify: the type of a PDF, or of each of its pages, among the types
you name."""
import os
import time
from typing import Any, Iterable, Mapping, Optional, Union

from .client import (PageIndexClient, _cloud_client, _page_range,
                     _warn_job_file_stored_as)
from .errors import PageIndexAPIError
from .page_extract import PageExtractClient

COLLECTION = "Page Classify"

Types = Union[Mapping[str, Optional[str]], Iterable[Union[str, Mapping[str, Any]]]]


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
        return [{"name": name, **({"description": about} if about else {})}
                for name, about in types.items()]
    return [dict(t) if isinstance(t, Mapping) else {"name": t} for t in types]


class PageClassifyClient:
    """
    Page Classify over your PageIndex cloud documents. Cloud-only.

        client = PageClassifyClient()   # reads PAGEINDEX_API_KEY
        job = client.classify("invoice.pdf", {
            "invoice": "A bill asking for payment",
            "receipt": "Proof of a purchase already paid",
        })
        job["type"]

    A PDF given by its path is uploaded to the "Page Classify" collection,
    with no outline built. The documents are the ones every other client
    sees with the same key; ``client.documents`` is the ``PageIndexClient``
    over them, for listing and deleting them.

    Args:
        api_key (str, optional): Your PageIndex API key. Defaults to the
            PAGEINDEX_API_KEY environment variable.
        client (PageIndexClient, optional): A cloud ``PageIndexClient`` to
            work through, in place of ``api_key``.
    """

    def __init__(self, api_key: Optional[str] = None, *,
                 client: Optional[PageIndexClient] = None):
        self.documents = _cloud_client(api_key, client, "PageClassifyClient", None)
        self._collections: dict[str, str] = {}

    # Finds or makes the collection a file is kept in, as Page Extract does.
    _collection = PageExtractClient._collection

    def classify(
        self,
        document: Union[str, os.PathLike],
        types: Types,
        *,
        granularity: str = "document",
        pages: Union[str, int, tuple[int, int], None] = None,
        wait: bool = True,
        timeout: float = 1800.0,
        collection: Optional[str] = COLLECTION,
        folder_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Classify a PDF, or each of its pages, among ``types``.

            job = client.classify("packet.pdf", types, granularity="page")
            [(p["page"], p["type"]) for p in job["pages"]]

        Args:
            document (str): A PDF's path: the file is uploaded to
                ``collection`` with the job, with no outline built, and
                kept as a document from then on. Only the classification is
                charged, once the job completes; a job that fails is not
                charged, and leaves a file it uploaded as a failed document,
                with its name and file but no pages, until you delete it.
                Uploading the same file again uses the stored document,
                unless it failed: then the file is uploaded as a new
                document, usually under a suffixed name such as
                ``name_1.pdf``. A stored document still processing is waited
                for first, with ``wait=False`` too. Or
                the ``doc_id`` of an uploaded document: one still processing
                is waited for first, and with ``wait=False`` raises
                PageIndexAPIError (HTTP 409).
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
            timeout (float): Seconds to wait, the document's upload and
                processing included. Defaults to 30 minutes.
            collection (str, optional): Where a file is uploaded: a
                collection's name (any case) or ID, "Page Classify" by
                default. A name none of your collections has makes one.
                None stores the document outside any collection.
            folder_id (str, optional): The ID of the folder a file is
                uploaded to, in place of ``collection``: naming a collection
                too raises PageIndexAPIError.

        Returns:
            dict: The job: {'id', 'status', 'doc_id', 'configuration',
            'created_at', 'updated_at'}. 'status' is "pending", "running",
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
        if folder_id is not None:
            if collection not in (None, COLLECTION):
                raise PageIndexAPIError("Pass collection or folder_id, not both.")
            collection = None
        document = os.fspath(document)
        deadline = time.monotonic() + timeout
        if os.path.exists(document):
            for last in (False, True):
                job = self._send(
                    document, collection, folder_id, configuration)
                if "id" in job:
                    _warn_job_file_stored_as(
                        self.documents, document, job["doc_id"])
                    return self._done(job, deadline, timeout) if wait else job
                # The file is stored already, and its document still processing.
                try:
                    self.documents._wait_until_ready(
                        job["doc_id"], deadline - time.monotonic())
                    break
                except PageIndexAPIError as exc:
                    # It failed or was deleted meanwhile: the file is sent again.
                    if last or not (
                            exc.status_code == 404
                            or self.documents.get_document(
                                job["doc_id"]).get("status") == "failed"):
                        raise
            document = job["doc_id"]
        elif document.lower().endswith(".pdf"):
            raise FileNotFoundError(document)
        try:
            job = api.create_classify(configuration, doc_id=document)
        except PageIndexAPIError as exc:
            if not wait or exc.status_code != 409:
                raise
            self.documents._wait_until_ready(document, deadline - time.monotonic())
            job = api.create_classify(configuration, doc_id=document)
        return self._done(job, deadline, timeout) if wait else job

    def _send(self, file_path: str, collection: Optional[str],
              folder_id: Optional[str], configuration: dict) -> dict:
        def send():
            return self.documents._api.create_classify(
                configuration, file_path=file_path,
                collection_id=self._collection(collection),
                folder_id=folder_id)

        try:
            return send()
        except PageIndexAPIError as exc:
            # The collection found earlier is gone: find or make it again.
            if exc.status_code != 404 or not self._collections.pop(collection, None):
                raise
            return send()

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
        ``classify()`` returns.
        """
        return self.documents._api.get_classify(job_id=job_id)
