"""Cloud mode of the PageIndex SDK: the client of the PageIndex Cloud API."""
import os
import requests
from pathlib import Path
from typing import Optional, Dict, Any, List, Sequence, Union, Iterator
import json
import re
import time
import urllib.parse

from .chat_stream import ChatObject
from .errors import PageIndexAPIError
from .naming import sanitize_filename, validate_folder_name
from .retry import SDK_MAX_DELAY, SDK_RETRIES, cloud_session, delay

# An upload has no time limit while its file is sent: requests sends the body in one write, which a
# connect timeout would cap as a whole. Once it is sent, the answer is waited for at most 600 s.
UPLOAD_TIMEOUT = (None, 600)


def _enc(value: str) -> str:
    """URL-encode a path segment (ids may contain / ? # or spaces)."""
    return urllib.parse.quote(str(value), safe="")


def clean_key(key, name: str = "api_key") -> str:
    """The API key as a request can send it. Any other is refused here, unquoted: the
    error requests raises quotes it, and may be read by a chat model."""
    cleaned = key.strip() if isinstance(key, str) else ""
    if not re.fullmatch("[!-~]+", cleaned):
        raise PageIndexAPIError(
            f"{name} is not a PageIndex API key: one is a string without spaces, line "
            "breaks or special characters. Copy it again from "
            "https://developer.pageindex.ai/api-keys.")
    return cleaned


def _no_empty_ids(action: str, **ids: Optional[str]) -> None:
    """Refuses an empty ID: the server reads it as none given."""
    for name, value in ids.items():
        if value == "":
            raise PageIndexAPIError(
                f"Failed to {action}: {name} is empty; pass an ID, or None.")


def _error_code(response: requests.Response) -> Optional[str]:
    try:
        body = response.json()
    except ValueError:
        return None
    error = body.get("error") if isinstance(body, dict) else None
    return error.get("code") if isinstance(error, dict) else None


class CloudAPI:
    """
    Python SDK client for the PageIndex API.
    """

    def __init__(self, client):
        self._client = client
        self._session, self._pid = cloud_session(), os.getpid()

    @property
    def _http(self):
        # a forked process would read replies off the sockets its parent pooled
        if self._pid != os.getpid():
            self._session, self._pid = cloud_session(), os.getpid()
        return self._session

    @property
    def BASE_URL(self) -> str:
        return self._client.BASE_URL

    @property
    def api_key(self) -> str:
        return self._client.api_key

    def _headers(self) -> Dict[str, str]:
        return {"api_key": self.api_key}

    # ---------- DOCUMENT SUBMISSION ----------

    def submit_document(
        self,
        file_path: str,
        mode: Optional[str] = None,
        beta_headers: Optional[List[str]] = None,
        folder_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        collection_id: Optional[str] = None,
        index: bool = True,
        outline_structure: Optional[str] = None,
        tier: Optional[str] = None,
        path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Upload a PDF document for processing; the tree is built in the background,
        or not at all with ``index=False``.
        Immediately returns a document identifier (`doc_id`) for subsequent operations.

        Args:
            file_path (str): Path to the PDF file.
            mode (str, optional): None (default), the default cloud pipeline, or "flash".
            beta_headers (List[str], optional): Beta feature headers (e.g., ["block_reference"]
                to enable block-level content with bounding boxes). Defaults to None.
            folder_id (str, optional): Folder (workspace) ID to assign the document to. Defaults to None.
            metadata (dict, optional): Your own JSON-serializable tags for the document;
                returned in get_tree/get_ocr responses and list_documents entries. Defaults to None.
            collection_id (str, optional): Collection ID to store the document in, in place of a folder. Defaults to None.
            path (str, optional): With collection_id, where the document goes in the collection. Defaults to its file name.
            outline_structure (str, optional): The outline the default
                pipeline builds, "flat" (the default) or "hierarchical".
            tier (str, optional): What finds its headings: "lite",
                "standard" (the default) or "pro".

        Returns:
            dict: {'doc_id': ...} — plus 'name', the stored document name
                (a taken name gains a numeric suffix), when the server
                returns it.
        """
        if mode not in (None, "flash"):
            raise PageIndexAPIError(
                f"Failed to submit document: unknown cloud processing mode {mode!r}. "
                "Cloud supports only 'flash'."
            )
        _no_empty_ids("submit document", folder_id=folder_id, collection_id=collection_id)
        data: Dict[str, Any] = {'if_retrieval': True}
        if mode == "flash":
            # The server rejects if_retrieval alongside algorithm=flash, and
            # keeps node text for Flash trees by default.
            data = {'algorithm': 'flash'}
        if not index:
            data = {'algorithm': 'none'}
        if beta_headers is not None:
            data['beta_headers'] = json.dumps(beta_headers)
        if folder_id is not None:
            data['folder_id'] = folder_id
        if metadata is not None:
            data['metadata'] = json.dumps(metadata)
        if collection_id is not None:
            data['collection_id'] = collection_id
        if path is not None:
            data['path'] = path
        for name, value in (("outline_structure", outline_structure), ("tier", tier)):
            if value is None:
                continue
            if mode == "flash":
                raise PageIndexAPIError(
                    f"Failed to submit document: {name} names the "
                    "outline the default cloud pipeline builds; mode='flash' "
                    "builds a Flash tree instead."
                )
            data[name] = value

        with open(file_path, "rb") as f:
            response = self._http.post(
                f"{self.BASE_URL}/doc/",
                headers=self._headers(),
                files={'file': (sanitize_filename(Path(file_path).name), f)},
                data=data,
                timeout=UPLOAD_TIMEOUT
            )

        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to submit document: {response.text}",
                status_code=response.status_code)
        return response.json()

    # ---------- OCR FUNCTIONALITY ----------

    def get_ocr(self, doc_id: str, format: str = "page") -> Dict[str, Any]:
        """
        Get OCR processing status and results.

        Args:
            doc_id (str): Document ID.
            format (str): Result format. Use 'page' for page-based results, 'node' for node-based results, or 'raw' for concatenated markdown. Defaults to 'page'.

        Returns:
            dict: API response with status and, if ready, OCR results.
        """
        if format not in ["page", "node", "raw"]:
            raise ValueError("Format parameter must be 'page', 'node', or 'raw'")

        response = self._http.get(
            f"{self.BASE_URL}/doc/{_enc(doc_id)}/?type=ocr&format={format}",
            headers=self._headers(),
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to get OCR result: {response.text}",
                status_code=response.status_code)
        return response.json()

    def get_block(self, doc_id: str, block_id: str) -> Dict[str, Any]:
        """
        Get one layout block of a document by the block_id its page content
        and block-level citations carry.

        Args:
            doc_id (str): Document ID.
            block_id (str): Block ID, e.g. "p3_text_5".

        Returns:
            dict: The block as the API returns it: {'doc_id', 'page',
                'block_id', 'bbox', 'block_type', ...}. bbox is
                [x0, y0, x1, y1] in thousandths of the page's width and
                height (0-1000), origin top-left. A 404 means the
                document has no such block.
        """
        response = self._http.get(
            f"{self.BASE_URL}/doc/{_enc(doc_id)}/block/{_enc(block_id)}/",
            headers=self._headers(),
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to get block: {response.text}",
                status_code=response.status_code)
        return response.json()

    def page_image_url(self, doc_id: str, page: int) -> str:
        """Presigned URL for a rendered page image.

        Args:
            doc_id (str): Document ID.
            page (int): 1-based page number.

        Returns:
            str: A presigned URL to the page image (JPEG).
        """
        response = self._http.get(
            f"{self.BASE_URL}/doc/s3/{_enc(doc_id)}/images",
            headers=self._headers(),
            params={"start": page, "end": page},
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to get page image: {response.text}",
                status_code=response.status_code)
        for img in response.json().get("images") or []:
            if img.get("page") == page and img.get("url"):
                return img["url"]
        raise PageIndexAPIError(f"No image URL returned for page {page}.")

    def get_page_image(self, doc_id: str, page: int, box: Optional[Sequence[float]] = None) -> bytes:
        """A rendered page as JPEG bytes.

        Args:
            doc_id (str): Document ID.
            page (int): 1-based page number.
            box (sequence of 4 floats, optional): (x0, y0, x1, y1) as fractions
                of the page from its top left: only that part, drawn sharper.

        Returns:
            bytes: The JPEG.
        """
        if box is None:
            # a presigned URL: the API key stays off it
            response = self._http.get(self.page_image_url(doc_id, page), timeout=60)
        else:
            response = self._http.get(
                f"{self.BASE_URL}/doc/s3/{_enc(doc_id)}/images/region",
                headers=self._headers(),
                params={"page": page, "box": ",".join(str(v) for v in box)},
                timeout=60
            )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to get page image: {response.text}",
                status_code=response.status_code)
        return response.content

    def get_document_image(self, doc_id: str, img_id: str) -> str:
        """Presigned URL for an embedded image extracted during OCR.

        Args:
            doc_id (str): Document ID.
            img_id (str): Image ID as page content carries it,
                e.g. ``"img-7.jpeg"``.

        Returns:
            str: A presigned URL to the image.
        """
        response = self._http.get(
            f"{self.BASE_URL}/doc/{_enc(doc_id)}/image/{_enc(img_id)}/",
            headers=self._headers(),
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to get document image: {response.text}",
                status_code=response.status_code)
        url = response.json().get("url")
        if not url:
            raise PageIndexAPIError(f"No image URL returned for {img_id!r}.")
        return url

    # ---------- TREE GENERATION ----------

    def get_tree(self, doc_id: str, node_summary: bool = False,
                 include_text: bool = True) -> Dict[str, Any]:
        """
        Get tree generation status and results.

        Args:
            doc_id (str): Document ID.
            node_summary (bool): Include node summaries (default False).

        Returns:
            dict: API response with status and, if ready, tree structure.
        """
        response = self._http.get(
            f"{self.BASE_URL}/doc/{_enc(doc_id)}/?type=tree&summary={node_summary}"
            f"&include_text={str(include_text).lower()}",
            headers=self._headers(),
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to get tree result: {response.text}",
                status_code=response.status_code)
        return response.json()

    def get_outline(self, doc_id: str, format: str = "json") -> Dict[str, Any]:
        """
        Get a document's outline.

        Args:
            format (str): "json" for the headings as a list, "text" for
                lines of text.

        Returns:
            dict: API response with 'index_status', 'outline_structure'
            ("flat", "hierarchical" or None) and, as 'result', {'pages',
            'outline'}.
        """
        response = self._http.get(
            f"{self.BASE_URL}/doc/{_enc(doc_id)}/?type=outline"
            + ("" if format == "json" else f"&format={_enc(format)}"),
            headers=self._headers(),
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to get outline: {response.text}",
                status_code=response.status_code)
        return response.json()

    def build_outline(self, doc_id: str,
                      outline_structure: Optional[str] = None,
                      tier: Optional[str] = None) -> Dict[str, Any]:
        """
        Build the outline of a document stored without one, or, with
        ``outline_structure`` ("flat" or "hierarchical") or ``tier`` ("lite",
        "standard" or "pro"), build that outline unless the document has it.

        Returns:
            dict: {'doc_id', 'index_status'}.
        """
        named = {name: value for name, value in
                 (("outline_structure", outline_structure), ("tier", tier))
                 if value is not None}
        response = self._http.post(
            f"{self.BASE_URL}/doc/{_enc(doc_id)}/index",
            headers=self._headers(),
            json=named or None,
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to build index: {response.text}",
                status_code=response.status_code)
        return response.json()

    # ---------- RETRIEVAL ----------

    def submit_query(self, doc_id: str, query: str, thinking: bool = False) -> Dict[str, Any]:
        """
        Submit a retrieval query for a specific PageIndex document.

        Args:
            doc_id (str): Document ID.
            query (str): User question or information need.
            thinking (bool, optional): If true, enables deeper retrieval. Default is False.

        Returns:
            dict: {'retrieval_id': ...}
        """
        payload = {
            "doc_id": doc_id,
            "query": query,
            "thinking": thinking
        }
        response = self._http.post(
            f"{self.BASE_URL}/retrieval/",
            headers=self._headers(),
            json=payload,
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to submit retrieval: {response.text}",
                status_code=response.status_code)
        return response.json()

    def get_retrieval(self, retrieval_id: str) -> Dict[str, Any]:
        """
        Get retrieval status and results.

        Args:
            retrieval_id (str): Retrieval ID.

        Returns:
            dict: Retrieval status and results.
        """
        response = self._http.get(
            f"{self.BASE_URL}/retrieval/{_enc(retrieval_id)}/",
            headers=self._headers(),
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to get retrieval result: {response.text}",
                status_code=response.status_code)
        return response.json()

    # ---------- CHAT COMPLETIONS ----------

    def chat_completions(
        self,
        messages: List[Dict[str, str]],
        stream: bool = False,
        doc_id: Optional[Union[str, List[str]]] = None,
        temperature: Optional[float] = None,
        stream_metadata: bool = False,
        enable_citations: bool = False,
        extra_body: Optional[Dict[str, Any]] = None,
        folder_id: Optional[str] = None,
    ) -> Union[ChatObject, Iterator[str], Iterator[ChatObject]]:
        """
        PageIndex Chat Completions. Optionally targeted at specific PageIndex documents.

        Args:
            messages (List[Dict[str, str]]): Conversation messages with 'role' and 'content' keys.
            stream (bool, optional): Enable streaming responses. Default is False.
            doc_id (Optional[Union[str, List[str]]], optional): Document ID(s) the conversation targets, in its prompt only: the chat's tools reach every document the api_key can. Can be a single ID or a list of IDs.
            temperature (Optional[float], optional): Sampling temperature. Default is None (uses API default).
            stream_metadata (bool, optional): If True and stream=True, return raw chunks with metadata instead of just text. Default is False.
            enable_citations (bool, optional): Enable citation instructions in responses. Default is False.
            extra_body (Optional[Dict[str, Any]], optional): Extra request fields, merged into the payload last.
            folder_id (Optional[str], optional): Folder ID to steer discovery toward one folder; "root" means the whole library.

        Returns:
            Union[ChatObject, Iterator[str], Iterator[ChatObject]]:
                - If stream=False: Complete response dictionary
                - If stream=True and stream_metadata=False: Iterator of text content chunks
                - If stream=True and stream_metadata=True: Iterator of raw response chunks with metadata
            Each ChatObject is the response dict, which also reads by
            attribute as the openai SDK's ChatCompletion / ChatCompletionChunk.
        """
        payload = {
            "messages": messages,
            "stream": stream
        }

        if doc_id is not None:
            payload["doc_id"] = doc_id

        if folder_id:
            payload["folder_id"] = folder_id

        if temperature is not None:
            payload["temperature"] = temperature

        if enable_citations:
            payload["enable_citations"] = enable_citations

        payload.update(extra_body or {})

        response = self._http.post(
            f"{self.BASE_URL}/chat/completions/",
            headers=self._headers(),
            json=payload,
            stream=stream,
            timeout=120 if stream else 600
        )

        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to get chat completion: {response.text}",
                status_code=response.status_code)

        if stream:
            if stream_metadata:
                return self._stream_chat_response_raw(response)
            else:
                from .local_chat import _text_only
                return _text_only(self._stream_chat_response_raw(response))
        else:
            from .local_chat import _ChatCompletion
            body = response.json()
            # a body that isn't an object keeps reaching chat()'s own check
            return _ChatCompletion(body) if isinstance(body, dict) else body

    def _stream_chat_response_raw(self, response: requests.Response) -> Iterator[ChatObject]:
        """Streaming chat completion with full metadata, including citation events."""
        from .local_chat import _ChatCompletionChunk
        try:
            for line in response.iter_lines():
                if line:
                    line = line.decode('utf-8')
                    if line.startswith('data: '):
                        data = line[6:]
                        if data == '[DONE]':
                            break

                        try:
                            chunk = json.loads(data)
                            if chunk.get("error"):
                                raise PageIndexAPIError(
                                    "Chat completion failed mid-stream: "
                                    f"{chunk['error']}")
                            yield _ChatCompletionChunk(chunk)
                        except json.JSONDecodeError:
                            continue
        finally:
            response.close()

    # ---------- DOCUMENT MANAGEMENT ----------

    def get_document(self, doc_id: str) -> Dict[str, Any]:
        """
        Get document metadata.

        Args:
            doc_id (str): Document ID.

        Returns:
            dict: Document metadata containing:
                - id (str): Document ID
                - name (str): Document name
                - description (str): Document description
                - status (str): Processing status (e.g., "queued", "processing", "completed", "failed")
                - createdAt (str): Creation timestamp in ISO format
                - pageNum (int): Number of pages in the document
                - folderId (str | None): Containing folder ID
                - metadata (dict | None): Your own tags from submit_document
        """
        response = self._http.get(
            f"{self.BASE_URL}/doc/{_enc(doc_id)}/metadata/",
            headers=self._headers(),
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to get document metadata: {response.text}",
                status_code=response.status_code)
        return response.json()

    def set_document_metadata(self, doc_id: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Replace a document's metadata (your own tags) with `metadata`.

        Args:
            doc_id (str): Document ID.
            metadata (dict): The whole of the new metadata; {} clears it.

        Returns:
            dict: {"doc_id": ..., "metadata": ...}
        """
        response = self._http.put(
            f"{self.BASE_URL}/doc/{_enc(doc_id)}/metadata/",
            headers=self._headers(),
            json=metadata,
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to update document metadata: {response.text}",
                status_code=response.status_code)
        return response.json()

    def update_document(self, doc_id: str, metadata: Optional[Dict[str, Any]] = None,
                        folder_id: Optional[str] = None, collection_id: Optional[str] = None,
                        path: Optional[str] = None) -> Dict[str, Any]:
        """
        Move a document, and change its metadata in the same request.

        Args:
            doc_id (str): Document ID.
            metadata (dict, optional): Keys to set; None removes one.
            folder_id (str, optional): The folder to move it to; "root" for none.
            collection_id (str, optional): The collection to move it to.
            path (str, optional): With collection_id, its path there, or a folder of it ending in "/".

        Returns:
            dict: {"doc_id", "metadata", "folderId", "collectionId", "path"}, as it now stands.
        """
        _no_empty_ids("update document", folder_id=folder_id, collection_id=collection_id)
        changes = {"metadata": metadata, "folder_id": folder_id,
                   "collection_id": collection_id, "path": path}
        response = self._http.patch(
            f"{self.BASE_URL}/doc/{_enc(doc_id)}/",
            headers=self._headers(),
            json={key: value for key, value in changes.items() if value is not None},
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to update document: {response.text}",
                status_code=response.status_code)
        changed = response.json()
        return {"doc_id": changed["doc_id"], "metadata": changed["metadata"],
                "folderId": changed["folder_id"], "collectionId": changed["collection_id"],
                "path": changed["path"]}

    def delete_document(self, doc_id: str) -> Dict[str, Any]:
        """
        Delete a PageIndex document and all its associated data.

        Args:
            doc_id (str): Document ID.

        Returns:
            dict: API response.
        """
        response = self._http.delete(
            f"{self.BASE_URL}/doc/{_enc(doc_id)}/",
            headers=self._headers(),
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to delete document: {response.text}",
                status_code=response.status_code)
        return response.json() if response.content else {}

    def list_documents(self, limit: int = 50, offset: int = 0, folder_id: Optional[str] = None, name: Optional[str] = None, recursive: bool = False, collection_id: Optional[str] = None, metadata_filter: Optional[Dict[str, Any]] = None, path: Optional[str] = None) -> Dict[str, Any]:
        """
        List all documents for the authenticated user with pagination.

        Args:
            limit (int, optional): Maximum number of documents to return (1-10000). Defaults to 50.
            offset (int, optional): Number of documents to skip. Defaults to 0.
            folder_id (str, optional): Filter by folder (workspace) ID. If provided, only documents
                in the specified folder are returned. Defaults to None (all documents).
            recursive (bool, optional): Also return documents in descendant folders of folder_id or path.
                Defaults to False (direct contents only).
            collection_id (str, optional): Return one collection's documents. Defaults to None.
            metadata_filter (dict, optional): Return only the documents whose metadata meets it. Defaults to None.
            path (str, optional): With collection_id, return the document at this path in the collection,
                or those of the folder at it. Defaults to None.

        Returns:
            dict: API response containing:
                - documents (List[Dict]): List of document metadata objects (each includes folderId)
                - total (int): Total number of documents
                - limit (int): Applied limit
                - offset (int): Applied offset
        """
        if limit < 1 or limit > 10000:
            raise ValueError("limit must be between 1 and 10000")
        if offset < 0:
            raise ValueError("offset must be non-negative")
        _no_empty_ids("list documents", folder_id=folder_id, collection_id=collection_id)

        params: Dict[str, Any] = {"limit": limit, "offset": offset}
        if folder_id is not None:
            params["folder_id"] = folder_id
        if name is not None:
            params["name"] = name
        if recursive:
            params["recursive"] = recursive
        if collection_id is not None:
            params["collection_id"] = collection_id
        if metadata_filter is not None:
            params["metadata_filter"] = json.dumps(metadata_filter)
        if path is not None:
            params["path"] = path

        response = self._http.get(
            f"{self.BASE_URL}/docs/",
            headers=self._headers(),
            params=params,
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to list documents: {response.text}",
                status_code=response.status_code)
        return response.json()

    # ---------- FOLDER MANAGEMENT ----------

    def create_folder(
        self,
        name: str,
        description: Optional[str] = None,
        parent_folder_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Create a new folder (workspace).

        Args:
            name (str): Folder name.
            description (str, optional): Folder description. Defaults to None.
            parent_folder_id (str, optional): Parent folder ID for nesting. Defaults to None (root level).

        Returns:
            dict: Created folder metadata containing:
                - folder (dict): Folder info with id, name, description, parent_folder_id,
                    created_at, file_count, children_count
        """
        try:
            validate_folder_name(name)
        except ValueError as exc:
            raise PageIndexAPIError(str(exc)) from exc
        payload = {"name": name}
        if description is not None:
            payload["description"] = description
        if parent_folder_id is not None:
            payload["parent_folder_id"] = parent_folder_id

        response = self._http.post(
            f"{self.BASE_URL}/folder/",
            headers=self._headers(),
            json=payload,
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to create folder: {response.text}",
                status_code=response.status_code)
        return response.json()

    def _changed(self, what: str, url: str, changes: Dict[str, Any]) -> Dict[str, Any]:
        response = self._http.patch(
            f"{self.BASE_URL}{url}",
            headers=self._headers(),
            json={key: value for key, value in changes.items() if value is not None},
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to update {what}: {response.text}",
                status_code=response.status_code)
        return response.json()

    def update_folder(self, folder_id: str, name: Optional[str] = None,
                      description: Optional[str] = None,
                      parent_folder_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Rename a folder, move it to another, or change its description.

        Args:
            folder_id (str): Folder ID.
            name (str, optional): Its new name.
            description (str, optional): Its new description.
            parent_folder_id (str, optional): The folder to move it to; "root" for none.

        Returns:
            dict: {"folder": {"id", "name", "description", "parent_folder_id"}}, as it now stands.
        """
        _no_empty_ids("update folder", folder_id=folder_id, parent_folder_id=parent_folder_id)
        return self._changed("folder", f"/folder/{_enc(folder_id)}/", {
            "name": name, "description": description, "parent_folder_id": parent_folder_id})

    def move_collection_folder(self, collection_id: str, path: str,
                               new_path: str) -> Dict[str, Any]:
        """
        Rename or move a folder of a collection, with every document in it.

        Returns:
            dict: {"collection_id", "path", "document_count"}, its new path and the documents in it.
        """
        _no_empty_ids("update folder", collection_id=collection_id)
        return self._changed("folder", f"/collection/{_enc(collection_id)}/folders/", {
            "path": path, "new_path": new_path})

    def list_folders(self, parent_folder_id: Optional[str] = None) -> Dict[str, Any]:
        """
        List folders.

        Args:
            parent_folder_id (str, optional): Use "root" for root-level folders only,
                a folder ID for subfolders, or omit for all folders.

        Returns:
            dict: API response containing:
                - folders (List[Dict]): List of folder metadata objects
                - total (int): Total number of folders
        """
        params = {}
        if parent_folder_id is not None:
            params["parent_folder_id"] = parent_folder_id

        response = self._http.get(
            f"{self.BASE_URL}/folders/",
            headers=self._headers(),
            params=params,
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to list folders: {response.text}",
                status_code=response.status_code)
        return response.json()

    def list_collection_folders(self, collection_id: str) -> Dict[str, Any]:
        """
        List a collection's folders, every one at any depth.

        Returns:
            dict: {"folders": [{"path", "document_count"}], "total"}
        """
        _no_empty_ids("list folders", collection_id=collection_id)
        response = self._http.get(
            f"{self.BASE_URL}/collection/{_enc(collection_id)}/folders/",
            headers=self._headers(),
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to list folders: {response.text}",
                status_code=response.status_code)
        folders = response.json()["folders"]
        return {"folders": folders, "total": len(folders)}

    def _delete_counted(self, what: str, url: str, counted: Sequence[str]) -> Dict[str, Any]:
        # A server error part-way leaves part deleted, and the server asks for the
        # DELETE again: it is sent again here, its counts added up over the tries.
        done = dict.fromkeys(counted, 0)
        with cloud_session(server_errors=False) as http:
            attempt = 0
            while True:
                response = http.delete(url, headers=self._headers(), timeout=600)
                try:
                    body = response.json()
                except ValueError:
                    body = {}
                counts = body if response.status_code == 200 else body.get("detail")
                if isinstance(counts, dict):
                    for key in counted:
                        done[key] += counts.get(key) or 0
                if response.status_code < 500 or attempt == SDK_RETRIES:
                    break
                time.sleep(delay(attempt, response.headers, SDK_MAX_DELAY))
                attempt += 1
        if response.status_code != 200:
            over = f" Over {attempt + 1} tries: {done}." if attempt else ""
            raise PageIndexAPIError(
                f"Failed to delete {what}: {response.text}{over}",
                status_code=response.status_code)
        return {**body, **done}

    def delete_folder(self, folder_id: str) -> Dict[str, Any]:
        """
        Delete a folder, with every document and subfolder in it.

        Args:
            folder_id (str): Folder ID.

        Returns:
            dict: {"folder_id": ..., "deleted": True, "deleted_documents": ...,
                "deleted_folders": ..., "surviving_folders": ...}
        """
        return self._delete_counted(
            "folder", f"{self.BASE_URL}/folder/{_enc(folder_id)}/",
            ("deleted_documents", "deleted_folders"))

    # ---------- COLLECTION MANAGEMENT ----------

    def create_collection(self, name: str, description: Optional[str] = None,
                          fields: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Create a new, empty collection. When its fields are refused, it is
        deleted again.

        Args:
            name (str): Collection name, unique among your collections.
            description (str, optional): Collection description. Defaults to None.
            fields (dict, optional): Its metadata fields, as
                create_metadata_schema() takes them.

        Returns:
            dict: {"collection": {"id", "name", "description"}}
        """
        payload = {"name": name}
        if description is not None:
            payload["description"] = description

        response = self._http.post(
            f"{self.BASE_URL}/collection/",
            headers=self._headers(),
            json=payload,
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to create collection: {response.text}",
                status_code=response.status_code)
        created = response.json()
        if fields is not None:
            collection_id = created["collection"]["id"]
            try:
                self.create_metadata_schema(fields=fields, collection_id=collection_id)
            except Exception:
                self.delete_collection(collection_id)
                raise
        return created

    def update_collection(self, collection_id: str, name: Optional[str] = None,
                          description: Optional[str] = None) -> Dict[str, Any]:
        """
        Rename a collection, or change its description.

        Returns:
            dict: {"collection": {"id", "name", "description"}}, as it now stands.
        """
        _no_empty_ids("update collection", collection_id=collection_id)
        return self._changed("collection", f"/collection/{_enc(collection_id)}/", {
            "name": name, "description": description})

    def list_collections(self) -> Dict[str, Any]:
        """
        List collections, newest first.

        Returns:
            dict: API response containing:
                - collections (List[Dict]): Each with id, name, description,
                    metadata_schema, created_at, document_count
                - total (int): Total number of collections
        """
        response = self._http.get(
            f"{self.BASE_URL}/collections/",
            headers=self._headers(),
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to list collections: {response.text}",
                status_code=response.status_code)
        return response.json()

    def delete_collection(self, collection_id: str) -> Dict[str, Any]:
        """
        Delete a collection and every document in it.

        Args:
            collection_id (str): Collection ID.

        Returns:
            dict: {"collection_id": ..., "deleted": True, "deleted_documents": ...}
        """
        return self._delete_counted(
            "collection", f"{self.BASE_URL}/collection/{_enc(collection_id)}/",
            ("deleted_documents",))

    # ---------- METADATA SCHEMAS ----------

    def _schema_url(self, folder_id: Optional[str], collection_id: Optional[str]) -> str:
        if folder_id is not None and collection_id is None:
            owner = f"folder/{_enc(folder_id)}"
        elif collection_id is not None and folder_id is None:
            owner = f"collection/{_enc(collection_id)}"
        else:
            raise PageIndexAPIError(
                "A metadata schema belongs to a folder or to a collection: "
                "pass exactly one of folder_id and collection_id.")
        return f"{self.BASE_URL}/{owner}/metadata/schema/"

    def create_metadata_schema(
        self,
        folder_id: Optional[str] = None,
        fields: Optional[Dict[str, Any]] = None,
        collection_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Declare the metadata fields of a top-level folder (workspace) or of a collection.

        Args:
            folder_id (str, optional): Top-level folder ID, or "root" for the account-level
                schema used where a top-level folder declares none.
            fields (dict): Field name to spec, e.g.
                {"year": {"type": "number", "description": "Fiscal year"}};
                type is "string", "number" or "boolean".
            collection_id (str, optional): Collection ID, in place of folder_id.

        Returns:
            dict: Created schema containing:
                - folder_id (str) or collection_id (str): The ID passed
                - schema (dict): {"fields": ...} as stored
        """
        if fields is None:
            raise PageIndexAPIError(
                "Failed to create metadata schema: fields is required.")
        response = self._http.put(
            self._schema_url(folder_id, collection_id),
            headers=self._headers(),
            json={"fields": fields},
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to create metadata schema: {response.text}",
                status_code=response.status_code)
        return response.json()

    def get_metadata_schema(
        self,
        folder_id: Optional[str] = None,
        collection_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Get the metadata fields that apply to a folder's or a collection's documents.

        Args:
            folder_id (str, optional): Any folder ID, or "root" for the account-level
                schema.
            collection_id (str, optional): Collection ID, in place of folder_id.

        Returns:
            dict: Effective schema containing:
                - folder_id (str) or collection_id (str): The ID passed
                - workspace_id (str): The folder's top-level folder, or
                  "root" (folders only)
                - inherited (bool): True when the schema comes from a
                  parent folder or the account (folders only)
                - schema (dict | None): {"fields": ...}, or None when no
                  schema is declared
        """
        response = self._http.get(
            self._schema_url(folder_id, collection_id),
            headers=self._headers(),
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to get metadata schema: {response.text}",
                status_code=response.status_code)
        return response.json()

    def delete_metadata_schema(
        self,
        folder_id: Optional[str] = None,
        collection_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Delete the metadata fields declared on a top-level folder
        (workspace), on the account with folder_id "root", or on a
        collection. Documents keep their metadata.

        Args:
            folder_id (str, optional): Top-level folder ID, or "root".
            collection_id (str, optional): Collection ID, in place of folder_id.

        Returns:
            dict: {"folder_id" or "collection_id": ..., "deleted": True}
        """
        response = self._http.delete(
            self._schema_url(folder_id, collection_id),
            headers=self._headers(),
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to delete metadata schema: {response.text}",
                status_code=response.status_code)
        return response.json()

    # ---------- SEARCH ----------

    def search_pages(
        self,
        doc_id: str,
        questions: List[str],
        top_k: Optional[int] = None,
        include_text: bool = False,
        start_page: Optional[int] = None,
        end_page: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Judge each page of a document on how likely it helps answer each question.

        Returns:
            dict: {"id", "doc_id", "results": [{"question", "pages", "more_pages"}],
                "failed_pages", "usage", "seconds"}
        """
        payload = {"questions": questions, "top_k": top_k, "include_text": include_text,
                   "start_page": start_page, "end_page": end_page}
        response = self._http.post(
            f"{self.BASE_URL}/doc/{_enc(doc_id)}/page-search/",
            headers=self._headers(),
            json={k: v for k, v in payload.items() if v is not None},
            timeout=300
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to search pages: {response.text}",
                status_code=response.status_code, code=_error_code(response))
        return response.json()

    def search_documents(
        self,
        questions: List[str],
        document_ids: Optional[List[str]] = None,
        collection_id: Optional[str] = None,
        folder_id: Optional[str] = None,
        recursive: Optional[bool] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = None,
        path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Judge each document in scope on how likely it holds what answers each question.
        The sub-folders of path are searched too unless recursive is False, those of
        folder_id only when it is True.

        Returns:
            dict: {"id", "results": [{"question", "documents", "more_documents"}],
                "failed_documents", "processing_documents", "usage", "seconds"}
        """
        _no_empty_ids("search documents", collection_id=collection_id, folder_id=folder_id)
        payload = {"questions": questions, "document_ids": document_ids,
                   "collection_id": collection_id, "folder_id": folder_id,
                   "recursive": recursive, "metadata_filter": metadata_filter, "top_k": top_k,
                   "path": path}
        response = self._http.post(
            f"{self.BASE_URL}/docs/search/",
            headers=self._headers(),
            json={k: v for k, v in payload.items() if v is not None},
            timeout=300
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to search documents: {response.text}",
                status_code=response.status_code)
        return response.json()

    def score(self, kind: str, body: bytes) -> Dict[str, Any]:
        """The score of each page or document in ``body``, for each question in it.
        ``kind``: "page" or "document"."""
        # A client checks its api_key when it is made, but the environment's only here:
        # one that never searches must work with any.
        key = clean_key(self.api_key, "PAGEINDEX_API_KEY")
        response = self._http.post(
            f"{self.BASE_URL}/{kind}-search/",
            headers={"api_key": key, "Content-Type": "application/json"},
            data=body,
            timeout=UPLOAD_TIMEOUT
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to search {kind}s: {response.text}",
                status_code=response.status_code)
        return response.json()

    # ---------- EXTRACT ----------

    def _start_job(self, kind: str, configuration: Dict[str, Any],
                   doc_id: Optional[str], file_path: Optional[str],
                   persist_results: bool) -> Dict[str, Any]:
        """Starts a job on doc_id, or on the PDF at file_path, sent with it."""
        data: Dict[str, Any] = {"configuration": json.dumps(configuration)}
        if persist_results:
            data["persist_results"] = "true"
        if file_path is None:
            data["doc_id"] = doc_id
            response = self._http.post(
                f"{self.BASE_URL}/{kind}/",
                headers=self._headers(),
                data=data,
                timeout=60
            )
        else:
            with open(file_path, "rb") as f:
                response = self._http.post(
                    f"{self.BASE_URL}/{kind}/",
                    headers=self._headers(),
                    files={"file": (sanitize_filename(Path(file_path).name), f)},
                    data=data,
                    timeout=UPLOAD_TIMEOUT
                )
        if response.status_code != 202:
            raise PageIndexAPIError(
                f"Failed to start {kind} job: {response.text}",
                status_code=response.status_code)
        return response.json()

    def _delete_job(self, kind: str, job_id: str) -> Dict[str, Any]:
        response = self._http.delete(
            f"{self.BASE_URL}/{kind}/{_enc(job_id)}/",
            headers=self._headers(),
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to delete {kind} job: {response.text}",
                status_code=response.status_code)
        return response.json()

    def create_extract(
        self,
        configuration: Dict[str, Any],
        doc_id: Optional[str] = None,
        file_path: Optional[str] = None,
        persist_results: bool = False,
    ) -> Dict[str, Any]:
        """
        Start an extract job on an uploaded document, or on a PDF sent with
        it, read for the job only and deleted 48 hours after it ends. The job
        is kept 7 days, or until deleted with persist_results.

        Args:
            configuration (dict): {"data_schema", "tier", "cite_sources",
                "confidence_scores", "target_pages", "system_prompt"}.
            doc_id (str, optional): Document ID.
            file_path (str, optional): A PDF's path, in place of doc_id.
            persist_results (bool): Keep the job until it is deleted.

        Returns:
            dict: The job, pending: {"id", "status", "doc_id", "configuration",
                "persist_results", "created_at", "updated_at"}
        """
        return self._start_job("extract", configuration, doc_id, file_path,
                               persist_results)

    def get_extract(self, job_id: str) -> Dict[str, Any]:
        """
        Get an extract job, with its result once completed.

        Returns:
            dict: {"id", "status", "doc_id", "configuration", "created_at",
                "updated_at"}; completed: "extract_result", "extract_metadata"
                and "usage" too; failed: "error_message" too.
        """
        response = self._http.get(
            f"{self.BASE_URL}/extract/{_enc(job_id)}/",
            headers=self._headers(),
            timeout=60
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to get extract job: {response.text}",
                status_code=response.status_code)
        return response.json()

    def list_extracts(self, limit: int = 20, after: Optional[str] = None) -> Dict[str, Any]:
        """
        List extract jobs, newest first, without their results.

        Returns:
            dict: {"jobs": [...], "next": the id to pass as after, or None}
        """
        params: Dict[str, Any] = {"limit": limit}
        if after is not None:
            params["after"] = after
        response = self._http.get(
            f"{self.BASE_URL}/extracts/",
            headers=self._headers(),
            params=params,
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to list extract jobs: {response.text}",
                status_code=response.status_code)
        return response.json()

    def cancel_extract(self, job_id: str) -> Dict[str, Any]:
        """
        Stop an extract job that is pending or running.

        Returns:
            dict: The job, cancelled.
        """
        response = self._http.post(
            f"{self.BASE_URL}/extract/{_enc(job_id)}/cancel/",
            headers=self._headers(),
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to cancel extract job: {response.text}",
                status_code=response.status_code)
        return response.json()

    def delete_extract(self, job_id: str) -> Dict[str, Any]:
        """
        Delete an extract job and its result.

        Returns:
            dict: {"id": ..., "deleted": True}
        """
        response = self._http.delete(
            f"{self.BASE_URL}/extract/{_enc(job_id)}/",
            headers=self._headers(),
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to delete extract job: {response.text}",
                status_code=response.status_code)
        return response.json()

    # ---------- OUTLINE JOBS ----------

    def create_outline_job(
        self,
        file_path: Optional[str] = None,
        outline_structure: Optional[str] = None,
        tier: Optional[str] = None,
        cache: bool = True,
        persist_results: bool = False,
        doc_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Start an outline job on a PDF, kept until 48 hours after the job ends,
        or on an uploaded document (doc_id); the job is kept 7 days, or until
        deleted with persist_results.

        Returns:
            dict: The job: {"id", "status", "doc_id", "outline_structure",
                "tier", "persist_results", "created_at", "updated_at"},
                pending, or completed with the outline of the same PDF or
                document made within 7 days.
        """
        data: Dict[str, Any] = {name: value for name, value in
                                (("outline_structure", outline_structure), ("tier", tier))
                                if value is not None}
        if not cache:
            data["cache"] = "false"
        if persist_results:
            data["persist_results"] = "true"
        if file_path is None:
            data["doc_id"] = doc_id
            response = self._http.post(
                f"{self.BASE_URL}/outline/",
                headers=self._headers(),
                data=data,
                timeout=60
            )
        else:
            with open(file_path, "rb") as f:
                response = self._http.post(
                    f"{self.BASE_URL}/outline/",
                    headers=self._headers(),
                    files={'file': (sanitize_filename(Path(file_path).name), f)},
                    data=data,
                    timeout=UPLOAD_TIMEOUT
                )
        if response.status_code != 202:
            raise PageIndexAPIError(
                f"Failed to start outline job: {response.text}",
                status_code=response.status_code)
        return response.json()

    def get_outline_job(self, job_id: str, format: str = "json") -> Dict[str, Any]:
        """
        Get an outline job, with its outline once completed.

        Returns:
            dict: The job; completed: "result" ({"pages", "outline"}) and
                "usage" too; failed: "error_message" too.
        """
        response = self._http.get(
            f"{self.BASE_URL}/outline/{_enc(job_id)}/"
            + ("" if format == "json" else f"?format={_enc(format)}"),
            headers=self._headers(),
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to get outline job: {response.text}",
                status_code=response.status_code)
        return response.json()

    def delete_outline_job(self, job_id: str) -> Dict[str, Any]:
        """
        Delete an outline job that has ended, its outline and its PDF.

        Returns:
            dict: {"id": ..., "deleted": True}
        """
        response = self._http.delete(
            f"{self.BASE_URL}/outline/{_enc(job_id)}/",
            headers=self._headers(),
            timeout=30
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to delete outline job: {response.text}",
                status_code=response.status_code)
        return response.json()

    # ---------- CLASSIFY ----------

    def create_classify(
        self,
        configuration: Dict[str, Any],
        doc_id: Optional[str] = None,
        file_path: Optional[str] = None,
        persist_results: bool = False,
    ) -> Dict[str, Any]:
        """
        Start a classify job on an uploaded document, or on a PDF sent with
        it, read for the job only and deleted 48 hours after it ends. The job
        is kept 7 days, or until deleted with persist_results.

        Args:
            configuration (dict): {"types": [{"name", "description"}],
                "granularity", "target_pages"}.
            doc_id (str, optional): Document ID.
            file_path (str, optional): A PDF's path, in place of doc_id.
            persist_results (bool): Keep the job until it is deleted.

        Returns:
            dict: The job, pending: {"id", "status", "doc_id", "configuration",
                "persist_results", "created_at", "updated_at"}; "doc_id" is
                None for a PDF sent.
        """
        return self._start_job("classify", configuration, doc_id, file_path,
                               persist_results)

    def get_classify(self, job_id: str) -> Dict[str, Any]:
        """
        Get a classify job, with its result once completed.

        Returns:
            dict: {"id", "status", "doc_id", "configuration", "created_at",
                "updated_at"}; completed: "type" and "confidence" (document)
                or "pages" (page), "failed_pages" and "usage" too; failed:
                "error_message" too.
        """
        response = self._http.get(
            f"{self.BASE_URL}/classify/{_enc(job_id)}/",
            headers=self._headers(),
            timeout=60
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to get classify job: {response.text}",
                status_code=response.status_code)
        return response.json()

    def delete_classify(self, job_id: str) -> Dict[str, Any]:
        """
        Delete a classify job that has ended, its result and a PDF sent with
        it.

        Returns:
            dict: {"id": ..., "deleted": True}
        """
        return self._delete_job("classify", job_id)

    # ---------- SPLIT ----------

    def create_split(
        self,
        configuration: Dict[str, Any],
        doc_id: Optional[str] = None,
        file_path: Optional[str] = None,
        persist_results: bool = False,
    ) -> Dict[str, Any]:
        """
        Start a split job on an uploaded document, or on a PDF sent with it,
        read for the job only and deleted 48 hours after it ends. The job is
        kept 7 days, or until deleted with persist_results.

        Args:
            configuration (dict): {"types": [{"name", "description",
                "identifier_key"}], "rules"}.
            doc_id (str, optional): Document ID.
            file_path (str, optional): A PDF's path, in place of doc_id.
            persist_results (bool): Keep the job until it is deleted.

        Returns:
            dict: The job, pending: {"id", "status", "doc_id", "configuration",
                "persist_results", "created_at", "updated_at"}; "doc_id" is
                None for a PDF sent.
        """
        return self._start_job("split", configuration, doc_id, file_path,
                               persist_results)

    def get_split(self, job_id: str) -> Dict[str, Any]:
        """
        Get a split job, with its result once completed.

        Returns:
            dict: {"id", "status", "doc_id", "configuration", "created_at",
                "updated_at"}; completed: "documents" and "usage" too;
                failed: "error_message" too.
        """
        response = self._http.get(
            f"{self.BASE_URL}/split/{_enc(job_id)}/",
            headers=self._headers(),
            timeout=60
        )
        if response.status_code != 200:
            raise PageIndexAPIError(
                f"Failed to get split job: {response.text}",
                status_code=response.status_code)
        return response.json()

    def delete_split(self, job_id: str) -> Dict[str, Any]:
        """
        Delete a split job that has ended, its result and a PDF sent with it.

        Returns:
            dict: {"id": ..., "deleted": True}
        """
        return self._delete_job("split", job_id)
