"""Lock RBI Master Directions into a pinned manifest and verify the raw PDF cache."""

import csv
import hashlib
import io
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date, datetime
from html.parser import HTMLParser
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal
from urllib.error import HTTPError
from urllib.request import Request, urlopen

PAGE_URL = "https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id={page_id}"
LICENSE = "RBI public document; unmodified copy in data/raw; © Reserve Bank of India"
# RBI's site may refuse urllib's default "Python-urllib/3.x" agent, so we send a browser's.
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0 Safari/537.36"
)

_FIELDS = [
    "document_id",
    "title",
    "citation_url",
    "pdf_url",
    "sha256",
    "bytes",
    "retrieved_on",
    "updated_as_on",
    "license",
]
_PAGE_ID = re.compile(r"[1-9][0-9]*")
_PDF_URL = re.compile(r"https://rbidocs\.rbi\.org\.in/rdocs/[^\s\"'<>]+\.pdf", re.IGNORECASE)
# The date RBI appends to an amended direction's title: "... (Updated as on October 19, 2026)".
_UPDATED_SUFFIX = re.compile(r"\s*\(\s*updated\s+as\s+on\s+([^()]*?)\s*\)\s*$", re.IGNORECASE)
_RBI_DATE_FORMATS = ("%B %d, %Y", "%b %d, %Y")
_TRANSIENT_HTTP_STATUS = {429, 500, 502, 503, 504}


class CorpusError(RuntimeError):
    """The sources, manifest or a corpus file could not be locked, verified or downloaded."""


@dataclass(frozen=True)
class Document:
    """One manifest row: a direction's citation, its pinned PDF and when it was fetched."""

    document_id: str
    title: str
    citation_url: str
    pdf_url: str
    sha256: str
    bytes: int
    retrieved_on: date
    updated_as_on: date | None
    license: str


@dataclass(frozen=True)
class DirectionPage:
    """What one Master Direction web page says about its main PDF."""

    pdf_url: str
    title: str
    updated_as_on: date | None


# --- fetching -------------------------------------------------------------------------------


def _read_url(request: Request, timeout: float) -> bytes:
    with urlopen(request, timeout=timeout) as response:
        return response.read()


def _is_transient(error: OSError | HTTPException) -> bool:
    if isinstance(error, HTTPError):
        return error.code in _TRANSIENT_HTTP_STATUS
    return True  # timeouts, refused or reset connections, truncated responses


class PoliteFetcher:
    """GET a URL -> its body, at most one request per `delay` seconds, retrying transient errors.

    A transient error (network failure, timeout, HTTP 429 or 5xx) is retried `retries` times,
    waiting `backoff`, then twice that, and so on. Any other HTTP error is raised at once.
    """

    def __init__(
        self,
        *,
        delay: float = 1.5,
        retries: int = 3,
        backoff: float = 2.0,
        timeout: float = 30.0,
        get: Callable[[Request, float], bytes] = _read_url,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._delay = delay
        self._retries = retries
        self._backoff = backoff
        self._timeout = timeout
        self._get = get
        self._sleep = sleep
        self._clock = clock
        self._last_request_end: float | None = None

    def __call__(self, url: str) -> bytes:
        """Fetch url -> response bytes; raise the last error once retries run out."""
        attempt = 0
        while True:
            self._wait_turn()
            try:
                return self._get(Request(url, headers={"User-Agent": USER_AGENT}), self._timeout)
            except (OSError, HTTPException) as error:
                if attempt == self._retries or not _is_transient(error):
                    raise
            finally:
                self._last_request_end = self._clock()
            self._sleep(self._backoff * 2**attempt)
            attempt += 1

    def _wait_turn(self) -> None:
        if self._last_request_end is not None:
            remaining = self._delay - (self._clock() - self._last_request_end)
            if remaining > 0:
                self._sleep(remaining)


# --- parsing an RBI page --------------------------------------------------------------------


class _DirectionPageParser(HTMLParser):
    """Collect the hrefs of `<a id="APDF_...">` anchors and the first `td.tableheader > b` text.

    On RBI pages the APDF_ anchor is the direction's own PDF. Annex and site-footer PDFs are
    plain links, so they are ignored.
    """

    def __init__(self) -> None:
        super().__init__()  # convert_charrefs=True: text and attributes arrive with &amp; decoded
        self.pdf_urls: list[str] = []
        self.title_parts: list[str] = []
        self._in_header_cell = False
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "a" and (attributes.get("id") or "").startswith("APDF_"):
            self.pdf_urls.append(attributes.get("href") or "")
        elif tag == "td" and "tableheader" in (attributes.get("class") or "").split():
            self._in_header_cell = True
        elif tag == "b" and self._in_header_cell and not self.title_parts:
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "td":
            self._in_header_cell = False
        elif tag == "b":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)


def _parse_rbi_date(document_id: str, text: str) -> date:
    for date_format in _RBI_DATE_FORMATS:
        try:
            return datetime.strptime(text, date_format).date()
        except ValueError:
            continue
    raise CorpusError(f"{document_id}: cannot parse 'Updated as on' date {text!r}")


def parse_direction_page(page_id: str, html: str) -> DirectionPage:
    """Parse an RBI Master Direction page -> its main PDF URL, title and 'Updated as on' date.

    The title is returned without its "(Updated as on ...)" suffix; the date is returned
    separately, or None when the title has no such suffix.
    """
    document_id = f"rbi-{page_id}"
    parser = _DirectionPageParser()
    parser.feed(html)
    parser.close()

    pdf_urls = sorted({url for url in parser.pdf_urls if _PDF_URL.fullmatch(url)})
    if not pdf_urls:
        raise CorpusError(
            f"{document_id}: no main PDF link (rbidocs.rbi.org.in/rdocs/...pdf) on "
            f"{PAGE_URL.format(page_id=page_id)}"
        )
    if len(pdf_urls) > 1:
        raise CorpusError(f"{document_id}: expected one main PDF link, found {pdf_urls}")

    title = " ".join("".join(parser.title_parts).split())
    updated_as_on = None
    suffix = _UPDATED_SUFFIX.search(title)
    if suffix is not None:
        updated_as_on = _parse_rbi_date(document_id, " ".join(suffix[1].split()))
        title = title[: suffix.start()]
    elif re.search(r"updated\s+as\s+on", title, re.IGNORECASE):
        raise CorpusError(f"{document_id}: unrecognised 'Updated as on' in title {title!r}")
    if not title:
        raise CorpusError(f"{document_id}: no document title on {PAGE_URL.format(page_id=page_id)}")
    return DirectionPage(pdf_urls[0], title, updated_as_on)


# --- sources and manifest -------------------------------------------------------------------


def read_sources(path: Path) -> list[str]:
    """Read one RBI page ID per line -> IDs in file order. Blank lines are ignored.

    A malformed or duplicate ID is an error.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        raise CorpusError(f"Cannot read sources {path}: {error}") from error

    page_ids: list[str] = []
    for number, line in enumerate(lines, start=1):
        page_id = line.strip()
        if not page_id:
            continue
        if not _PAGE_ID.fullmatch(page_id):
            raise CorpusError(f"{path}:{number}: expected an RBI page ID, got {page_id!r}")
        if page_id in page_ids:
            raise CorpusError(f"{path}:{number}: duplicate page ID {page_id}")
        page_ids.append(page_id)

    if not page_ids:
        raise CorpusError(f"{path}: no page IDs")
    return page_ids


def _iso_date(value: str, location: str, field: str) -> date:
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        parsed = None
    # The round trip rejects other forms fromisoformat accepts, such as 20261019.
    if parsed is None or parsed.isoformat() != value:
        raise CorpusError(f"{location}: {field} must be an ISO date (YYYY-MM-DD), got {value!r}")
    return parsed


def _parse_row(row: list[str], location: str) -> Document:
    if len(row) != len(_FIELDS):
        raise CorpusError(f"{location}: expected {len(_FIELDS)} fields, got {len(row)}")
    values = dict(zip(_FIELDS, row, strict=True))
    missing = [
        name for name, value in values.items() if name != "updated_as_on" and not value.strip()
    ]
    if missing:
        raise CorpusError(f"{location}: missing {', '.join(missing)}")

    page_id = values["document_id"].removeprefix("rbi-")
    if values["document_id"] != f"rbi-{page_id}" or not _PAGE_ID.fullmatch(page_id):
        raise CorpusError(f"{location}: invalid document ID {values['document_id']!r}")
    if values["citation_url"] != PAGE_URL.format(page_id=page_id):
        raise CorpusError(f"{location}: citation_url does not match document ID")
    if not _PDF_URL.fullmatch(values["pdf_url"]):
        raise CorpusError(f"{location}: expected an rbidocs.rbi.org.in PDF URL")
    if not re.fullmatch(r"[0-9a-f]{64}", values["sha256"]):
        raise CorpusError(f"{location}: expected a lowercase SHA-256 hash")
    if not re.fullmatch(r"[1-9][0-9]*", values["bytes"]):
        raise CorpusError(f"{location}: expected a positive byte count")

    updated_as_on = values["updated_as_on"]
    return Document(
        document_id=values["document_id"],
        title=values["title"],
        citation_url=values["citation_url"],
        pdf_url=values["pdf_url"],
        sha256=values["sha256"],
        bytes=int(values["bytes"]),
        retrieved_on=_iso_date(values["retrieved_on"], location, "retrieved_on"),
        updated_as_on=_iso_date(updated_as_on, location, "updated_as_on")
        if updated_as_on
        else None,
        license=values["license"],
    )


def load_manifest(path: Path) -> list[Document]:
    """Read a UTF-8 manifest CSV -> validated documents in manifest order."""
    documents: dict[str, Document] = {}
    try:
        with path.open(encoding="utf-8", newline="") as file:
            rows = csv.reader(file, strict=True)
            if next(rows, None) != _FIELDS:
                raise CorpusError(f"{path}: expected columns {', '.join(_FIELDS)}")

            for row in rows:
                location = f"{path}:{rows.line_num}"
                document = _parse_row(row, location)
                if document.document_id in documents:
                    raise CorpusError(f"{location}: duplicate document ID {document.document_id}")
                documents[document.document_id] = document
    except (OSError, UnicodeError, csv.Error) as error:
        raise CorpusError(f"Cannot read manifest {path}: {error}") from error

    if not documents:
        raise CorpusError(f"{path}: manifest has no documents")
    return list(documents.values())


def _manifest_bytes(documents: list[Document]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(_FIELDS)
    for document in documents:
        writer.writerow(
            [
                document.document_id,
                document.title,
                document.citation_url,
                document.pdf_url,
                document.sha256,
                document.bytes,
                document.retrieved_on.isoformat(),
                document.updated_as_on.isoformat() if document.updated_as_on else "",
                document.license,
            ]
        )
    return buffer.getvalue().encode("utf-8")


# --- writing and verifying files ------------------------------------------------------------


def _raw_path(output_dir: Path, document: Document) -> Path:
    return output_dir / f"{document.document_id}.pdf"


def _verify(document: Document, content: bytes, recovery: str) -> None:
    actual = hashlib.sha256(content).hexdigest()
    if actual != document.sha256:
        raise CorpusError(
            f"{document.document_id}: checksum mismatch "
            f"(expected {document.sha256}, actual {actual}). {recovery}"
        )


def read_verified_pdf(document: Document, raw_dir: Path) -> bytes:
    """Manifest document and raw PDF folder -> the PDF's bytes, checked against the manifest.

    Raises CorpusError naming the document if the file is missing, unreadable or its SHA-256
    differs from the manifest's.
    """
    path = _raw_path(raw_dir, document)
    try:
        content = path.read_bytes()
    except FileNotFoundError as error:
        raise CorpusError(
            f"{document.document_id}: {path} is missing. Run scripts/download_corpus.py."
        ) from error
    except OSError as error:
        raise CorpusError(f"{document.document_id}: cannot read {path}: {error}") from error
    _verify(document, content, f"Inspect {path} and remove it, then run download_corpus.py.")
    return content


def _write_atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(content)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _get(fetch: Callable[[str], bytes], document_id: str, url: str) -> bytes:
    try:
        return fetch(url)
    except (OSError, HTTPException) as error:
        raise CorpusError(f"{document_id}: cannot fetch {url}: {error}") from error


# rbidocs.rbi.org.in answers automated requests with an HTTP 200 "are you human" page.
_BOT_CHECK = "RBI may have served its bot check instead of the file."


def _require_pdf(document_id: str, source: str, content: bytes, hint: str = "") -> None:
    if not content.startswith(b"%PDF-"):
        raise CorpusError(
            f"{document_id}: {source} is not a PDF (starts with {content[:16]!r}). {hint}".rstrip()
        )


# --- locking --------------------------------------------------------------------------------


def _read_page(page_id: str, fetch: Callable[[str], bytes]) -> DirectionPage:
    document_id = f"rbi-{page_id}"
    url = PAGE_URL.format(page_id=page_id)
    try:
        html = _get(fetch, document_id, url).decode("utf-8")
    except UnicodeDecodeError as error:
        raise CorpusError(f"{document_id}: {url} is not UTF-8: {error}") from error
    return parse_direction_page(page_id, html)


def _local_pdfs(pdf_dir: Path) -> dict[str, Path]:
    """Map each file in pdf_dir by lowercased name; a browser may save X.PDF as X.pdf."""
    if not pdf_dir.is_dir():
        return {}
    return {path.name.lower(): path for path in pdf_dir.iterdir() if path.is_file()}


def _locked_document(
    page_id: str,
    page: DirectionPage,
    content: bytes,
    previous: Document | None,
    *,
    today: date,
    refresh: bool,
) -> tuple[Document, str]:
    document_id = f"rbi-{page_id}"
    sha256 = hashlib.sha256(content).hexdigest()
    if previous is None:
        status, retrieved_on = "new", today
    elif previous.sha256 == sha256:
        status, retrieved_on = "unchanged", previous.retrieved_on
    elif refresh:
        status, retrieved_on = "refreshed", today
    else:
        raise CorpusError(
            f"{document_id}: PDF changed since it was locked "
            f"(manifest {previous.sha256}, new {sha256}). RBI edits PDFs in place: "
            "review the change, then rerun with --refresh to accept it."
        )

    document = Document(
        document_id=document_id,
        title=page.title,
        citation_url=PAGE_URL.format(page_id=page_id),
        pdf_url=page.pdf_url,
        sha256=sha256,
        bytes=len(content),
        retrieved_on=retrieved_on,
        updated_as_on=page.updated_as_on,
        license=LICENSE,
    )
    return document, status


def lock_corpus(
    sources_path: Path,
    manifest_path: Path,
    raw_dir: Path,
    *,
    refresh: bool = False,
    pdf_dir: Path | None = None,
    fetch: Callable[[str], bytes] | None = None,
    today: date | None = None,
) -> Iterator[str]:
    """Read each source page and its PDF -> yield a status per document, then write the corpus.

    Pages always come from the network. PDFs are downloaded, or, when pdf_dir is given, read
    from files saved there by a browser under the PDF URL's file name. A file missing from
    pdf_dir is taken from raw_dir instead if the page still links the PDF the manifest has, so
    after an RBI update only the changed PDFs need saving; any other missing file is reported
    with its URL. PDFs and the manifest are written only after every document has
    locked, so any failure, including a missing file, leaves both unchanged. A PDF whose
    SHA-256 differs from its manifest row is refused unless refresh is true. An unchanged PDF
    keeps its original retrieved_on date.
    """
    page_ids = read_sources(sources_path)
    previous = (
        {document.document_id: document for document in load_manifest(manifest_path)}
        if manifest_path.exists()
        else {}
    )
    fetch = fetch or PoliteFetcher()
    today = today or date.today()
    local_pdfs = {} if pdf_dir is None else _local_pdfs(pdf_dir)

    locked: list[tuple[Document, bytes]] = []
    missing = 0
    for page_id in page_ids:
        document_id = f"rbi-{page_id}"
        page = _read_page(page_id, fetch)
        if pdf_dir is None:
            content = _get(fetch, document_id, page.pdf_url)
            hint = f"{_BOT_CHECK} Save the PDFs from a browser and rerun with --pdf-dir."
            _require_pdf(document_id, page.pdf_url, content, hint)
        else:
            file_name = page.pdf_url.rsplit("/", 1)[-1]
            path = local_pdfs.get(file_name.lower())
            kept = previous.get(document_id)
            if path is None and kept is not None and kept.pdf_url == page.pdf_url:
                ours = _raw_path(raw_dir, kept)  # RBI still links the PDF we have: keep our copy
                path = ours if ours.is_file() else None
            if path is None:
                missing += 1
                yield f"Missing {document_id}: save {page.pdf_url} as {pdf_dir / file_name}"
                continue
            try:
                content = path.read_bytes()
            except OSError as error:
                raise CorpusError(f"{document_id}: cannot read {path}: {error}") from error
            _require_pdf(document_id, str(path), content)

        document, status = _locked_document(
            page_id, page, content, previous.get(document_id), today=today, refresh=refresh
        )
        locked.append((document, content))
        yield f"Locked {document_id} ({status}, {document.bytes:,} bytes)"

    if missing:
        raise CorpusError(
            f"{missing} of {len(page_ids)} PDFs missing from {pdf_dir}: save each URL listed "
            "above there from a browser, then rerun. Nothing was written."
        )

    try:
        for document, content in locked:
            _write_atomic(_raw_path(raw_dir, document), content)
        _write_atomic(manifest_path, _manifest_bytes([document for document, _ in locked]))
    except OSError as error:
        raise CorpusError(f"Cannot write the locked corpus: {error}") from error


# --- checking RBI for newer versions --------------------------------------------------------


@dataclass(frozen=True)
class RbiCheck:
    """One locked document compared with what RBI publishes now."""

    document_id: str
    status: Literal["same", "same_page", "changed", "unreachable"]
    detail: str = ""


def check_rbi(
    manifest_path: Path, *, fetch: Callable[[str], bytes] | None = None
) -> Iterator[RbiCheck]:
    """Compare each locked document with what RBI publishes now -> a result per document.

    It writes nothing. Each direction's page says which PDF it links and when the direction was
    last updated; if either differs from the manifest, RBI has a new version. If not, the PDF
    itself is compared too, when RBI lets a script read it ("same"). RBI's PDF server usually
    answers scripts with a bot check: then the page alone is compared ("same_page"), and no more
    PDFs are asked for. A page that can't be read stops the check.
    """
    fetch = fetch or PoliteFetcher()
    read_pdfs = True
    for document in load_manifest(manifest_path):
        document_id = document.document_id
        try:
            page = _read_page(document_id.removeprefix("rbi-"), fetch)
        except CorpusError as error:
            yield RbiCheck(document_id, "unreachable", str(error))
            return
        changes = []
        if page.pdf_url != document.pdf_url:
            changes.append("its page now links another PDF")
        if page.updated_as_on != document.updated_as_on:
            changes.append(
                f"now updated as on {page.updated_as_on} (ours: {document.updated_as_on})"
            )
        if changes:
            yield RbiCheck(document_id, "changed", "; ".join(changes))
            continue
        if read_pdfs:
            try:
                content = _get(fetch, document_id, page.pdf_url)
                _require_pdf(document_id, page.pdf_url, content, _BOT_CHECK)
            except CorpusError:
                read_pdfs = False  # every later PDF would be refused too
            else:
                if hashlib.sha256(content).hexdigest() == document.sha256:
                    yield RbiCheck(document_id, "same")
                else:
                    yield RbiCheck(document_id, "changed", "RBI changed the PDF in place")
                continue
        yield RbiCheck(
            document_id,
            "same_page",
            "same PDF link and date; RBI did not let a script read the file",
        )


# --- downloading ----------------------------------------------------------------------------


def download_corpus(
    manifest_path: Path,
    output_dir: Path,
    *,
    fetch: Callable[[str], bytes] | None = None,
) -> Iterator[str]:
    """Materialize the manifest in output_dir and yield a status for each verified file."""
    documents = load_manifest(manifest_path)
    fetch = fetch or PoliteFetcher()
    for document in documents:
        target = _raw_path(output_dir, document)
        try:
            try:
                content = target.read_bytes()
            except FileNotFoundError:
                content = fetch(document.pdf_url)
                hint = f"{_BOT_CHECK} Save it from a browser as {target}."
                _require_pdf(document.document_id, document.pdf_url, content, hint)
                _verify(document, content, "Download discarded.")
                _write_atomic(target, content)
                yield f"Downloaded {document.document_id}"
            else:
                _verify(document, content, f"Inspect {target} and remove it before retrying.")
                yield f"Verified {document.document_id} (skipped download)"
        except (OSError, HTTPException) as error:
            raise CorpusError(f"{document.document_id}: {error}") from error
