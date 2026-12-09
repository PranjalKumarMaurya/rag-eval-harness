"""Read a pinned PaperMC manifest and verify its raw document cache."""

import csv
import hashlib
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

_FIELDS = ["document_id", "title", "citation_url", "download_url", "sha256", "license"]
_RAW_URL = re.compile(
    r"https://raw\.githubusercontent\.com/PaperMC/docs/[0-9a-f]{40}/"
    r"src/content/docs/paper/(?:[a-z0-9-]+/)*[a-z0-9-]+\.mdx?"
)


class CorpusError(RuntimeError):
    """The manifest or a corpus file could not be verified or downloaded."""


@dataclass(frozen=True)
class Document:
    """One source document and its download and citation metadata."""

    document_id: str
    title: str
    citation_url: str
    download_url: str
    sha256: str
    license: str

    def cache_path(self, raw_dir: Path) -> Path:
        """Return the document's path in the raw corpus directory."""
        extension = Path(self.download_url).suffix
        return raw_dir / f"{self.document_id}{extension}"


def load_manifest(path: Path) -> list[Document]:
    """Read a UTF-8 CSV and return validated documents in manifest order."""
    documents: dict[str, Document] = {}
    try:
        with path.open(encoding="utf-8", newline="") as file:
            rows = csv.reader(file, strict=True)
            if next(rows, None) != _FIELDS:
                raise CorpusError(f"{path}: expected columns {', '.join(_FIELDS)}")

            for row in rows:
                location = f"{path}:{rows.line_num}"
                if len(row) != len(_FIELDS) or any(not value.strip() for value in row):
                    raise CorpusError(f"{location}: all manifest fields are required")

                document = Document(*row)
                if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", document.document_id):
                    raise CorpusError(f"{location}: invalid document ID")
                if document.document_id in documents:
                    raise CorpusError(f"{location}: duplicate document ID {document.document_id}")
                if not _RAW_URL.fullmatch(document.download_url):
                    raise CorpusError(f"{location}: expected a commit-pinned PaperMC raw URL")
                if not re.fullmatch(r"[0-9a-f]{64}", document.sha256):
                    raise CorpusError(f"{location}: expected a lowercase SHA-256 hash")
                documents[document.document_id] = document
    except (OSError, UnicodeError, csv.Error) as error:
        raise CorpusError(f"Cannot read manifest {path}: {error}") from error

    if not documents:
        raise CorpusError(f"{path}: manifest has no documents")
    return list(documents.values())


def _fetch(url: str) -> bytes:
    with urlopen(url, timeout=30) as response:
        return response.read()


def _verify(document: Document, content: bytes, recovery: str) -> None:
    actual = hashlib.sha256(content).hexdigest()
    if actual != document.sha256:
        raise CorpusError(
            f"{document.document_id}: checksum mismatch "
            f"(expected {document.sha256}, actual {actual}). {recovery}"
        )


def read_verified_file(document: Document, path: Path) -> bytes:
    """Read a local corpus file and verify its checksum against the manifest."""
    content = path.read_bytes()
    _verify(document, content, f"Inspect {path} and remove it before retrying.")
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


def download_corpus(
    manifest_path: Path,
    output_dir: Path,
    *,
    fetch: Callable[[str], bytes] = _fetch,
) -> Iterator[str]:
    """Materialize the manifest in output_dir and yield a status for each verified file."""
    for document in load_manifest(manifest_path):
        target = document.cache_path(output_dir)
        try:
            try:
                read_verified_file(document, target)
            except FileNotFoundError:
                content = fetch(document.download_url)
                _verify(document, content, "Download discarded.")
                _write_atomic(target, content)
                yield f"Downloaded {document.document_id}"
            else:
                yield f"Verified {document.document_id} (skipped download)"
        except (OSError, HTTPException) as error:
            raise CorpusError(f"{document.document_id}: {error}") from error
