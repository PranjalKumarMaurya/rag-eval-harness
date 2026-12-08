import hashlib
from pathlib import Path
from unittest.mock import Mock
from urllib.error import URLError

import pytest

from rag_eval.corpus import CorpusError, download_corpus, load_manifest

PIN = "88d51abcbc3070cefc52c29d4128296ec950bfd8"
RAW_BASE = f"https://raw.githubusercontent.com/PaperMC/docs/{PIN}/src/content/docs/paper/"
CITATION_BASE = "https://docs.papermc.io/paper/"
HEADER = "document_id,title,citation_url,download_url,sha256,license\n"
BODY = b"---\r\ntitle: Test guide\r\n---\r\n# Guide\r\n<Callout />\r\n"
SHA256 = hashlib.sha256(BODY).hexdigest()


def manifest_row(document_id="test-guide", filename="guide.mdx"):
    return (
        f"{document_id},Test guide,{CITATION_BASE}{document_id}/,"
        f"{RAW_BASE}admin/{filename},{SHA256},CC-BY-SA-4.0\n"
    )


@pytest.fixture
def manifest(tmp_path):
    path = tmp_path / "manifest.csv"
    path.write_text(HEADER + manifest_row(), encoding="utf-8")
    return path


def test_first_download_and_matching_rerun(manifest, tmp_path):
    output = tmp_path / "raw"
    fetch = Mock(return_value=BODY)

    assert list(download_corpus(manifest, output, fetch=fetch)) == ["Downloaded test-guide"]
    target = output / "test-guide.mdx"
    assert target.read_bytes() == BODY
    assert list(output.iterdir()) == [target]
    fetch.assert_called_once_with(f"{RAW_BASE}admin/guide.mdx")

    original_stat = target.stat()
    fetch.reset_mock()
    assert list(download_corpus(manifest, output, fetch=fetch)) == [
        "Verified test-guide (skipped download)"
    ]
    fetch.assert_not_called()
    assert target.stat().st_mtime_ns == original_stat.st_mtime_ns
    assert target.read_bytes() == BODY


def test_existing_checksum_mismatch_preserves_file(manifest, tmp_path):
    target = tmp_path / "test-guide.mdx"
    target.write_bytes(b"changed")
    fetch = Mock()

    with pytest.raises(CorpusError, match="test-guide: checksum mismatch") as error:
        list(download_corpus(manifest, tmp_path, fetch=fetch))

    assert SHA256 in str(error.value)
    assert hashlib.sha256(b"changed").hexdigest() in str(error.value)
    assert "remove it before retrying" in str(error.value)
    assert target.read_bytes() == b"changed"
    fetch.assert_not_called()


def test_download_checksum_mismatch_discards_bytes(manifest, tmp_path):
    fetch = Mock(return_value=b"changed")
    output = tmp_path / "raw"

    with pytest.raises(CorpusError, match="test-guide: checksum mismatch") as error:
        list(download_corpus(manifest, output, fetch=fetch))

    assert SHA256 in str(error.value)
    assert hashlib.sha256(b"changed").hexdigest() in str(error.value)
    assert not list(output.glob("*"))


def test_failed_fetch_can_retry_and_reuse_verified_files(manifest, tmp_path):
    manifest.write_text(
        HEADER + manifest_row() + manifest_row("other-guide", "other.md"), encoding="utf-8"
    )
    output = tmp_path / "raw"
    fetch = Mock(side_effect=[BODY, URLError("unavailable")])

    with pytest.raises(CorpusError, match="other-guide: .*unavailable"):
        list(download_corpus(manifest, output, fetch=fetch))

    assert (output / "test-guide.mdx").read_bytes() == BODY
    assert not (output / "other-guide.md").exists()

    retry = Mock(return_value=BODY)
    assert list(download_corpus(manifest, output, fetch=retry)) == [
        "Verified test-guide (skipped download)",
        "Downloaded other-guide",
    ]
    retry.assert_called_once_with(f"{RAW_BASE}admin/other.md")
    assert (output / "other-guide.md").read_bytes() == BODY


def test_failed_publish_leaves_no_temporary_file(manifest, tmp_path, monkeypatch):
    output = tmp_path / "raw"

    def fail_replace(self, target):
        assert self.parent == target.parent
        assert self.read_bytes() == BODY
        raise PermissionError("rename failed")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(CorpusError, match="test-guide: rename failed"):
        list(download_corpus(manifest, output, fetch=Mock(return_value=BODY)))

    assert list(output.iterdir()) == []


@pytest.mark.parametrize(
    ("invalid_row", "message"),
    [
        (manifest_row("../escape"), "invalid document ID"),
        (manifest_row(), "duplicate document ID"),
        (manifest_row("other").replace(PIN, "main"), "expected a commit-pinned PaperMC raw URL"),
        (manifest_row("other").replace(SHA256, "invalid"), "expected a lowercase SHA-256 hash"),
        (manifest_row("other").replace("CC-BY-SA-4.0", ""), "all manifest fields are required"),
    ],
)
def test_invalid_manifest_is_rejected_before_any_fetch(manifest, tmp_path, invalid_row, message):
    manifest.write_text(HEADER + manifest_row() + invalid_row, encoding="utf-8")
    fetch = Mock()

    with pytest.raises(CorpusError, match=message):
        list(download_corpus(manifest, tmp_path / "raw", fetch=fetch))

    fetch.assert_not_called()
    assert not (tmp_path / "raw").exists()


def test_committed_manifest_matches_paper_sources():
    path = Path(__file__).resolve().parents[1] / "data" / "manifest.csv"
    documents = load_manifest(path)
    expected = [
        (
            "paper-getting-started",
            "Getting started",
            "getting-started",
            "admin/getting-started/getting-started.mdx",
            "97c4d9bea95953887748a74ad5d311ffc61542de8acd73e8cbb83c558df7d96f",
        ),
        (
            "paper-basic-troubleshooting",
            "Basic troubleshooting",
            "basic-troubleshooting",
            "admin/how-to/basic-troubleshooting.mdx",
            "74b6034e4276397c924abb7cb2a74b8911f70088ad4ec1634cb6ca784163b391",
        ),
        (
            "paper-updating",
            "Updating",
            "updating",
            "admin/how-to/update.md",
            "b655ac0496347113ba67d4ecfc898d00341299ab135862d02f964174a288749e",
        ),
    ]

    for document, (document_id, title, slug, source_path, digest) in zip(
        documents, expected, strict=True
    ):
        assert document.document_id == document_id
        assert document.title == title
        assert document.citation_url == f"{CITATION_BASE}{slug}/"
        assert document.download_url == f"{RAW_BASE}{source_path}"
        assert document.sha256 == digest
        assert document.license == "CC-BY-SA-4.0"
