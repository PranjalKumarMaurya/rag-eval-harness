import csv
import hashlib
import io
from datetime import date
from email.message import Message
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError, URLError

import pytest

from rag_eval.corpus import (
    CorpusError,
    DirectionPage,
    Document,
    PoliteFetcher,
    RbiCheck,
    check_rbi,
    download_corpus,
    load_manifest,
    lock_corpus,
    parse_direction_page,
    read_sources,
)

COLUMNS = [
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
LICENSE = "RBI public document; unmodified copy in data/raw; © Reserve Bank of India"
TODAY = date(2026, 12, 10)

# The fixture page links its main PDF, two annex PDFs and a site-footer PDF.
PAGE = (Path(__file__).parent / "fixtures" / "rbi_master_direction.html").read_text(
    encoding="utf-8"
)
UPDATED = " (Updated as on October 19, 2026)"
TITLE = "Reserve Bank of India (Commercial Banks – Test & Sample) Directions, 2025"
MAIN_PDF = "https://rbidocs.rbi.org.in/rdocs/notification/PDFs/900MD.PDF"
PDF = b"%PDF-1.7\n% fake direction\n%%EOF\n"
PDF_SHA = hashlib.sha256(PDF).hexdigest()

SECOND_PAGE = (
    PAGE.replace("900MD", "901MD")
    .replace("Test &amp; Sample", "Second Sample")
    .replace(UPDATED, "")
)
SECOND_TITLE = "Reserve Bank of India (Commercial Banks – Second Sample) Directions, 2025"
SECOND_PDF = "https://rbidocs.rbi.org.in/rdocs/notification/PDFs/901MD.PDF"
SECOND_BYTES = b"%PDF-1.4\n% another fake direction\n%%EOF\n"


def page_url(page_id):
    return f"https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id={page_id}"


class FakeWeb:
    """The injected fetcher: serves fixed bytes per URL and records every request in order."""

    def __init__(self, responses):
        self.responses = dict(responses)
        self.requests = []

    def __call__(self, url):
        self.requests.append(url)
        return self.responses[url]


def two_document_web():
    return FakeWeb(
        {
            page_url("10001"): PAGE.encode(),
            MAIN_PDF: PDF,
            page_url("10002"): SECOND_PAGE.encode(),
            SECOND_PDF: SECOND_BYTES,
        }
    )


@pytest.fixture
def sources(tmp_path):
    path = tmp_path / "sources.txt"
    path.write_text("10001\n10002\n", encoding="utf-8")
    return path


def lock(tmp_path, web, **options):
    options.setdefault("today", TODAY)
    return list(
        lock_corpus(
            tmp_path / "sources.txt",
            tmp_path / "manifest.csv",
            tmp_path / "raw",
            fetch=web,
            **options,
        )
    )


# --- parsing an RBI page --------------------------------------------------------------------


def test_page_parse_picks_main_pdf_and_splits_update_date_from_title():
    assert parse_direction_page("10001", PAGE) == DirectionPage(MAIN_PDF, TITLE, date(2026, 10, 19))


def test_page_parse_without_update_date():
    assert parse_direction_page("10001", PAGE.replace(UPDATED, "")) == DirectionPage(
        MAIN_PDF, TITLE, None
    )


def test_unreadable_update_date_names_the_id():
    with pytest.raises(CorpusError, match="rbi-10001: cannot parse 'Updated as on' date"):
        parse_direction_page("10001", PAGE.replace("October 19, 2026", "19/10/2026"))


# --- locking --------------------------------------------------------------------------------


def test_lock_writes_manifest_rows_and_pdfs_that_download_verifies(tmp_path, sources):
    web = two_document_web()

    assert lock(tmp_path, web) == [
        f"Locked rbi-10001 (new, {len(PDF):,} bytes)",
        f"Locked rbi-10002 (new, {len(SECOND_BYTES):,} bytes)",
    ]
    assert web.requests == [page_url("10001"), MAIN_PDF, page_url("10002"), SECOND_PDF]

    manifest = tmp_path / "manifest.csv"
    lines = manifest.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(COLUMNS)
    assert lines[2].endswith(
        ",2026-12-10,,RBI public document; unmodified copy in data/raw; © Reserve Bank of India"
    )
    assert load_manifest(manifest) == [
        Document(
            document_id="rbi-10001",
            title=TITLE,
            citation_url=page_url("10001"),
            pdf_url=MAIN_PDF,
            sha256=PDF_SHA,
            bytes=len(PDF),
            retrieved_on=TODAY,
            updated_as_on=date(2026, 10, 19),
            license=LICENSE,
        ),
        Document(
            document_id="rbi-10002",
            title=SECOND_TITLE,
            citation_url=page_url("10002"),
            pdf_url=SECOND_PDF,
            sha256=hashlib.sha256(SECOND_BYTES).hexdigest(),
            bytes=len(SECOND_BYTES),
            retrieved_on=TODAY,
            updated_as_on=None,
            license=LICENSE,
        ),
    ]
    raw = tmp_path / "raw"
    assert (raw / "rbi-10001.pdf").read_bytes() == PDF
    assert (raw / "rbi-10002.pdf").read_bytes() == SECOND_BYTES

    offline = Mock()
    assert list(download_corpus(manifest, raw, fetch=offline)) == [
        "Verified rbi-10001 (skipped download)",
        "Verified rbi-10002 (skipped download)",
    ]
    offline.assert_not_called()


def test_page_without_main_pdf_link_names_the_id_and_writes_nothing(tmp_path, sources):
    web = two_document_web()
    # Annex and footer PDF links are still on the page; only the APDF_ anchor is gone.
    web.responses[page_url("10002")] = SECOND_PAGE.replace("APDF_", "XPDF_").encode()

    with pytest.raises(CorpusError, match=r"rbi-10002: no main PDF link .*id=10002"):
        lock(tmp_path, web)

    assert not (tmp_path / "manifest.csv").exists()
    assert not (tmp_path / "raw").exists()


def test_non_pdf_bytes_are_rejected(tmp_path, sources):
    web = two_document_web()
    web.responses[MAIN_PDF] = b"<!DOCTYPE html>\r\n<noscript>Please enable JavaScript</noscript>"

    with pytest.raises(CorpusError, match=r"rbi-10001: .*900MD\.PDF is not a PDF") as error:
        lock(tmp_path, web)

    assert "bot check" in str(error.value)
    assert "--pdf-dir" in str(error.value)
    assert web.requests == [page_url("10001"), MAIN_PDF]
    assert not (tmp_path / "manifest.csv").exists()
    assert not (tmp_path / "raw").exists()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("10001\n10002\n10001\n", r"sources\.txt:3: duplicate page ID 10001"),
        ("10001\nabc\n", "expected an RBI page ID, got 'abc'"),
        ("\n\n", "no page IDs"),
    ],
    ids=["duplicate", "malformed", "empty"],
)
def test_bad_sources_are_rejected_before_any_fetch(tmp_path, sources, text, message):
    sources.write_text(text, encoding="utf-8")
    web = FakeWeb({})

    with pytest.raises(CorpusError, match=message):
        lock(tmp_path, web)

    assert web.requests == []


def test_relock_of_unchanged_pdfs_leaves_manifest_identical(tmp_path, sources):
    web = two_document_web()
    lock(tmp_path, web)
    before = (tmp_path / "manifest.csv").read_bytes()

    assert lock(tmp_path, web, today=date(2027, 1, 5)) == [
        f"Locked rbi-10001 (unchanged, {len(PDF):,} bytes)",
        f"Locked rbi-10002 (unchanged, {len(SECOND_BYTES):,} bytes)",
    ]
    assert (tmp_path / "manifest.csv").read_bytes() == before


def test_changed_pdf_is_refused_without_refresh(tmp_path, sources):
    web = two_document_web()
    lock(tmp_path, web)
    manifest_before = (tmp_path / "manifest.csv").read_bytes()
    changed = PDF + b"% amended in place\n"
    web.responses[MAIN_PDF] = changed

    with pytest.raises(CorpusError, match="rbi-10001: PDF changed since it was locked") as error:
        lock(tmp_path, web, today=date(2027, 1, 5))

    assert PDF_SHA in str(error.value)
    assert hashlib.sha256(changed).hexdigest() in str(error.value)
    assert "--refresh" in str(error.value)
    assert (tmp_path / "manifest.csv").read_bytes() == manifest_before
    assert (tmp_path / "raw" / "rbi-10001.pdf").read_bytes() == PDF


def test_refresh_accepts_changed_pdf(tmp_path, sources):
    web = two_document_web()
    lock(tmp_path, web)
    changed = PDF + b"% amended in place\n"
    web.responses[MAIN_PDF] = changed

    assert lock(tmp_path, web, refresh=True, today=date(2027, 1, 5)) == [
        f"Locked rbi-10001 (refreshed, {len(changed):,} bytes)",
        f"Locked rbi-10002 (unchanged, {len(SECOND_BYTES):,} bytes)",
    ]

    first, second = load_manifest(tmp_path / "manifest.csv")
    assert (first.sha256, first.bytes, first.retrieved_on) == (
        hashlib.sha256(changed).hexdigest(),
        len(changed),
        date(2027, 1, 5),
    )
    assert second.retrieved_on == TODAY
    assert (tmp_path / "raw" / "rbi-10001.pdf").read_bytes() == changed


# --- locking from PDFs saved by a browser ---------------------------------------------------


def pages_only_web():
    return FakeWeb({page_url("10001"): PAGE.encode(), page_url("10002"): SECOND_PAGE.encode()})


def test_lock_from_pdf_dir_fetches_only_pages_and_matches_a_network_lock(tmp_path, sources):
    network = tmp_path / "network"
    network.mkdir()
    (network / "sources.txt").write_bytes(sources.read_bytes())
    lock(network, two_document_web())

    pdf_dir = tmp_path / "saved"
    pdf_dir.mkdir()
    (pdf_dir / "900MD.pdf").write_bytes(PDF)  # a browser may lowercase the extension
    (pdf_dir / "901MD.PDF").write_bytes(SECOND_BYTES)
    web = pages_only_web()

    assert lock(tmp_path, web, pdf_dir=pdf_dir) == [
        f"Locked rbi-10001 (new, {len(PDF):,} bytes)",
        f"Locked rbi-10002 (new, {len(SECOND_BYTES):,} bytes)",
    ]
    assert web.requests == [page_url("10001"), page_url("10002")]
    manifest = (tmp_path / "manifest.csv").read_bytes()
    assert manifest == (network / "manifest.csv").read_bytes()
    assert (tmp_path / "raw" / "rbi-10001.pdf").read_bytes() == PDF
    assert (tmp_path / "raw" / "rbi-10002.pdf").read_bytes() == SECOND_BYTES


def test_missing_saved_pdfs_are_listed_with_urls_and_nothing_is_written(tmp_path, sources):
    pdf_dir = tmp_path / "saved"
    pdf_dir.mkdir()
    (pdf_dir / "900MD.PDF").write_bytes(PDF)
    statuses = []

    with pytest.raises(CorpusError, match="1 of 2 PDFs missing from .*Nothing was written"):
        for status in lock_corpus(
            sources,
            tmp_path / "manifest.csv",
            tmp_path / "raw",
            pdf_dir=pdf_dir,
            fetch=pages_only_web(),
            today=TODAY,
        ):
            statuses.append(status)

    assert statuses == [
        f"Locked rbi-10001 (new, {len(PDF):,} bytes)",
        f"Missing rbi-10002: save {SECOND_PDF} as {pdf_dir / '901MD.PDF'}",
    ]
    assert not (tmp_path / "manifest.csv").exists()
    assert not (tmp_path / "raw").exists()


def test_after_an_rbi_update_only_the_changed_pdf_needs_saving(tmp_path, sources):
    lock(tmp_path, two_document_web())
    second = (tmp_path / "manifest.csv").read_text(encoding="utf-8").splitlines()[2]
    new_pdf = b"%PDF-1.7\n% amended direction\n%%EOF\n"
    web = pages_only_web()
    web.responses[page_url("10001")] = (
        PAGE.replace("900MD", "950MD").replace("October 19, 2026", "January 5, 2027").encode()
    )
    pdf_dir = tmp_path / "saved"
    pdf_dir.mkdir()
    (pdf_dir / "950MD.PDF").write_bytes(new_pdf)  # only the new version was saved

    assert lock(tmp_path, web, pdf_dir=pdf_dir, refresh=True, today=date(2027, 1, 6)) == [
        f"Locked rbi-10001 (refreshed, {len(new_pdf):,} bytes)",
        f"Locked rbi-10002 (unchanged, {len(SECOND_BYTES):,} bytes)",
    ]
    assert (tmp_path / "raw" / "rbi-10001.pdf").read_bytes() == new_pdf
    rows = (tmp_path / "manifest.csv").read_text(encoding="utf-8").splitlines()
    assert "950MD.PDF" in rows[1] and "2027-01-05" in rows[1]
    assert rows[2] == second  # the untouched direction keeps its row, dates included


def test_saved_file_that_is_not_a_pdf_is_rejected(tmp_path, sources):
    pdf_dir = tmp_path / "saved"
    pdf_dir.mkdir()
    (pdf_dir / "900MD.PDF").write_bytes(b"<!DOCTYPE html>")
    (pdf_dir / "901MD.PDF").write_bytes(SECOND_BYTES)

    with pytest.raises(CorpusError, match=r"rbi-10001: .*900MD\.PDF is not a PDF"):
        lock(tmp_path, pages_only_web(), pdf_dir=pdf_dir)

    assert not (tmp_path / "manifest.csv").exists()


# --- polite fetching ------------------------------------------------------------------------


class FakeTime:
    """A monotonic clock that moves only when the code sleeps or a test advances it."""

    def __init__(self):
        self.now = 1000.0
        self.sleeps = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def http_error(code):
    return HTTPError("https://example.test/doc", code, "error", Message(), None)


def test_polite_fetcher_spaces_requests_and_sends_browser_user_agent():
    fake_time = FakeTime()
    seen = []

    def get(request, timeout):
        seen.append((request.full_url, request.get_header("User-agent"), timeout))
        fake_time.now += 0.5  # the request itself takes 0.5 s
        return b"body"

    fetch = PoliteFetcher(get=get, sleep=fake_time.sleep, clock=fake_time.clock)
    assert fetch("https://example.test/a") == b"body"
    fake_time.now += 0.4  # the caller spends 0.4 s before asking again
    assert fetch("https://example.test/b") == b"body"

    assert fake_time.sleeps == [pytest.approx(1.1)]  # tops the 0.4 s gap up to 1.5 s
    assert [url for url, _, _ in seen] == ["https://example.test/a", "https://example.test/b"]
    assert all(agent.startswith("Mozilla/5.0") for _, agent, _ in seen)
    assert all(timeout == 30.0 for _, _, timeout in seen)


@pytest.mark.parametrize(
    ("errors", "attempts", "sleeps", "raises"),
    [
        ([URLError("connection reset"), http_error(503)], 3, [2.0, 4.0], None),
        ([URLError("down")] * 4, 4, [2.0, 4.0, 8.0], URLError),
        ([http_error(404)], 1, [], HTTPError),
    ],
    ids=["recovers-after-two-retries", "gives-up-after-three-retries", "404-not-retried"],
)
def test_polite_fetcher_retries_only_transient_errors(errors, attempts, sleeps, raises):
    fake_time = FakeTime()
    calls = []

    def get(request, timeout):
        calls.append(request.full_url)
        if errors:
            raise errors.pop(0)
        return b"body"

    fetch = PoliteFetcher(get=get, sleep=fake_time.sleep, clock=fake_time.clock)
    if raises is None:
        assert fetch("https://example.test/doc") == b"body"
    else:
        with pytest.raises(raises):
            fetch("https://example.test/doc")

    assert len(calls) == attempts
    assert fake_time.sleeps == sleeps


# --- downloading and verifying --------------------------------------------------------------


def row(page_id="10001", **overrides):
    return {
        "document_id": f"rbi-{page_id}",
        "title": TITLE,
        "citation_url": page_url(page_id),
        "pdf_url": MAIN_PDF,
        "sha256": PDF_SHA,
        "bytes": str(len(PDF)),
        "retrieved_on": "2026-12-10",
        "updated_as_on": "",
        "license": LICENSE,
    } | overrides


def manifest_text(*rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


@pytest.fixture
def manifest(tmp_path):
    path = tmp_path / "manifest.csv"
    path.write_text(manifest_text(row()), encoding="utf-8")
    return path


def test_first_download_and_matching_rerun(manifest, tmp_path):
    output = tmp_path / "raw"
    fetch = Mock(return_value=PDF)

    assert list(download_corpus(manifest, output, fetch=fetch)) == ["Downloaded rbi-10001"]
    target = output / "rbi-10001.pdf"
    assert target.read_bytes() == PDF
    assert list(output.iterdir()) == [target]
    fetch.assert_called_once_with(MAIN_PDF)

    original_stat = target.stat()
    fetch.reset_mock()
    assert list(download_corpus(manifest, output, fetch=fetch)) == [
        "Verified rbi-10001 (skipped download)"
    ]
    fetch.assert_not_called()
    assert target.stat().st_mtime_ns == original_stat.st_mtime_ns
    assert target.read_bytes() == PDF


def test_existing_checksum_mismatch_preserves_file(manifest, tmp_path):
    target = tmp_path / "rbi-10001.pdf"
    target.write_bytes(b"changed")
    fetch = Mock()

    with pytest.raises(CorpusError, match="rbi-10001: checksum mismatch") as error:
        list(download_corpus(manifest, tmp_path, fetch=fetch))

    assert PDF_SHA in str(error.value)
    assert hashlib.sha256(b"changed").hexdigest() in str(error.value)
    assert "remove it before retrying" in str(error.value)
    assert target.read_bytes() == b"changed"
    fetch.assert_not_called()


def test_download_checksum_mismatch_discards_bytes(manifest, tmp_path):
    changed = b"%PDF-1.7\n% a different version\n"
    fetch = Mock(return_value=changed)
    output = tmp_path / "raw"

    with pytest.raises(CorpusError, match="rbi-10001: checksum mismatch") as error:
        list(download_corpus(manifest, output, fetch=fetch))

    assert PDF_SHA in str(error.value)
    assert hashlib.sha256(changed).hexdigest() in str(error.value)
    assert not list(output.glob("*"))


def test_download_of_bot_check_page_says_how_to_get_the_pdf(manifest, tmp_path):
    fetch = Mock(return_value=b"<!DOCTYPE html>\r\n<noscript>Please enable JavaScript</noscript>")
    output = tmp_path / "raw"

    with pytest.raises(CorpusError, match=r"rbi-10001: .*900MD\.PDF is not a PDF") as error:
        list(download_corpus(manifest, output, fetch=fetch))

    assert "bot check" in str(error.value)
    assert f"Save it from a browser as {output / 'rbi-10001.pdf'}" in str(error.value)
    assert not output.exists()


def test_failed_fetch_can_retry_and_reuse_verified_files(manifest, tmp_path):
    manifest.write_text(manifest_text(row(), row("10002", pdf_url=SECOND_PDF)), encoding="utf-8")
    output = tmp_path / "raw"
    fetch = Mock(side_effect=[PDF, URLError("unavailable")])

    with pytest.raises(CorpusError, match="rbi-10002: .*unavailable"):
        list(download_corpus(manifest, output, fetch=fetch))

    assert (output / "rbi-10001.pdf").read_bytes() == PDF
    assert not (output / "rbi-10002.pdf").exists()

    retry = Mock(return_value=PDF)
    assert list(download_corpus(manifest, output, fetch=retry)) == [
        "Verified rbi-10001 (skipped download)",
        "Downloaded rbi-10002",
    ]
    retry.assert_called_once_with(SECOND_PDF)
    assert (output / "rbi-10002.pdf").read_bytes() == PDF


def test_failed_publish_leaves_no_temporary_file(manifest, tmp_path, monkeypatch):
    output = tmp_path / "raw"

    def fail_replace(self, target):
        assert self.parent == target.parent
        assert self.read_bytes() == PDF
        raise PermissionError("rename failed")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(CorpusError, match="rbi-10001: rename failed"):
        list(download_corpus(manifest, output, fetch=Mock(return_value=PDF)))

    assert list(output.iterdir()) == []


@pytest.mark.parametrize(
    ("invalid_row", "message"),
    [
        (row("10002", document_id="rbi-../escape"), "invalid document ID"),
        (row(), "duplicate document ID rbi-10001"),
        (row("10002", citation_url=page_url("10003")), "citation_url does not match document ID"),
        (row("10002", pdf_url="https://example.com/x.PDF"), "expected an rbidocs.rbi.org.in PDF"),
        (row("10002", sha256="invalid"), "expected a lowercase SHA-256 hash"),
        (row("10002", bytes="0"), "expected a positive byte count"),
        (row("10002", retrieved_on="10/12/2026"), "retrieved_on must be an ISO date"),
        (row("10002", updated_as_on="20261019"), "updated_as_on must be an ISO date"),
        (row("10002", license=" "), "missing license"),
    ],
)
def test_invalid_manifest_is_rejected_before_any_fetch(manifest, tmp_path, invalid_row, message):
    manifest.write_text(manifest_text(row(), invalid_row), encoding="utf-8")
    fetch = Mock()

    with pytest.raises(CorpusError, match=message):
        list(download_corpus(manifest, tmp_path / "raw", fetch=fetch))

    fetch.assert_not_called()
    assert not (tmp_path / "raw").exists()


def test_manifest_with_other_columns_is_rejected(tmp_path):
    path = tmp_path / "manifest.csv"
    path.write_text("document_id,title,citation_url,download_url,sha256,license\n", "utf-8")

    with pytest.raises(CorpusError, match="expected columns document_id, title"):
        load_manifest(path)


def test_committed_manifest_matches_sources():
    data = Path(__file__).resolve().parents[1] / "data"
    page_ids = read_sources(data / "sources.txt")
    documents = load_manifest(data / "manifest.csv")

    assert len(page_ids) == 37
    assert [document.document_id for document in documents] == [f"rbi-{i}" for i in page_ids]
    assert all(document.license == LICENSE for document in documents)


# --- checking RBI for newer versions ----------------------------------------------------------


def test_rbi_check_finds_a_changed_pdf_and_writes_nothing(tmp_path, sources):
    web = two_document_web()
    lock(tmp_path, web)
    manifest = (tmp_path / "manifest.csv").read_bytes()
    assert list(check_rbi(tmp_path / "manifest.csv", fetch=web)) == [
        RbiCheck("rbi-10001", "same"),
        RbiCheck("rbi-10002", "same"),
    ]
    web.responses[MAIN_PDF] = PDF + b"% amended in place\n"
    assert next(check_rbi(tmp_path / "manifest.csv", fetch=web)) == RbiCheck(
        "rbi-10001", "changed", "RBI changed the PDF in place"
    )
    assert (tmp_path / "manifest.csv").read_bytes() == manifest
    assert (tmp_path / "raw" / "rbi-10001.pdf").read_bytes() == PDF


def test_rbi_check_reads_a_new_date_or_link_from_the_page(tmp_path, sources):
    web = two_document_web()
    lock(tmp_path, web)
    moved = "https://rbidocs.rbi.org.in/rdocs/notification/PDFs/950MD.PDF"
    web.responses[page_url("10001")] = (
        PAGE.replace("900MD", "950MD").replace("October 19, 2026", "January 5, 2027").encode()
    )
    web.requests.clear()
    assert next(check_rbi(tmp_path / "manifest.csv", fetch=web)) == RbiCheck(
        "rbi-10001",
        "changed",
        "its page now links another PDF; now updated as on 2027-01-05 (ours: 2026-10-19)",
    )
    assert moved not in web.requests  # the page is enough


def test_when_rbi_refuses_pdfs_the_pages_are_still_compared(tmp_path, sources):
    web = two_document_web()
    lock(tmp_path, web)
    web.requests.clear()
    web.responses[MAIN_PDF] = b"<!DOCTYPE html>Please verify you are human"
    checks = list(check_rbi(tmp_path / "manifest.csv", fetch=web))
    assert [check.status for check in checks] == ["same_page", "same_page"]
    assert SECOND_PDF not in web.requests  # after one refusal, no more PDFs are asked for


def test_a_page_that_cannot_be_read_stops_the_check(tmp_path, sources):
    web = two_document_web()
    lock(tmp_path, web)
    web.requests.clear()

    def refusing(url):
        if url == page_url("10001"):
            raise OSError("connection refused")
        return web(url)

    [check] = check_rbi(tmp_path / "manifest.csv", fetch=refusing)
    assert check.status == "unreachable" and "connection refused" in check.detail
    assert page_url("10002") not in web.requests
