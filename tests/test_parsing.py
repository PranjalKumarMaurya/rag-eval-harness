import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from rag_eval.corpus import CorpusError
from rag_eval.parsing import Heading, Section, parse_corpus

FIXTURES = Path(__file__).with_name("fixtures") / "parsing"
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "parse_corpus.py"
PIN = "88d51abcbc3070cefc52c29d4128296ec950bfd8"
CITATIONS = "https://docs.papermc.io/paper/"
HEADER = ["document_id", "title", "citation_url", "download_url", "sha256", "license"]


@pytest.fixture
def write_corpus(tmp_path):
    manifest = tmp_path / "manifest.csv"
    raw = tmp_path / "raw"
    raw.mkdir()

    def write(*documents):
        with manifest.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(HEADER)
            for document_id, extension, content in documents:
                (raw / f"{document_id}.{extension}").write_bytes(content)
                writer.writerow(
                    [
                        document_id,
                        f"Title for {document_id}",
                        f"{CITATIONS}{document_id}/",
                        f"https://raw.githubusercontent.com/PaperMC/docs/{PIN}/"
                        f"src/content/docs/paper/admin/{document_id}.{extension}",
                        hashlib.sha256(content).hexdigest(),
                        "CC-BY-SA-4.0",
                    ]
                )
        return manifest, raw

    return write


def test_markdown_sections_preserve_metadata_hierarchy_and_table(write_corpus):
    source = (FIXTURES / "update.md").read_bytes()
    manifest, raw = write_corpus(("update-guide", "md", source))

    intro, compatibility, files, verify = parse_corpus(manifest, raw)

    assert intro.headings == ()
    assert intro.body_markdown.startswith("Check the server console before updating.\n\n")
    assert compatibility == Section(
        document_id="update-guide",
        title="Title for update-guide",
        headings=(Heading(2, "Java compatibility"),),
        citation_url=f"{CITATIONS}update-guide/",
        body_markdown=(
            ":::tip\n"
            "Check the [installation guide](/misc/java-install).\n"
            ":::\n\n"
            "| Release | Java |\n"
            "| ------- | ---- |\n"
            "| A       | 17   |\n"
            "| B       | 21   |"
        ),
    )
    assert files.headings == (Heading(2, "Backup"), Heading(4, "Local files"))
    assert files.body_markdown == "- World files\n- Server configuration"
    assert verify.headings == (Heading(2, "Backup"), Heading(3, "Verify backup"))
    assert verify.body_markdown == "Verify that the archive opens."


def test_fenced_callout_ignores_literal_markers_until_the_real_closer(write_corpus):
    source = (FIXTURES / "update.md").read_bytes()
    manifest, raw = write_corpus(("update-guide", "md", source))

    intro, following, *_ = parse_corpus(manifest, raw)

    assert intro.body_markdown == (
        "Check the server console before updating.\n\n"
        ":::caution[Stop the server]\n\n"
        "Keep a backup before replacing the server JAR.\n\n"
        "```text\n"
        ":::\n"
        "## This is log text\n"
        "[WARN] PID: 20 | State: RUNNABLE\n"
        "```\n\n"
        "### After restarting\n\n"
        "Check the startup log after the update.\n\n"
        ":::"
    )
    assert following.headings == (Heading(2, "Java compatibility"),)


def test_mdx_preserves_fence_contents_and_normalizes_line_endings(write_corpus):
    source = (FIXTURES / "troubleshooting.mdx").read_bytes().replace(b"\n", b"\r\n")
    manifest, raw = write_corpus(("troubleshooting", "mdx", source))

    command, log = parse_corpus(manifest, raw)

    assert command.headings == (Heading(1, "Startup"), Heading(3, "Launch command"))
    assert (
        command.body_markdown
        == "Use the launch script.\n\n```bash\njava -jar example.jar --nogui\n```"
    )
    assert log.headings == (Heading(1, "Startup"), Heading(3, "Startup log"))
    assert log.body_markdown == (
        "```\n"
        "[08:16:42 ERROR]: Startup failed: café\n"
        "        at example.Server.start(Server.java:12)\n"
        "{/* spellchecker:off */}\n"
        "```\n\n"
        "Check the stack trace before trying again."
    )


def test_fence_closer_matches_marker_and_length(write_corpus):
    fence = "~~~~text\n~~~\n````\n~~~~ trailing text\n# Still inside the fence\n~~~~~"
    manifest, raw = write_corpus(("example", "md", f"{fence}\n## After\nBody\n".encode()))

    intro, after = parse_corpus(manifest, raw)

    assert intro.body_markdown == fence
    assert after.headings == (Heading(2, "After"),)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (b"## Start\n\n:::danger[Stop]\nWarning\n", "example:3: unclosed callout"),
        (b"---\ntitle: Example\n---\n```\nlog\n", "example:4: unclosed code fence"),
        (b"---\ntitle: Example\n", "example:1: unclosed front matter"),
        (b"\xff", "example: invalid UTF-8"),
    ],
)
def test_parse_errors_identify_document_and_block_location(write_corpus, source, message):
    manifest, raw = write_corpus(("example", "md", source))

    with pytest.raises(CorpusError, match=message):
        parse_corpus(manifest, raw)


def test_missing_and_unreadable_cache_files_identify_document(write_corpus):
    manifest, raw = write_corpus(("example", "md", b"body\n"))
    target = raw / "example.md"
    target.unlink()

    with pytest.raises(CorpusError, match=r"example: missing corpus file .*example\.md"):
        parse_corpus(manifest, raw)

    target.mkdir()
    with pytest.raises(CorpusError, match=r"example: cannot read corpus file .*example\.md"):
        parse_corpus(manifest, raw)


def run_cli(manifest, raw):
    # pytest-socket's parent-process guard does not carry into the CLI subprocess.
    runner = (
        "import runpy, sys; from pytest_socket import disable_socket; "
        "disable_socket(); sys.argv.pop(0); runpy.run_path(sys.argv[0], run_name='__main__')"
    )
    return subprocess.run(
        [
            sys.executable,
            "-c",
            runner,
            str(SCRIPT),
            "--manifest",
            str(manifest),
            "--raw-dir",
            str(raw),
        ],
        capture_output=True,
        check=False,
        timeout=10,
    )


def test_cli_is_deterministic_and_emits_nothing_when_third_document_fails(write_corpus):
    markdown = (FIXTURES / "update.md").read_bytes()
    mdx = (FIXTURES / "troubleshooting.mdx").read_bytes()
    manifest, raw = write_corpus(
        ("z-first", "mdx", mdx),
        ("a-second", "md", markdown),
        ("m-third", "md", b"# Final\nFinal body\n"),
    )

    first = run_cli(manifest, raw)
    second = run_cli(manifest, raw)
    assert first.returncode == second.returncode == 0
    assert first.stderr == second.stderr == b""
    assert first.stdout == second.stdout

    records = [json.loads(line) for line in first.stdout.splitlines()]
    assert [record["document_id"] for record in records] == (
        ["z-first"] * 2 + ["a-second"] * 4 + ["m-third"]
    )
    assert records[0]["headings"] == [
        {"level": 1, "text": "Startup"},
        {"level": 3, "text": "Launch command"},
    ]
    assert records[0]["citation_url"] == f"{CITATIONS}z-first/"
    assert records[-1]["body_markdown"] == "Final body"

    (raw / "m-third.md").write_bytes(b"# Final\nAltered body\n")
    failed = run_cli(manifest, raw)

    assert failed.returncode != 0
    assert failed.stdout == b""
    assert b"m-third: checksum mismatch" in failed.stderr
