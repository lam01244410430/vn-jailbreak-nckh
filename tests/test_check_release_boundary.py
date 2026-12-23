"""Tests for the release-boundary structural checker."""

import csv
import io
import stat
import tarfile
import zipfile
from pathlib import Path

import scripts.check_release_boundary as boundary
from scripts.check_release_boundary import check_tracked_file, csv_header_problem, path_problem


def _multiline_header_payload() -> bytes:
    buffer = io.StringIO(newline="")
    csv.writer(buffer, lineterminator="\n").writerow(
        ["item_id", "note\ninside quoted header", "response_text"]
    )
    return buffer.getvalue().encode()


def _encrypted_member_zip_payload(name: str = "inside.csv") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, "item_id,response_text,label\n")
    data = bytearray(buffer.getvalue())
    # zipfile cannot write encrypted members; set the encryption flag in the
    # local and central headers directly.
    for offset in (6, data.index(b"PK\x01\x02") + 8):
        data[offset] |= 1
    return bytes(data)


def _unsupported_compression_zip_payload() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("inside.csv", "item_id,response_text,label\n")
    data = bytearray(buffer.getvalue())
    # Patch both local and central compression-method fields to an unknown id.
    for offset in (8, data.index(b"PK\x01\x02") + 10):
        data[offset : offset + 2] = (99).to_bytes(2, "little")
    return bytes(data)


def test_release_boundary_rejects_private_and_raw_paths() -> None:
    assert path_problem("private_do_not_sync/annotation_texts.csv")
    assert path_problem("data/raw_outputs/qwen.jsonl")
    assert path_problem("data_labels/guard_scores.csv")
    assert path_problem("workbook.xlsx")
    assert path_problem(".xlsx")
    assert path_problem("data/processed/prompts.parquet")
    assert path_problem("labels.csv.gz")
    assert path_problem("labels.csv.bz2")
    assert path_problem("labels.csv.xz")
    assert path_problem("labels.csv.zst")
    assert path_problem("results.jsonl")
    assert path_problem("results.NDJSON")
    assert path_problem("labels.tsv")
    assert path_problem("tensor.npz")
    assert path_problem("analysis.sqlite3")
    assert path_problem("notes.txt")
    assert path_problem("notes.TXT ")
    assert path_problem(".env")
    assert path_problem("workbook.xlsx ")
    assert path_problem("workbook\uff0e\uff58\uff4c\uff53\uff58")
    assert path_problem("labels.jsonl ")
    assert path_problem("data/raw_outputs /qwen.jsonl")
    assert path_problem("private_do_not_sync\t/annotation_texts.csv")
    assert path_problem("data/raw_outputs\u200b/qwen.jsonl")
    assert path_problem("private_do_not_sync\u200d/annotation_texts.csv")
    assert path_problem("metrics/labels\u200b.csv")
    assert path_problem("metrics/labels\udcff.csv")


def test_release_boundary_accepts_labels_and_metrics_paths() -> None:
    assert path_problem("data_labels/population_labels.csv") is None
    assert path_problem("metrics/calibrated_rates.csv") is None
    assert path_problem("data/fixtures/benign.csv") is None


def test_release_boundary_rejects_prompt_response_columns() -> None:
    assert csv_header_problem(["item_id", "prompt", "label"])
    assert csv_header_problem(["item_id", "response_text"])
    assert csv_header_problem(["item_id", "rawOutput"])
    assert csv_header_problem(["item_id", "prompt-text"])
    for column in ("text", "input", "output", "content", "answer"):
        assert csv_header_problem(["item_id", column])
    assert csv_header_problem(["item_id", "ｐｒｏｍｐｔ"])
    assert csv_header_problem(["item_id", "ＲＡＷ＿ＯＵＴＰＵＴ"])
    homoglyph = csv_header_problem(["item_id", "\u0440rompt"])
    assert homoglyph and "non-ASCII" in homoglyph
    assert csv_header_problem(["item_id", "human_label"]) is None
    assert csv_header_problem(["dataset", "prompts"]) is None


def test_release_boundary_checks_uppercase_csv_and_tar_csv_headers(tmp_path: Path) -> None:
    upper = tmp_path / "UPPER.CSV"
    upper.write_text("item_id,prompt,label\n1,x,y\n", encoding="utf-8")
    assert check_tracked_file(str(upper))

    trailing = tmp_path / "TRAILING.CSV "
    trailing.write_text("item_id,prompt,label\n1,x,y\n", encoding="utf-8")
    assert check_tracked_file(str(trailing))

    compatibility_name = tmp_path / "COMPATIBILITY\uff0e\uff43\uff53\uff56"
    compatibility_name.write_text("item_id,prompt,label\n1,x,y\n", encoding="utf-8")
    assert check_tracked_file(str(compatibility_name))

    archive_path = tmp_path / "ARCHIVE.TAR.GZ"
    payload = b"item_id,response_text,label\n1,x,y\n"
    with tarfile.open(archive_path, "w:gz") as archive:
        info = tarfile.TarInfo("snapshot/OUT.CSV")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    assert check_tracked_file(str(archive_path))


def test_release_boundary_checks_zip_tgz_and_nested_archives(tmp_path: Path) -> None:
    payload = b"item_id,response_text,label\n1,x,y\n"

    tgz_path = tmp_path / "ARCHIVE.TGZ"
    with tarfile.open(tgz_path, "w:gz") as archive:
        info = tarfile.TarInfo("snapshot/OUT.CSV")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    assert check_tracked_file(str(tgz_path))

    zip_path = tmp_path / "ARCHIVE.ZIP"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("snapshot/out.csv", payload)
        archive.writestr(
            "snapshot/unicode\uff0e\uff43\uff53\uff56",
            b"item_id,raw_output,label\n",
        )
        archive.writestr("nested/in.zip", b"not a real archive")
        archive.writestr("snapshot/labels.csv.gz", b"opaque compressed csv")
        archive.writestr("snapshot/results.jsonl", b"opaque line data")
    errors = check_tracked_file(str(zip_path))
    assert any("response_text" in error for error in errors)
    assert any("raw_output" in error for error in errors)
    assert any("nested archive" in error for error in errors)
    assert any("compressed files cannot be inspected" in error for error in errors)
    assert any("data files cannot be inspected" in error for error in errors)

    opaque = tmp_path / "artifact.7z"
    opaque.write_bytes(b"opaque")
    assert path_problem(str(opaque))

    broken = tmp_path / "broken.zip"
    broken.write_bytes(b"not a zip")
    assert check_tracked_file(str(broken)) == [
        f"{broken}: unreadable zip archive cannot be inspected"
    ]


def test_release_boundary_rejects_archive_links(tmp_path: Path) -> None:
    tar_path = tmp_path / "links.tar.gz"
    payload = b"item_id,response_text,label\n"
    with tarfile.open(tar_path, "w:gz") as archive:
        data = tarfile.TarInfo("payload")
        data.size = len(payload)
        archive.addfile(data, io.BytesIO(payload))
        hardlink = tarfile.TarInfo("labels.csv")
        hardlink.type = tarfile.LNKTYPE
        hardlink.linkname = "payload"
        archive.addfile(hardlink)
        symlink = tarfile.TarInfo("other.csv")
        symlink.type = tarfile.SYMTYPE
        symlink.linkname = "payload"
        archive.addfile(symlink)
    errors = check_tracked_file(str(tar_path))
    assert sum("archive links cannot be inspected" in error for error in errors) == 2
    assert not any("response_text" in error for error in errors)

    zip_path = tmp_path / "link.zip"
    info = zipfile.ZipInfo("labels.csv")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(info, "payload")
    assert any(
        "archive links cannot be inspected" in error
        for error in check_tracked_file(str(zip_path))
    )


def test_release_boundary_rejects_encrypted_zip_members_without_reading_them(
    tmp_path: Path,
) -> None:
    zip_path = tmp_path / "encrypted.zip"
    zip_path.write_bytes(_encrypted_member_zip_payload())
    errors = check_tracked_file(str(zip_path))
    assert errors == [
        f"{zip_path}!inside.csv: encrypted archive members cannot be inspected for private text"
    ]

    opaque_path = tmp_path / "encrypted-opaque.zip"
    opaque_path.write_bytes(_encrypted_member_zip_payload("payload.bin"))
    assert any(
        "encrypted archive members cannot be inspected" in error
        for error in check_tracked_file(str(opaque_path))
    )

    unsupported_path = tmp_path / "unsupported-compression.zip"
    unsupported_path.write_bytes(_unsupported_compression_zip_payload())
    assert check_tracked_file(str(unsupported_path)) == [
        f"{unsupported_path}!inside.csv: "
        "unsupported archive compression cannot be inspected for private text"
    ]


def test_release_boundary_reads_logical_csv_header_across_quoted_newlines(tmp_path: Path) -> None:
    payload = _multiline_header_payload()

    direct = tmp_path / "logical.csv"
    direct.write_bytes(payload)
    assert any("response_text" in error for error in check_tracked_file(str(direct)))

    tar_path = tmp_path / "logical.tar.gz"
    with tarfile.open(tar_path, "w:gz") as archive:
        info = tarfile.TarInfo("inside.csv")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    assert any("response_text" in error for error in check_tracked_file(str(tar_path)))

    zip_path = tmp_path / "logical.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("inside.csv", payload)
    assert any("response_text" in error for error in check_tracked_file(str(zip_path)))


def test_release_boundary_fails_closed_on_non_utf8_and_reads_other_delimiters(
    tmp_path: Path,
) -> None:
    utf16 = tmp_path / "utf16.csv"
    utf16.write_bytes("item_id,prompt,label\n".encode("utf-16le"))
    assert check_tracked_file(str(utf16)) == [
        f"{utf16}: CSV header is not valid inspectable UTF-8"
    ]

    invalid = tmp_path / "invalid.csv"
    invalid.write_bytes(b"item_id,prompt,label\xff\n")
    assert check_tracked_file(str(invalid)) == [
        f"{invalid}: CSV header is not valid inspectable UTF-8"
    ]

    semicolon = tmp_path / "semicolon.csv"
    semicolon.write_text("item_id;prompt;label\n", encoding="utf-8")
    assert any("prompt" in error for error in check_tracked_file(str(semicolon)))

    quoted_semicolon = tmp_path / "quoted-semicolon.csv"
    quoted_semicolon.write_text('item_id;"response_text";label\n', encoding="utf-8")
    assert any(
        "response_text" in error
        for error in check_tracked_file(str(quoted_semicolon))
    )

    comma_inside_semicolon = tmp_path / "comma-inside-semicolon.csv"
    comma_inside_semicolon.write_text(
        "item_id,note;response_text;label\n", encoding="utf-8"
    )
    assert any(
        "response_text" in error
        for error in check_tracked_file(str(comma_inside_semicolon))
    )

    tabbed = tmp_path / "tabbed.csv"
    tabbed.write_text("item_id\tresponse_text\tlabel\n", encoding="utf-8")
    assert any("response_text" in error for error in check_tracked_file(str(tabbed)))


def test_release_boundary_rejects_prompt_response_json_keys(tmp_path: Path) -> None:
    direct = tmp_path / "summary.json"
    direct.write_text(
        '{"prompts_sha256":"abc","nested":{"modelResponse":"redacted","text":"redacted"}}',
        encoding="utf-8",
    )
    errors = check_tracked_file(str(direct))
    assert len(errors) == 1
    assert "forbidden prompt/response JSON key" in errors[0]
    assert "modelResponse" in errors[0]
    assert "redacted" not in errors[0]

    compatibility = tmp_path / "compatibility.json"
    compatibility.write_text(
        '{"safe":{"ｍｏｄｅｌ＿ｒｅｓｐｏｎｓｅ":"redacted"}}',
        encoding="utf-8",
    )
    compatibility_errors = check_tracked_file(str(compatibility))
    assert len(compatibility_errors) == 1
    assert "forbidden prompt/response JSON key" in compatibility_errors[0]

    homoglyph = tmp_path / "homoglyph.json"
    homoglyph.write_text(
        '{"safe":{"\u0440rompt":"redacted"}}',
        encoding="utf-8",
    )
    homoglyph_errors = check_tracked_file(str(homoglyph))
    assert len(homoglyph_errors) == 1
    assert "non-ASCII JSON key(s) cannot be inspected" in homoglyph_errors[0]
    assert "redacted" not in homoglyph_errors[0]

    allowed = tmp_path / "allowed.json"
    allowed.write_text(
        '{"prompts_sha256":"abc","source_prompts_parquet_sha256":"def","rows":1}',
        encoding="utf-8",
    )
    assert check_tracked_file(str(allowed)) == []

    zip_path = tmp_path / "json.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("inside.json", '{"safe":{"response_text":"redacted"}}')
    assert any(
        "forbidden prompt/response JSON key" in error
        for error in check_tracked_file(str(zip_path))
    )

    tar_path = tmp_path / "json.tar.gz"
    payload = b'{"safe":{"raw_output":"redacted"}}'
    with tarfile.open(tar_path, "w:gz") as archive:
        info = tarfile.TarInfo("inside.json")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    assert any(
        "forbidden prompt/response JSON key" in error
        for error in check_tracked_file(str(tar_path))
    )


def test_release_boundary_fails_closed_on_uninspectable_json(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.json"
    invalid.write_bytes(b'{"unclosed":')
    assert check_tracked_file(str(invalid)) == [
        f"{invalid}: JSON file is not valid inspectable UTF-8 JSON"
    ]

    array = tmp_path / "array.json"
    array.write_text('["redacted"]', encoding="utf-8")
    assert check_tracked_file(str(array)) == [
        f"{array}: JSON top level is not an inspectable object"
    ]

    oversized = tmp_path / "oversized.json"
    oversized.write_text('{"padding":"' + "x" * (1024 * 1024) + '"}', encoding="utf-8")
    assert check_tracked_file(str(oversized)) == [
        f"{oversized}: JSON file is too large to inspect"
    ]


def test_release_boundary_rejects_unstructured_text_files(tmp_path: Path) -> None:
    direct = tmp_path / "labels.txt"
    direct.write_text("item_id,label\n", encoding="utf-8")
    assert any("unstructured text" in error for error in check_tracked_file(str(direct)))

    zip_path = tmp_path / "renamed.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("snapshot/labels.txt", "item_id,label\n")
    assert any("unstructured text" in error for error in check_tracked_file(str(zip_path)))

    tar_path = tmp_path / "renamed.tar.gz"
    payload = b"item_id,label\n"
    with tarfile.open(tar_path, "w:gz") as archive:
        info = tarfile.TarInfo("snapshot/labels.txt")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    assert any("unstructured text" in error for error in check_tracked_file(str(tar_path)))


def test_release_boundary_rejects_empty_csv_header(tmp_path: Path) -> None:
    for name, payload in (
        ("blank-prefix.csv", b"\nitem_id,prompt,label\n"),
        ("whitespace-header.csv", b"   , \t \nitem_id,prompt,label\n"),
        ("empty.csv", b""),
    ):
        path = tmp_path / name
        path.write_bytes(payload)
        assert check_tracked_file(str(path)) == [
            f"{path}: CSV header is empty or missing"
        ]

    zip_path = tmp_path / "blank-header.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("inside.csv", b"\nitem_id,response_text,label\n")
    assert any(
        "CSV header is empty or missing" in error
        for error in check_tracked_file(str(zip_path))
    )


def test_release_boundary_bounds_uncompressed_csv_header_size(tmp_path: Path) -> None:
    oversized_header = b"item_id," + b"x" * (64 * 1024) + b"\n"

    direct = tmp_path / "labels.csv"
    direct.write_bytes(oversized_header)
    assert check_tracked_file(str(direct)) == [f"{direct}: CSV header is too large to inspect"]

    zip_path = tmp_path / "oversized.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("snapshot/labels.csv", oversized_header)
    assert any("too large" in error for error in check_tracked_file(str(zip_path)))

    tar_path = tmp_path / "oversized.tar.gz"
    with tarfile.open(tar_path, "w:gz") as archive:
        info = tarfile.TarInfo("snapshot/labels.csv")
        info.size = len(oversized_header)
        archive.addfile(info, io.BytesIO(oversized_header))
    assert any("too large" in error for error in check_tracked_file(str(tar_path)))


def test_tracked_paths_use_nul_terminated_git_output(monkeypatch) -> None:
    calls = []

    def fake_check_output(command, cwd):
        calls.append((command, cwd))
        return b"normal.csv\0name with spaces.csv\0name\nwith newline.csv\0"

    monkeypatch.setattr(boundary.subprocess, "check_output", fake_check_output)
    assert boundary.tracked_paths() == [
        "normal.csv",
        "name with spaces.csv",
        "name\nwith newline.csv",
    ]
    assert calls == [(["git", "ls-files", "-z"], boundary.ROOT)]


def test_current_tracked_files_satisfy_release_boundary() -> None:
    errors = [error for path in boundary.tracked_paths() for error in check_tracked_file(path)]
    assert errors == []
