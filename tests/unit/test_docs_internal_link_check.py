from __future__ import annotations

from pathlib import Path

from scripts.quality import docs_internal_link_check


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_pass_when_relative_file_link_exists(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    _write(tmp_path / "docs" / "source.md", "[Target](target.md)\n")
    _write(tmp_path / "docs" / "target.md", "# Target\n")
    monkeypatch.chdir(tmp_path)

    exit_code = docs_internal_link_check.main(["--paths", "docs/source.md"])

    assert exit_code == 0
    assert capsys.readouterr().out.strip().splitlines() == [
        "STATUS: PASS",
        "checked_files: 1",
        "checked_links: 1",
        "broken_links: 0",
    ]


def test_fail_when_target_file_missing(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    _write(tmp_path / "docs" / "source.md", "[Missing](missing.md)\n")
    monkeypatch.chdir(tmp_path)

    exit_code = docs_internal_link_check.main(["--paths", "docs/source.md"])

    assert exit_code == 1
    assert capsys.readouterr().out.strip().splitlines() == [
        "STATUS: FAIL",
        "checked_files: 1",
        "checked_links: 1",
        "broken_links: 1",
        "BROKEN: docs/source.md -> missing.md",
    ]


def test_pass_when_anchor_heading_exists(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    _write(tmp_path / "docs" / "source.md", "[Section](target.md#section-one-two)\n")
    _write(tmp_path / "docs" / "target.md", "## Section: One / Two\n")
    monkeypatch.chdir(tmp_path)

    exit_code = docs_internal_link_check.main(["--paths", "docs/source.md"])

    assert exit_code == 0
    assert capsys.readouterr().out.strip().splitlines() == [
        "STATUS: PASS",
        "checked_files: 1",
        "checked_links: 1",
        "broken_links: 0",
    ]


def test_fail_when_anchor_missing(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    _write(tmp_path / "docs" / "source.md", "[Section](target.md#not-there)\n")
    _write(tmp_path / "docs" / "target.md", "## Existing Heading\n")
    monkeypatch.chdir(tmp_path)

    exit_code = docs_internal_link_check.main(["--paths", "docs/source.md"])

    assert exit_code == 1
    assert capsys.readouterr().out.strip().splitlines() == [
        "STATUS: FAIL",
        "checked_files: 1",
        "checked_links: 1",
        "broken_links: 1",
        "BROKEN: docs/source.md -> target.md#not-there",
    ]


def test_ignore_external_links(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    _write(
        tmp_path / "docs" / "source.md",
        "\n".join(
            [
                "[Web](https://example.com)",
                "[Mail](mailto:test@example.com)",
                "[Phone](tel:+123456)",
            ]
        )
        + "\n",
    )
    monkeypatch.chdir(tmp_path)

    exit_code = docs_internal_link_check.main(["--paths", "docs/source.md"])

    assert exit_code == 0
    assert capsys.readouterr().out.strip().splitlines() == [
        "STATUS: PASS",
        "checked_files: 1",
        "checked_links: 0",
        "broken_links: 0",
    ]


def test_paths_mode_bypasses_recursive_discovery(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    _write(tmp_path / "docs" / "included.md", "[Ok](target.md)\n")
    _write(tmp_path / "docs" / "target.md", "# Target\n")
    _write(tmp_path / "docs" / "nested" / "broken.md", "[Missing](missing.md)\n")

    def _fail_discovery(_: Path) -> list[Path]:
        raise AssertionError("recursive discovery must be skipped when --paths is used")

    monkeypatch.setattr(docs_internal_link_check, "_discover_markdown_files", _fail_discovery)
    monkeypatch.chdir(tmp_path)

    exit_code = docs_internal_link_check.main(["--paths", "docs/included.md"])

    assert exit_code == 0
    assert capsys.readouterr().out.strip().splitlines() == [
        "STATUS: PASS",
        "checked_files: 1",
        "checked_links: 1",
        "broken_links: 0",
    ]


def test_docs_root_override_scans_custom_directory(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    _write(tmp_path / "documentation" / "source.md", "[Target](target.md)\n")
    _write(tmp_path / "documentation" / "target.md", "# Target\n")
    monkeypatch.chdir(tmp_path)

    exit_code = docs_internal_link_check.main(["--docs-root", "documentation"])

    assert exit_code == 0
    assert capsys.readouterr().out.strip().splitlines() == [
        "STATUS: PASS",
        "checked_files: 2",
        "checked_links: 1",
        "broken_links: 0",
    ]
