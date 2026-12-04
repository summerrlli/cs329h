"""Regression checks for the course report's public replay entry point."""

from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest


REPRODUCTION = Path(__file__).resolve().parents[1] / "course-reproduction"


@pytest.fixture
def replay(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(REPRODUCTION))
    main = runpy.run_path(str(REPRODUCTION / "reproduce.py"))["main"]
    root = tmp_path / "package"
    root.mkdir()
    monkeypatch.setitem(main.__globals__, "ROOT", root)
    return main, root


@pytest.mark.parametrize("folder", ("core/data", "expected-publication", "revision", "supplement"))
def test_reject_packaged_output_directory(replay, monkeypatch, folder):
    main, root = replay
    output = root / folder
    monkeypatch.setattr(sys, "argv", ["reproduce.py", "--output-dir", str(output)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert not output.exists()


def test_failed_supplement_validation_preserves_previous_outputs(replay, monkeypatch, tmp_path):
    main, _ = replay
    output = tmp_path / "generated"
    reports = output / "replayed"
    reports.mkdir(parents=True)
    example = reports / "pilot.json"
    example.write_text("previous report")
    table = output / "main_table.tex"
    table.write_text("previous table")

    def fake_core(command, *, check):
        assert check
        destination = Path(command[-1])
        destination.mkdir()
        (destination / example.name).write_text("new report")

    def invalid_supplement(_):
        raise ValueError("Invalid checksum")

    namespace = main.__globals__
    monkeypatch.setitem(namespace, "subprocess", SimpleNamespace(run=fake_core))
    monkeypatch.setitem(namespace, "main_table", lambda _: "new table")
    monkeypatch.setitem(namespace, "summarize_answer_mass", invalid_supplement)
    monkeypatch.setattr(sys, "argv", ["reproduce.py", "--output-dir", str(output)])

    with pytest.raises(ValueError, match="Invalid checksum"):
        main()
    assert example.read_text() == "previous report"
    assert table.read_text() == "previous table"
    assert sorted(item.name for item in output.iterdir()) == [table.name, reports.name]
