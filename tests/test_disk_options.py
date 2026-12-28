"""--ignore-disk and --disk-path: size a library on another drive (#339)."""

import json
from io import StringIO
from types import SimpleNamespace

import pytest
from rich.console import Console
from typer import Exit
from typer.testing import CliRunner

from whichllm.cli import app
from whichllm.cli_validation import _apply_disk_options, _validate_disk_flags
from whichllm.engine.types import CompatibilityResult
from whichllm.hardware.types import HardwareInfo
from whichllm.models.types import ModelInfo

_GiB = 1024**3


def _hw(**changes) -> HardwareInfo:
    fields = dict(
        cpu_name="CPU",
        cpu_cores=1,
        ram_bytes=16 * _GiB,
        ram_bandwidth_gbps=40.0,
        disk_free_bytes=100 * _GiB,
        os="linux",
    )
    fields.update(changes)
    return HardwareInfo(**fields)


def _shown(hardware: HardwareInfo, monkeypatch) -> str:
    from whichllm.output import _console as console_mod
    from whichllm.output import display as display_mod

    buf = StringIO()
    monkeypatch.setattr(
        console_mod, "console", Console(file=buf, force_terminal=False, width=200)
    )
    display_mod.display_hardware(hardware)
    return " ".join(buf.getvalue().split())


def test_ignore_disk_drops_the_figure_and_flags_it():
    hw = _hw()

    _apply_disk_options(hw, ignore_disk=True)

    assert hw.disk_free_bytes == 0
    assert hw.disk_ignored is True
    assert hw.disk_path is None


def test_disk_path_remeasures_and_records_the_path(tmp_path):
    hw = _hw()

    _apply_disk_options(hw, disk_path=str(tmp_path))

    assert hw.disk_free_bytes > 0
    assert hw.disk_path == str(tmp_path)
    assert hw.disk_ignored is False


def test_full_volume_is_not_reported_as_unreadable(monkeypatch):
    # detect_disk_free_bytes() returns 0 for both "cannot read" and "no space
    # left", so the two have to be told apart before the message is chosen.
    buf = StringIO()
    monkeypatch.setattr(
        "whichllm.cli_hardware.console",
        Console(file=buf, force_terminal=False, width=200),
    )
    monkeypatch.setattr(
        "whichllm.cli_hardware.shutil.disk_usage",
        lambda path: SimpleNamespace(free=0),
    )

    with pytest.raises(Exit):
        _apply_disk_options(_hw(), disk_path="/mnt/models")

    shown = " ".join(buf.getvalue().split())
    assert "No free space left at '/mnt/models'" in shown
    assert "Could not read" not in shown


def test_flags_are_mutually_exclusive():
    with pytest.raises(Exit):
        _validate_disk_flags(True, "/tmp")


def test_missing_path_is_refused(tmp_path):
    # A path that cannot be read would return 0, and 0 turns the fit check off.
    with pytest.raises(Exit):
        _validate_disk_flags(False, str(tmp_path / "nope"))


def test_no_flags_keep_the_default():
    assert _validate_disk_flags(False, None) is None


def test_empty_path_is_refused():
    # An empty value, say from a shell variable that expanded empty, would
    # otherwise fall back to the home volume without saying so.
    with pytest.raises(Exit):
        _validate_disk_flags(False, "")


def test_empty_path_with_ignore_disk_is_refused():
    # The empty check has to come before the mutual-exclusion one, or this
    # pair passes without the documented error.
    with pytest.raises(Exit):
        _validate_disk_flags(True, "")


def test_tilde_is_expanded(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "models").mkdir()

    assert _validate_disk_flags(False, "~/models") == str(tmp_path / "models")


def test_windows_drive_path_is_measured_verbatim(monkeypatch):
    # #339 came from a setup where the models live on D:. A drive path carries
    # no ~ to expand, and posix normalisation would rewrite it, so it has to
    # reach the measurement exactly as the user typed it.
    seen = {}
    free = 512 * _GiB

    def fake_exists(path):
        seen["exists"] = path
        return True

    def fake_disk_usage(path):
        seen["measured"] = path
        return SimpleNamespace(free=free)

    monkeypatch.setattr("whichllm.cli_options.os.path.exists", fake_exists)
    monkeypatch.setattr("whichllm.hardware.memory.shutil.disk_usage", fake_disk_usage)

    resolved = _validate_disk_flags(False, r"D:\models")
    hw = _hw()
    _apply_disk_options(hw, disk_path=resolved)

    assert resolved == r"D:\models"
    assert seen["exists"] == r"D:\models"
    assert seen["measured"] == r"D:\models"
    assert hw.disk_path == r"D:\models"
    assert hw.disk_free_bytes == free


def test_windows_drive_root_that_cannot_be_read_is_refused(monkeypatch):
    # disk_usage raises for a drive that is not ready, detect_disk_free_bytes
    # turns that into 0, and 0 is the value that switches the filter off.
    def fake_disk_usage(path):
        raise OSError("drive not ready")

    monkeypatch.setattr("whichllm.hardware.memory.shutil.disk_usage", fake_disk_usage)
    hw = _hw()

    with pytest.raises(Exit):
        _apply_disk_options(hw, disk_path="D:\\")

    assert hw.disk_free_bytes == 100 * _GiB
    assert hw.disk_path is None


def test_panel_names_a_windows_volume(monkeypatch):
    shown = _shown(_hw(disk_path=r"D:\models", disk_free_bytes=900 * _GiB), monkeypatch)

    assert r"Disk free: 900.0 GB (at D:\models)" in shown


def test_a_drive_root_is_shown_as_typed(monkeypatch):
    # Rich doubles a trailing backslash when it escapes, so "D:\\" came out as
    # "D:\\\\" in the panel, and repr() did the same in the errors.
    shown = _shown(_hw(disk_path="D:\\", disk_free_bytes=900 * _GiB), monkeypatch)
    assert "Disk free: 900.0 GB (at D:\\)" in shown

    buf = StringIO()
    monkeypatch.setattr(
        "whichllm.cli_options.console",
        Console(file=buf, force_terminal=False, width=200),
    )
    with pytest.raises(Exit):
        _validate_disk_flags(False, r"Q:\models\[old]")
    assert r"--disk-path 'Q:\models\[old]' does not exist." in buf.getvalue()


def test_panel_names_the_measured_volume(monkeypatch):
    shown = _shown(
        _hw(disk_path="/mnt/models", disk_free_bytes=900 * _GiB), monkeypatch
    )

    assert "Disk free: 900.0 GB (at /mnt/models)" in shown


def test_panel_escapes_brackets_in_the_path(monkeypatch):
    # Rich reads [...] as markup, so an unescaped path raised MarkupError
    # instead of showing the panel.
    shown = _shown(
        _hw(disk_path="/mnt/[backup]/models", disk_free_bytes=900 * _GiB), monkeypatch
    )

    assert "Disk free: 900.0 GB (at /mnt/[backup]/models)" in shown


def test_panel_says_the_check_was_skipped(monkeypatch):
    shown = _shown(_hw(disk_ignored=True, disk_free_bytes=0), monkeypatch)

    assert "Disk free: skipped (--ignore-disk)" in shown


def test_hardware_json_carries_the_flags(monkeypatch):
    monkeypatch.setattr("whichllm.hardware.detector.detect_hardware", lambda: _hw())
    monkeypatch.setattr(
        "whichllm.hardware.ram_measure.measure_ram_bandwidth_gbps",
        lambda *_args, **_kwargs: 40.0,
    )

    result = CliRunner().invoke(app, ["hardware", "--ignore-disk", "--json"])

    assert result.exit_code == 0, result.output
    hardware = json.loads(result.output)["hardware"]
    assert hardware["disk_ignored"] is True
    assert hardware["disk_free_bytes"] == 0
    assert hardware["disk_path"] is None


def test_main_applies_the_disk_flags_before_ranking(monkeypatch):
    model = ModelInfo(
        id="org/Test-7B",
        family_id="test-7b",
        name="Test-7B",
        parameter_count=7_000_000_000,
        downloads=1,
        likes=1,
        published_at="2026-01-01T00:00:00.000Z",
    )
    captured = {}

    def fake_rank_models(models, hardware, **kwargs):
        captured["hardware"] = hardware
        return [
            CompatibilityResult(
                model=model,
                gguf_variant=None,
                can_run=True,
                vram_required_bytes=4 * _GiB,
                vram_available_bytes=8 * _GiB,
                fit_type="full_gpu",
                quality_score=80.0,
            )
        ]

    monkeypatch.setattr("whichllm.hardware.detector.detect_hardware", lambda: _hw())
    monkeypatch.setattr("whichllm.models.cache.load_cache", lambda **_kwargs: [])
    monkeypatch.setattr("whichllm.models.benchmark.load_benchmark_cache", lambda: {})
    monkeypatch.setattr("whichllm.engine.ranker.rank_models", fake_rank_models)
    monkeypatch.setattr(
        "whichllm.output.display.display_hardware", lambda hardware: None
    )
    monkeypatch.setattr(
        "whichllm.output.display.display_ranking", lambda results, **kwargs: None
    )

    result = CliRunner().invoke(app, ["--disk-path", "/tmp"])

    assert result.exit_code == 0, result.output
    assert captured["hardware"].disk_path == "/tmp"
    assert captured["hardware"].disk_ignored is False


def test_disk_flag_before_the_hardware_command_is_refused():
    # Options before a command belong to the ranking, so without this the
    # subcommand measured the home volume with no warning: #339 again.
    result = CliRunner().invoke(app, ["--disk-path", "/tmp", "hardware", "--json"])

    assert result.exit_code != 0
    assert "goes after the command: whichllm hardware --disk-path" in result.output


def test_ignore_disk_before_a_command_without_the_option_is_refused():
    result = CliRunner().invoke(app, ["--ignore-disk", "engines"])

    assert result.exit_code != 0
    assert "whichllm engines has no --ignore-disk" in result.output


def test_run_does_not_take_the_disk_flags():
    # The issue scopes the flags to detection and recommendations; run keeps
    # its own model lookup, cache and download flow.
    result = CliRunner().invoke(app, ["run", "--ignore-disk"])

    assert result.exit_code != 0
