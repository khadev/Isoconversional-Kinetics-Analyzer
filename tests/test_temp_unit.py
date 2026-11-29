"""Temperature-unit auto-detection / toggle and the absolute-temperature guard on the heating rates."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from isokinetics import data_loader as D


def _t(*cols):
    return pd.DataFrame({f"T{i + 1}": c for i, c in enumerate(cols)})


# --------------------------------------------------------------------------- #
# detect_temperature_unit (no display needed)
# --------------------------------------------------------------------------- #
def test_detect_celsius_when_max_below_200():
    assert D.detect_temperature_unit(_t([25, 150], [30, 160], [35, 170], [40, 190])) == "C"


def test_detect_celsius_when_any_value_negative():
    assert D.detect_temperature_unit(_t([-5, 400], [0, 410], [1, 420], [2, 430])) == "C"


def test_detect_kelvin_otherwise():
    assert D.detect_temperature_unit(_t([300, 500], [310, 510], [320, 520], [330, 530])) == "K"


def test_detect_ignores_nan_alpha_and_empty_input():
    df = _t([300, np.nan], [310, 510], [320, 520], [330, 530])
    df.insert(0, "alpha", [0.1, 0.2])                     # alpha (<200) must not be mistaken for a temperature
    assert D.detect_temperature_unit(df) == "K"
    assert D.detect_temperature_unit(pd.DataFrame({"T1": [np.nan]})) == "K"
    assert D.detect_temperature_unit(pd.DataFrame({"alpha": [0.1]})) == "K"


# --------------------------------------------------------------------------- #
# GUI
# --------------------------------------------------------------------------- #
pytest.importorskip("tkinter")
pytest.importorskip("customtkinter")


def _display_available() -> bool:
    try:
        import tkinter as tk
        tk.Tk().destroy()
        return True
    except Exception:
        return False


gui = pytest.mark.skipif(not _display_available(), reason="No display available (run under Xvfb).")
OFFSET = 273.15


@pytest.fixture
def app():
    from isokinetics.gui import KineticsApp
    application = KineticsApp()
    yield application
    application.destroy()


def _write_processed(path, base):
    a = np.round(np.arange(0.01, 1.0, 0.01), 2)
    cols = [base + 10 * i + 80 * a for i in range(4)]       # 60..170 (C) or shifted
    pd.DataFrame(np.column_stack([a] + cols)).to_csv(path, sep="\t", header=False, index=False)


def _write_raw(path, base):
    a = np.linspace(0, 1, 99)
    cols = [base + 10 * i + 80 * a for i in range(4)]
    pd.DataFrame(np.column_stack(cols)).to_csv(path, sep="\t", header=False, index=False)


def _t_cols(df):
    return df[["T1", "T2", "T3", "T4"]].to_numpy()


@gui
def test_celsius_file_is_detected_and_converted_to_kelvin(app, tmp_path):
    f = tmp_path / "c.txt"
    _write_processed(f, 60.0)
    assert app.load_file(str(f)) is True
    assert app.current_temp_unit == "C" and app.temp_unit_button.get() == "\u00b0C"
    assert _t_cols(app.working_df).min() > 300 and _t_cols(app.working_df).max() < 450      # kelvin
    assert np.isclose(_t_cols(app.raw_df).min(), 60.0 + 80 * 0.01 + OFFSET)
    assert app.preview_tree.heading("T1")["text"] == "T\u2081 (K)"
    assert app.beta_unit_label.cget("text") == "\u00b0C/min"


@gui
def test_kelvin_file_is_left_alone(app, tmp_path):
    f = tmp_path / "k.txt"
    _write_processed(f, 400.0)
    app.load_file(str(f))
    assert app.current_temp_unit == "K" and app.temp_unit_button.get() == "K"
    assert np.isclose(_t_cols(app.raw_df).min(), 400.0 + 80 * 0.01)


@gui
def test_raw_celsius_file_is_converted_and_survives_change_alpha_step(app, tmp_path, monkeypatch):
    f = tmp_path / "raw.txt"
    _write_raw(f, 60.0)
    monkeypatch.setattr(app, "_ask_alpha_step", lambda *a, **k: (0.01, "interior"))
    assert app.load_file(str(f)) is True
    assert app.source_kind == "raw" and app.current_temp_unit == "C"
    assert _t_cols(app.working_df).min() > 300
    app._on_change_alpha_step()                                  # re-installs from the unconverted raw table
    assert app.current_temp_unit == "C" and _t_cols(app.working_df).min() > 300
    assert app.raw_df is app.working_df


@gui
def test_cancelled_raw_load_keeps_toggle_and_data(app, tmp_path, monkeypatch):
    k, c = tmp_path / "k.txt", tmp_path / "rawc.txt"
    _write_processed(k, 400.0)
    _write_raw(c, 60.0)
    app.load_file(str(k))
    before = app.working_df.copy()
    monkeypatch.setattr(app, "_ask_alpha_step", lambda *a, **k_: None)
    assert app.load_file(str(c)) is False
    assert app.current_temp_unit == "K" and app.temp_unit_button.get() == "K"
    pd.testing.assert_frame_equal(app.working_df, before)


@gui
def test_manual_toggle_converts_both_frames_without_drift(app, tmp_path):
    f = tmp_path / "k.txt"
    _write_processed(f, 400.0)
    app.load_file(str(f))
    original = app.working_df.copy()
    app.temp_unit_button.set("\u00b0C"); app._on_temp_unit_changed("\u00b0C")
    assert app.current_temp_unit == "C"
    assert np.allclose(_t_cols(app.working_df), _t_cols(original) + OFFSET)
    assert np.allclose(_t_cols(app.raw_df), _t_cols(original) + OFFSET)
    app.temp_unit_button.set("K"); app._on_temp_unit_changed("K")
    assert np.allclose(_t_cols(app.working_df), _t_cols(original), atol=1e-9)


@gui
def test_toggle_with_results_asks_and_clears_only_on_yes(app, tmp_path, monkeypatch):
    f = tmp_path / "k.txt"
    _write_processed(f, 400.0)
    app.load_file(str(f))
    app.results = {"KAS": {0.5: 100.0}}
    asked = []
    answers = iter([False, True])
    monkeypatch.setattr("isokinetics.gui.messagebox.askyesno", lambda *a, **k: asked.append(a[1]) or next(answers))
    before = app.working_df.copy()

    app._on_temp_unit_changed("\u00b0C")                            # No
    assert app.current_temp_unit == "K" and app.temp_unit_button.get() == "K"
    assert app.results and app.working_df.equals(before)

    app._on_temp_unit_changed("\u00b0C")                            # Yes
    assert app.current_temp_unit == "C" and app.results == {}
    assert asked == ["Changing the unit will reset your results. Continue?"] * 2


@gui
def test_toggle_is_locked_for_instrument_imports_and_while_running(app):
    def state():                                  # CTkSegmentedButton has no cget("state"): ask its segments
        return {b.cget("state") for b in app.temp_unit_button._buttons_dict.values()}

    app.source_kind = "instrument"
    app._update_temp_unit_state()
    assert state() == {"disabled"}
    app.source_kind = "processed"
    app._set_running_state(True)
    assert state() == {"disabled"}
    app._set_running_state(False)
    assert state() == {"normal"}


@gui
def test_beta_entry_over_150_turns_red_and_shows_warning(app):
    from isokinetics.gui import BETA_TEMP_WARNING, _c
    e = app.beta_entries[0]
    e.delete(0, "end"); e.insert(0, "300")
    app._validate_beta_entry(e)
    assert e.cget("border_color") == _c("bad")
    assert BETA_TEMP_WARNING in app.beta_warning_label.cget("text")
    e.delete(0, "end"); e.insert(0, "5")
    app._validate_beta_entry(e)
    assert e.cget("border_color") == _c("border") and app.beta_warning_label.cget("text") == ""


@gui
def test_run_with_absolute_temperature_as_beta_asks_first(app, tmp_path, monkeypatch):
    f = tmp_path / "k.txt"
    _write_processed(f, 400.0)
    app.load_file(str(f))
    for entry, v in zip(app.beta_entries, ("5", "10", "20", "300")):
        entry.delete(0, "end"); entry.insert(0, v)
    asked = []
    answers = iter([False, True])
    monkeypatch.setattr("isokinetics.gui.messagebox.askyesno", lambda *a, **k: asked.append(a[1]) or next(answers))
    started = []
    monkeypatch.setattr(app, "_run_analysis_worker", lambda *a: started.append(a))

    app._on_run_analysis()                                        # No -> nothing starts
    assert not app.is_running and not started
    app._on_run_analysis()                                        # Yes -> proceeds
    app._analysis_thread.join(timeout=2)
    assert started and asked[0] == ("Warning: You entered a heating rate of 300. This looks like an "
                                    "absolute temperature. Are you sure you want to proceed?")
    app._set_running_state(False)


@gui
def test_normal_rates_do_not_trigger_the_question(app, tmp_path, monkeypatch):
    f = tmp_path / "k.txt"
    _write_processed(f, 400.0)
    app.load_file(str(f))
    monkeypatch.setattr("isokinetics.gui.messagebox.askyesno", lambda *a, **k: pytest.fail("must not ask"))
    monkeypatch.setattr(app, "_run_analysis_worker", lambda *a: None)
    app._on_run_analysis()
    app._analysis_thread.join(timeout=2)
    app._set_running_state(False)
