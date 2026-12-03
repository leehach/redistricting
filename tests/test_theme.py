"""
Tests for redistricting/metrics_gui/theme.py.

Run from the folder that holds ``redistricting/``:

    python -m pytest tests/test_theme.py

Uses Qt's offscreen platform so no window opens, and a temp settings file so the tests never
change the theme you actually picked in the app.
"""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5 import QtCore, QtGui, QtWidgets  # noqa: E402

from redistricting.metrics_gui import theme  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def settings(tmp_path, monkeypatch):
    s = QtCore.QSettings(str(tmp_path / "settings.ini"), QtCore.QSettings.IniFormat)
    monkeypatch.setattr(theme, "_settings", lambda: s)
    return s


def test_default_theme_exists():
    assert theme.DEFAULT in theme.THEMES


@pytest.mark.parametrize("name", list(theme.THEMES))
def test_every_color_is_valid(name):
    t = theme.THEMES[name]
    for color in vars(t).values():
        assert QtGui.QColor(color).isValid(), (name, color)


def test_mix_endpoints_and_middle():
    assert theme._mix("#000000", "#FFFFFF", 0).name() == "#000000"
    assert theme._mix("#000000", "#FFFFFF", 1).name() == "#ffffff"
    assert theme._mix("#000000", "#FFFFFF", 0.5).name() == "#808080"


def test_palette_uses_theme_colors(app):
    t = theme.THEMES["Dark Modern"]
    p = theme.palette(t)
    assert p.color(QtGui.QPalette.Window).name() == t.window.lower()
    assert p.color(QtGui.QPalette.Highlight).name() == t.select.lower()
    # disabled text is dimmer than normal text
    assert p.color(QtGui.QPalette.Disabled, QtGui.QPalette.Text) != p.color(QtGui.QPalette.Text)


def test_style_mentions_accent():
    t = theme.THEMES["Monokai"]
    assert t.accent in theme.style(t)


def test_saved_falls_back_to_default(settings):
    assert theme.saved() == theme.DEFAULT
    settings.setValue(theme.SETTING, "Not A Theme")
    assert theme.saved() == theme.DEFAULT


def test_apply_switches_and_remembers(app, settings):
    assert theme.apply(app, "Solarized Dark") == "Solarized Dark"
    assert theme.saved() == "Solarized Dark"
    assert app.palette().color(QtGui.QPalette.Window).name() == \
        theme.THEMES["Solarized Dark"].window.lower()


def test_apply_unknown_name_uses_saved_theme(app, settings):
    settings.setValue(theme.SETTING, "Abyss")
    assert theme.apply(app, "nope") == "Abyss"
