"""End-to-end-Smoke-Test über Streamlits AppTest: Standard, jeder Regler an jedem Wert, der Live-Knopf, Fehlerfreiheit. Jeder Lauf der App liest nur vorgerechnete Daten, außer dem Knopf."""

import os
import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import msv_constants as C
import msv_evaluation as Ev

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "600"))


def _frisch() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _texte(at):
    return " ".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [i.value for i in at.info] + [w.value for w in at.warning])


def test_standard_zeigt_kernbotschaft_grenze_und_beide_urteile():
    at = _frisch()
    t = _texte(at)
    assert "Wie weit man vorausschauen sollte" in t and "Was du hier siehst und was nicht" in t
    assert "Gruppengröße 4" in t and "Orakel-Start" in t                      # Urteil unter den vier Kurven
    assert "Weg 20, mit Rutschen" in t                                     # Urteil unter dem Gang
    assert len(at.dataframe) >= 6


@pytest.mark.parametrize("gs", C.GRUPPEN)
@pytest.mark.parametrize("v0", C.STARTS)
def test_jede_gruppe_mit_jedem_start(gs, v0):
    at = _frisch()
    at.select_slider(key="gruppe").set_value(gs)
    at.select_slider(key="start").set_value(v0)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert Ev.gruppen_name(gs) in _texte(at)


@pytest.mark.parametrize("weg", C.WEGE)
@pytest.mark.parametrize("rutschen", [False, True])
def test_jeder_weg_mit_und_ohne_rutschen(weg, rutschen):
    at = _frisch()
    at.select_slider(key="weg").set_value(weg)
    at.toggle(key="rutschen").set_value(rutschen)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert f"Weg {weg}, {'mit Rutschen p = 0,2' if rutschen else 'ohne Rutschen'}" in _texte(at)


def test_live_knopf_rechnet_und_zeigt_urteil():
    at = _frisch()
    at.select_slider(key="weg").set_value(10)
    at.run()
    t0 = time.perf_counter()
    at.button(key="live").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert "Live, 10 Läufe" in _texte(at) and "Vorgerechnet mit mehr Läufen" in _texte(at)
    assert time.perf_counter() - t0 < 120


def test_live_knopf_bei_weg_40_ist_gesperrt():
    at = _frisch()
    at.select_slider(key="weg").set_value(40)
    at.run()
    assert at.button(key="live").disabled


def test_live_knopf_ohne_rutschen():
    at = _frisch()
    at.select_slider(key="weg").set_value(10)
    at.toggle(key="rutschen").set_value(False)
    at.run()
    at.button(key="live").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert "Live, 10 Läufe" in _texte(at)
