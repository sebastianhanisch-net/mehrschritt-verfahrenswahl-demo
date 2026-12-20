"""Layout (M14): fester Kopf, drei Reiter, höchstens zwei Regler je Reiter, genau ein Knopf in der ganzen App, keine Seitenleiste, kein Etikett „Einsteigerniveau“."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import msv_layout as L

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))
REGLER_ARTEN = ("slider", "select_slider", "selectbox", "multiselect", "radio", "toggle", "checkbox", "number_input", "text_input")


@pytest.fixture(scope="module")
def at():
    a = AppTest.from_file(APP, default_timeout=TIMEOUT)
    a.run()
    assert not a.exception, [str(e) for e in a.exception]
    return a


def test_titel_steht_im_festen_kopf(at):
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))
    assert at.title[0].value == "🔭 Wie weit voraus schauen?"


def test_kopf_css_folgt_dem_design():
    assert "#0e1117" in L.kopf_css(True) and "#ffffff" in L.kopf_css(False)
    assert "st-key-kopf" in L.kopf_css(False) and "position: sticky" in L.kopf_css(False)


def test_drei_reiter_in_der_vorgesehenen_reihenfolge(at):
    assert [t.label for t in at.tabs] == ["Das Tal mit Merkmalen", "Schlüssel, dann Tür", "Fremde Daten, langes Fenster"]


def test_hoechstens_zwei_regler_je_reiter(at):
    for tab in at.tabs:
        regler = [w for art in REGLER_ARTEN for w in getattr(tab, art)]
        assert len(regler) <= 2, (tab.label, [r.label for r in regler])
    assert len(at.tabs[0].select_slider) == 2
    assert len(at.tabs[1].select_slider) == 1 and len(at.tabs[1].toggle) == 1
    assert not any(getattr(at.tabs[2], art) for art in REGLER_ARTEN)


def test_genau_ein_knopf_und_der_steht_im_zweiten_reiter(at):
    assert len(at.button) == 1
    assert [b.key for b in at.tabs[1].button] == ["live"]


def test_keine_seitenleiste_und_keine_presets(at):
    assert len(at.sidebar) == 0 or not list(at.sidebar)


def test_kein_einsteigerniveau_etikett(at):
    alles = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption) + " ".join(e.label for e in at.expander)
    assert "Einsteigerniveau" not in alles


def test_expander_stehen_unter_ihrem_etikett(at):
    labels = [e.label for e in at.expander]
    for muss in ("So ist die Demo aufgebaut", "Welche Regel gilt wann? (R1 bis R7, nach Aufgabenart)", "Fachteil: Tabellen, Fenster, Zensur, Handinstanz",
                 "🚧 Wo die Annahmen enden", "📐 Mathematische Formulierung"):
        assert muss in labels, muss
