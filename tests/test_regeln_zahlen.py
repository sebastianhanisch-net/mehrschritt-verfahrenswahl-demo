"""Regeltabelle: jede Zahl in den Texten von R1 bis R7 steht in `data/msv_regelzahlen.csv` mit Regel, Stück der Reihe und Herkunft (und umgekehrt: keine Zahl der Tabelle ohne Text).
Die Tabelle wurde beim Bau gegen die Regelvorlage der Reihe geprüft (Spalte `herkunft`)."""

import re
from collections import Counter

import pytest

import msv_daten as D
import msv_regeln as R

TOKEN = re.compile(r"(?<![A-Za-z_\d,])\d+(?:[.,]\d+)*(?:e-?\d+)?")
FELDER = ("regel", "band", "voraussetzung", "mass")


def _tokens(text):
    return [t.rstrip(".,") for t in TOKEN.findall(text)]


def _soll():
    return Counter((r.nr, feld, t) for r in R.REGELN for feld in FELDER for t in dict.fromkeys(_tokens(getattr(r, feld))))


def _ist():
    return Counter((z["regel"], z["feld"], z["zahl"]) for z in D.regelzahlen())


def test_jede_zahl_der_texte_steht_in_der_tabelle():
    fehlt = sorted((_soll() - _ist()).elements())
    assert not fehlt, f"Zahlen ohne Zeile in data/msv_regelzahlen.csv: {fehlt[:10]}"


def test_keine_zahl_der_tabelle_ohne_text():
    ueber = sorted((_ist() - _soll()).elements())
    assert not ueber, f"Zeilen in data/msv_regelzahlen.csv ohne Zahl im Text: {ueber[:10]}"


def test_jede_zeile_hat_eine_quelle():
    for z in D.regelzahlen():
        assert re.match(r"R[1-7]: Stück \d der Reihe|R[1-7]: Absatz und Tabellen|R[1-7]: Messung des Gangs", z["quelle"]), z
        assert not re.search(r"PLAN|BAU-|AUSSAGEN|Planung|\.txt|\.md", z["quelle"]), z
        assert z["regel"] in {r.nr for r in R.REGELN}


def test_jede_zahl_hat_eine_benannte_herkunft():
    """`herkunft`: Regelvorlage = in der eigenen Zeile der Regel R1 bis R7 der Vorlage; andere Stelle der Vorlage = Pfad N = 19 (R1) und die 54 Messläufe / 20 Abstimmläufe der Tabellen 1 bis 3;
    eigene Daten = Messdateien dieses Stücks; Messdatei der Reihe = Ergebnis eines früheren Stücks (genau benannt). „nein“ gibt es nicht."""
    stand = Counter(z["herkunft"] for z in D.regelzahlen())
    assert set(stand) <= {"Regelvorlage", "andere Stelle der Vorlage", "eigene Daten", "Messdatei der Reihe"}, stand
    anderswo = [(z["regel"], z["zahl"]) for z in D.regelzahlen() if z["herkunft"] == "andere Stelle der Vorlage"]
    assert sorted(anderswo) == [("R2", "19"), ("R5", "20"), ("R5", "54")], anderswo
    extra = sorted((z["regel"], z["zahl"], z["herkunft"]) for z in D.regelzahlen() if z["herkunft"] in ("eigene Daten", "Messdatei der Reihe"))
    assert extra == [("R2", "200", "Messdatei der Reihe"), ("R2", "44", "eigene Daten"), ("R3", "1,038", "eigene Daten"), ("R3", "1,7", "Messdatei der Reihe"), ("R3", "1,7", "Messdatei der Reihe"),
                     ("R4", "2", "Messdatei der Reihe"), ("R4", "9", "Messdatei der Reihe"), ("R6", "6,7", "Messdatei der Reihe"), ("R6", "65536", "Messdatei der Reihe")], extra
    for z in D.regelzahlen():
        if z["herkunft"] in ("eigene Daten", "Messdatei der Reihe", "andere Stelle der Vorlage"):
            assert " | " in z["quelle"], z


def test_sieben_regeln_nach_aufgabenart():
    assert [r.nr for r in R.REGELN] == [f"R{i}" for i in range(1, 8)]
    nach = R.regeln_nach_aufgabe()
    assert tuple(nach) == R.AUFGABEN
    assert [r.nr for r in nach["Wert schätzen"]] == ["R1", "R2", "R3"]
    assert [r.nr for r in nach["Steuern"]] == ["R4", "R7"]
    assert [r.nr for r in nach["Fremde Daten"]] == ["R5"]
    assert [r.nr for r in nach["Gradient (GAE)"]] == ["R6"]


@pytest.mark.parametrize("regel", R.REGELN, ids=lambda r: r.nr)
def test_jede_regel_hat_voraussetzung_mass_beleg_und_stufe(regel):
    for feld in ("regel", "band", "voraussetzung", "mass", "beleg", "demo"):
        assert getattr(regel, feld).strip(), (regel.nr, feld)
    assert regel.stufe in ("M", "V", "M/V")


def test_keine_punktregel_und_keine_feste_schwelle_im_text():
    alles = " ".join(" ".join(getattr(r, f) for f in FELDER) for r in R.REGELN)
    for verboten in ("wähle n = 4", "wähle λ = 0,8", "ESS-Anteil 0,25", "Schwelle 0,25"):
        assert verboten not in alles
    assert any("Punktregel" in k for k in R.KEINE_AUSSAGE)
