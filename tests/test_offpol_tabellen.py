"""Die Off-policy-Tabellen (`data/msv_offpol_tabellen.csv`, aus einer früheren Messung der Reihe übernommen, nicht neu gemessen): innere Stimmigkeit und die Zahlen im Absatz und in den Hinweisen."""

import re

import pytest

import msv_daten as D
import msv_texte as T


def _z(tab, zeile, spalte):
    return D.zaehlung(tab, zeile, spalte)


def test_jede_zeile_hat_eine_quelle_und_eine_bekannte_tabelle():
    for z in D.offpol_zeilen():
        assert z["tabelle"] in ("T1", "T2", "T2E", "T3", "T4"), z
        assert re.fullmatch(r"A[23]:\d+", z["quelle"]) or z["quelle"] == "nicht ausgewertet in A2", z


def test_zeilen_sind_eindeutig():
    schluessel = [(z["tabelle"], z["zeile"], z["spalte"]) for z in D.offpol_zeilen()]
    assert len(schluessel) == len(set(schluessel))


def test_zaehlungen_liegen_zwischen_null_und_nenner():
    for z in D.offpol_zeilen():
        if z["zaehler"] != "":
            assert 0 <= int(z["zaehler"]) <= int(z["nenner"]) and int(z["nenner"]) in (12, 14, 10, 24, 162), z


def test_tabelle_1_stimmt_mit_den_zahlen_im_absatz_ueberein():
    t = T.ABSATZ_FREMDE_DATEN
    assert _z("T1", "schadet nach 8000 Übergängen", "tree") == (0, 24) and _z("T1", "weiche Zielpolitik (12 Fälle), schadet nach 8000", "tree") == (0, 12)
    assert "In keinem der 36 gemessenen Fälle" in t                                          # 24 + 12, Tree schadet in 0
    assert _z("T2", "tief (ESS-Anteil höchstens 0,41)", "nach 8000") == (11, 14) and "11 von 14" in t
    assert _z("T2", "hoch (ESS-Anteil mindestens 0,50)", "nach 8000") == (0, 10) and "keinem von 10" in t
    assert _z("T1", "hilft n > 1 nach 500, nur p = 0,1 (7 Welten)", "tree") == (22, 24) and "22 von 24" in t
    assert _z("T1", "hilft n > 1 nach 500 (alle 14 Welten)", "tree") == (12, 24) and "12 von 24" in t
    assert _z("T1", "hilft n > 1 nach 500, nur p = 0 (7 Welten)", "tree") == (0, 24)


def test_tabelle_2_teilmengen_sind_stimmig():
    tief = _z("T2", "tief (ESS-Anteil höchstens 0,41)", "nach 8000")
    gesamt = _z("T1", "schadet nach 8000 Übergängen", "ois")
    hoch = _z("T2", "hoch (ESS-Anteil mindestens 0,50)", "nach 8000")
    assert tief[1] + hoch[1] == gesamt[1] and tief[0] + hoch[0] == gesamt[0]          # 14 + 10 = 24 Fälle; 11 + 0 = 11 schaden
    assert _z("T2", "tief (ESS-Anteil höchstens 0,41)", "nach 500")[1] == 14


def test_tabelle_3_urteile_folgen_der_regel_und_sind_fuer_tree_nie_schadet():
    for z in D.offpol_zeilen():
        if z["tabelle"] != "T3":
            continue
        w = float(z["wert"])
        if z["urteil"] == "schadet":
            assert w > 1.25, z
        if z["urteil"] == "hilft":
            assert w < 0.80, z
        if z["spalte"].startswith("tree"):
            assert z["urteil"] != "schadet", z
            assert w < 1.0, z


def test_tabelle_4_groesstes_tree_verhaeltnis_ist_099():
    werte = [float(z["wert"]) for z in D.offpol_zeilen() if z["tabelle"] == "T4"]
    assert max(werte) == pytest.approx(0.99) and all(w < 1.0 for w in werte)
    import msv_regeln as R
    assert "0,99" in R.REGELN[4].regel + R.REGELN[4].band + R.REGELN[4].voraussetzung or "größtes Verhältnis 0,99" in R.REGELN[4].regel


def test_fall_116_ist_nach_laeufe_z_ein_schaden():
    assert float(D.offpol("T2E", "ESS 0,116 (ε_b 0,3, n 16), nach 8000", "z")["wert"]) < 3 < float(D.offpol("T2E", "ESS 0,116 (ε_b 0,3, n 16), nach 8000", "z Läufe")["wert"])
    assert float(D.offpol("T2E", "ESS 0,116 (ε_b 0,3, n 16), nach 8000, nur p = 0,1", "z")["wert"]) > 3


def test_lesehinweis_nennt_dieselben_zahlen_wie_die_tabelle():
    t = T.LESEHINWEIS_TABELLE_1
    for zaehler, nenner in (_z("T1", "hilft n > 1 nach 500 (alle 14 Welten, Läufe-z)", "tree"), _z("T1", "hilft n > 1 nach 500, nur p = 0,1 (7 Welten, Läufe-z)", "tree")):
        assert f"{zaehler} von {nenner}" in t
    assert _z("T1", "Läufe mit n = 1 unter dem Boden 1e-4, p = 0, nach 8000 Übergängen", "alle") == (162, 162) and "162 von 162" in t
    assert _z("T1", "Läufe mit n = 1 unter dem Boden 1e-4, p = 0, nach 500 Übergängen", "alle") == (111, 162) and "111 von 162" in t
    assert _z("T1", "Läufe mit n = 1 unter dem Boden 1e-4, p = 0,1, nach 500 Übergängen", "alle") == (0, 162)
    assert _z("T1", "weiche Zielpolitik (12 Fälle), schadet nach 8000 (Läufe-z)", "retrace") == (2, 12)
    assert _z("T1", "weiche Zielpolitik (12 Fälle), schadet nach 8000", "retrace") == (0, 12)
