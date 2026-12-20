"""Urteilstexte unter den Bildern: reine Funktionen `verdikt_*(...) -> (Art, Text)`, an synthetischen Daten mit bekannter Antwort geprüft (DEMO-PLAYBOOK §12)."""

import pytest

import msv_evaluation as Ev


def _fenster(bestes_n, band, rand="", n_liste=(1, 2, 4, 8, 16, 32, 64, 1 << 40)):
    zeilen = []
    for i, n in enumerate(n_liste):
        zeilen.append(dict(n=n, alpha=0.1, rand=rand if n == bestes_n else "", mittel=0.2 + 0.01 * abs(i - n_liste.index(bestes_n)), se=0.005,
                           verh_boden=1.0 + 0.1 * abs(i - n_liste.index(bestes_n)), d=0.0, dse=0.0, z=0.0))
    return dict(zeilen=zeilen, best=n_liste.index(bestes_n), bestes_n=bestes_n, band=list(band))


def _daten(m10, ende, boden=0.1):
    erg = {f: _fenster(*m10) for f in ("M_10", "M_100", "M_1000")}
    erg["Ende"] = _fenster(*ende)
    return dict(ergebnis=dict(G=erg), boden=dict(G=boden, B=boden))


def test_richtung_groesser_kleiner_gleich():
    assert Ev.richtung(_daten((4, [2, 4, 8]), (16, [8, 16]))["ergebnis"]["G"]) == ("größer", True)
    assert Ev.richtung(_daten((16, [16]), (1, [1, 2]))["ergebnis"]["G"]) == ("kleiner", False)
    assert Ev.richtung(_daten((4, [4]), (4, [4]))["ergebnis"]["G"]) == ("gleich", True)


def test_verdikt_naeherung_nennt_bestes_n_band_und_richtung():
    art, text = Ev.verdikt_naeherung(4, 0.0, _daten((4, [2, 4, 8]), (16, [8, 16])))
    assert art == "info"
    assert "Gruppengröße 4" in text and "Orakel-Start" in text
    assert "erste 10 Episoden: 4 (Band 2 bis 8)" in text and "Ende: 16 (Band 8 bis 16)" in text
    assert "größer" in text and "überlappen" in text            # Bänder überlappen: Unterschied nicht gesichert
    assert "Boden" in text


def test_verdikt_naeherung_ohne_ueberlappung_kein_hinweis():
    _, text = Ev.verdikt_naeherung(4, 0.0, _daten((2, [2]), (16, [16])))
    assert "größer" in text and "überlappen" not in text


def test_verdikt_naeherung_tabelle_hat_keinen_boden():
    _, text = Ev.verdikt_naeherung(1, 0.0, _daten((16, [8, 16]), (1, [1]), boden=0.0))
    assert "keinen Boden" in text and "kleiner" in text


def test_verdikt_naeherung_warnt_beim_gitterrand():
    art, text = Ev.verdikt_naeherung(10, 0.0, _daten((4, [4]), (1 << 40, [64, 1 << 40], "unten")))
    assert art == "warning" and "Mindestwert" in text and "MC" in text


def test_start_namen():
    assert "kein neutraler Start" in Ev.start_name(0.0)
    assert Ev.start_name(0.5).endswith("+0,5)") and Ev.start_name(-0.5).endswith("−0,5)")
    assert Ev.gruppen_name(1).startswith("Tabelle") and Ev.gruppen_name(4) == "Gruppengröße 4"


def _zeilen(lams, schritte, danach, zens=None, verh=None):
    zeilen = []
    for i, l in enumerate(lams):
        zeilen.append(dict(lam=l, schritte=schritte[i], erster=schritte[i] - danach[i], danach_mittel=danach[i], danach_median=danach[i], danach_max=danach[i],
                           anteil_danach_null=0.0, zensiert=0.0 if zens is None else zens[i], verh=1.0 if verh is None else verh[i], verh_se=1.1, z=0.0, verh_mittel=1.0))
    return zeilen


LAMS = [0.0, 0.5, 0.8, 0.9, 0.95, 1.0]


def test_verdikt_gang_ohne_rutschen_alle_lambda_ab_08_gleich():
    z = _zeilen(LAMS, [1000, 140, 130, 130, 130, 130], [850, 0, 0, 0, 0, 0], verh=[1, 0.14, 0.13, 0.13, 0.13, 0.13])
    art, text = Ev.verdikt_gang(z, 20, 0.0)
    assert art == "info" and "ohne Rutschen" in text and "welches λ, sagt dieser Gang nicht" in text
    assert "0,130- bis 0,140-Fache" in text and "Das beste λ" not in text


def test_verdikt_gang_mit_rutschen_lambda_1_faktor_und_zensur():
    z = _zeilen(LAMS, [1000, 400, 300, 320, 340, 450], [850, 300, 200, 220, 240, 350], zens=[0, 0, 0, 0, 0, 0.02], verh=[1, 0.4, 0.3, 0.32, 0.34, 0.45])
    art, text = Ev.verdikt_gang(z, 20, 0.2)
    assert art == "warning" and "Faktor 1,5" in text and "2 %" in text and "zensiert" in text and "p = 0,2" in text


def test_verdikt_gang_ohne_warnung_wenn_lambda_1_nicht_schlechter():
    z = _zeilen(LAMS, [1000, 400, 300, 320, 340, 300], [850, 300, 200, 220, 240, 200], verh=[1, 0.4, 0.3, 0.32, 0.34, 0.3])
    art, _ = Ev.verdikt_gang(z, 10, 0.2)
    assert art == "info"


def test_verdikt_live_mit_und_ohne_gespeicherten_wert():
    z = _zeilen([0.0, 0.8], [1000, 250], [800, 50], verh=[1, 0.25])
    art, text = Ev.verdikt_live(z, 10, 20, 0.2, 0.8, 0.31)
    assert art == "info" and "10 Läufe" in text and "0,250" in text and "0,310" in text and "keine Rangfolge" in text
    _, text2 = Ev.verdikt_live(z, 10, 20, 0.2, 0.8, None)
    assert "Vorgerechnet" not in text2


@pytest.mark.parametrize("x,n,erwartet", [(0.0, 2, "0,00"), (3.272, 2, "3,27"), (0.5, 1, "0,5"), (0.1076, 4, "0,1076")])
def test_zahlenformat_mit_komma(x, n, erwartet):
    assert Ev.z2(x, n) == erwartet


def test_verdikt_gang_mit_rutschen_nennt_das_kleinste_verhaeltnis_und_dass_08_bis_095_nicht_getrennt_sind():
    """Aussagenprüfung, Befund 7: kein „bestes λ“, sondern das kleinste Verhältnis; im Bereich 0,8 bis 0,95 ist die Reihenfolge nicht abgesichert."""
    z = _zeilen(LAMS, [1000, 400, 300, 320, 340, 450], [850, 300, 200, 220, 240, 350], verh=[1, 0.4, 0.3, 0.32, 0.34, 0.45])
    _, text = Ev.verdikt_gang(z, 20, 0.2)
    assert "Das kleinste Verhältnis hat λ = 0,8" in text and "Das beste λ" not in text and "im Bereich 0,8 bis 0,95 ist die Reihenfolge der λ nicht getrennt" in text
    z5 = _zeilen(LAMS, [1000, 300, 400, 420, 440, 450], [850, 200, 300, 320, 340, 350], verh=[1, 0.3, 0.4, 0.42, 0.44, 0.45])
    _, text5 = Ev.verdikt_gang(z5, 20, 0.2)
    assert "Das kleinste Verhältnis hat λ = 0,5" in text5 and "nicht getrennt" not in text5
