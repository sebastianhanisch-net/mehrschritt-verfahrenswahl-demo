"""Aussagen der App und der README gegen die Messdaten: jede Zahl und jede Richtung in Kernbotschaft, Regeln und Hinweisen wird aus `data/` neu abgeleitet.
Was die Daten nicht tragen, steht nicht im Text (Aussagenprüfung)."""

import re
from pathlib import Path

import pytest

import msv_constants as C
import msv_daten as D
import msv_regeln as R
import msv_texte as T

ROOT = Path(__file__).resolve().parent.parent
MC = 1 << 40


def _best(gs, v0, fenster, mass="G"):
    t = D.naeherung(gs, v0)["ergebnis"][mass][fenster]
    return t["bestes_n"], t["band"]


# --- Kernbotschaft, erster Teil (Reiter 1, Orakel-Start V₀ = 0) ----------------------------------------------------------------------------------------

def test_tabelle_am_ende_reicht_ein_schritt_und_der_beste_blick_wird_kuerzer():
    anfang, _ = _best(1, 0.0, "M_10")
    ende, band = _best(1, 0.0, "Ende")
    assert ende == 1 and band == [1] and anfang > ende


@pytest.mark.parametrize("gs", [4, 10])
def test_grobe_merkmale_beste_n_wird_laenger_und_die_baender_ueberlappen_nicht(gs):
    n0, b0 = _best(gs, 0.0, "M_10")
    n1, b1 = _best(gs, 0.0, "Ende")
    assert n1 > n0 and not set(b0) & set(b1)


def test_gruppe_2_beste_n_liegt_in_jedem_fenster_bei_2_oder_4():
    for f in C.FENSTER_FUER_KURVEN:
        assert _best(2, 0.0, f)[0] in (2, 4), f


def test_kernbotschaft_nennt_dieselben_gruppen_und_denselben_start():
    t = T.KERNBOTSCHAFT
    assert "Gruppe 4 und 10" in t and "bei Gruppe 2" in t and "V₀ = 0" in t and "am Ende reicht ein Schritt" in t


def test_gruppe_4_ende_fehler_zu_boden_wie_in_der_vormessung():
    """Vorherige Messung (B): Gruppe 4, Ende, gleiches Gewicht, Orakel-Start: Fehler/Boden 2,19 bei n = 1 und 1,14 beim besten n = 16."""
    t = D.naeherung(4, 0.0)["ergebnis"]["G"]["Ende"]
    assert t["bestes_n"] == 16
    assert round(t["zeilen"][0]["verh_boden"], 2) == 2.19 and round(t["zeilen"][t["best"]]["verh_boden"], 2) == 1.14


def test_gruppe_10_ende_ist_ein_mindestwert():
    """Beim besten n = 64 liegt das beste α am unteren Gitterrand: das beste n ist ein Mindestwert, die App weist darauf hin."""
    t = D.naeherung(10, 0.0)["ergebnis"]["G"]["Ende"]
    assert t["bestes_n"] == 64 and t["zeilen"][t["best"]]["rand"] == "unten"
    assert "Mindestwert" in (ROOT / "app.py").read_text(encoding="utf-8") + (ROOT / "msv_evaluation.py").read_text(encoding="utf-8")


# --- Regel R2: schlechter Start --------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("gs", [1, 2])
@pytest.mark.parametrize("v0", [0.5, -0.5])
def test_r2_bei_schlechtem_start_liegt_das_beste_n_im_ersten_fenster_bei_8(gs, v0):
    assert _best(gs, v0, "M_10")[0] == 8


def test_r2_text_nennt_das_beste_n_8_und_n_4_nur_beim_orakel_start():
    r2 = R.REGELN[1]
    assert "V₀ = 0,5" in r2.regel and "bei 8" in r2.regel and "nur beim Orakel-Start" in r2.regel


# --- Reiter 2 und Regel R7 --------------------------------------------------------------------------------------------------------------------------

def _verh(weg, p, lam):
    return next(z["verh"] for z in D.gang(weg, p)["fein"]["zerlegung"] if z["lam"] == lam)


def test_r7_lambda_1_ist_mit_rutschen_schlechter_als_lambda_08_um_12_14_17():
    faktoren = [round(_verh(w, 0.2, 1.0) / _verh(w, 0.2, 0.8), 1) for w in C.WEGE]
    assert faktoren == [1.2, 1.4, 1.7], faktoren
    assert "1,2 / 1,4 / 1,7" in R.REGELN[6].band


def test_r7_zensur_2_prozent_bei_weg_20_und_40():
    for w in (20, 40):
        z1 = next(z for z in D.gang(w, 0.2)["fein"]["zerlegung"] if z["lam"] == 1.0)
        assert z1["zensiert"] == pytest.approx(1 / 60)
    assert "2 % (1 von 60 Läufen) bei Weg 20 und 40" in R.REGELN[6].band


def test_r7_ohne_rutschen_ist_lambda_1_nicht_schlechter_als_lambda_08():
    for w in C.WEGE:
        zl = {z["lam"]: z for z in D.gang(w, 0.0)["fein"]["zerlegung"]}
        assert zl[1.0]["schritte"] <= zl[0.8]["schritte"] * 1.05
        assert zl[1.0]["danach_mittel"] <= 1.0


def test_gang_alle_spuren_brauchen_ab_lambda_05_ein_vielfaches_weniger_als_lambda_0():
    for w, p in ((10, 0.0), (20, 0.0), (40, 0.0), (10, 0.2), (20, 0.2), (40, 0.2)):
        zl = D.gang(w, p)["fein"]["zerlegung"]
        assert all(z["verh"] < 0.7 for z in zl[1:]), (w, p)


def test_gang_verhaeltnisse_ohne_rutschen_wie_in_der_vormessung():
    """Vorherige Messung (A): λ ≥ 0,8 gegen λ = 0 ohne Rutschen: 0,120 / 0,072 / 0,045 (Weg 10 / 20 / 40, geometrisch gepaart)."""
    erwartet = {10: 0.120, 20: 0.072, 40: 0.045}
    for w, v in erwartet.items():
        assert _verh(w, 0.0, 0.9) == pytest.approx(v, abs=5e-4)


# --- Reiter 3: Zahlen im Absatz ----------------------------------------------------------------------------------------------------------------------

def test_absatz_ohne_faktoren_und_ohne_schwelle():
    t = T.ABSATZ_FREMDE_DATEN
    assert not re.search(r"[×x]\s*\d", t) and "0,25" not in t and "nie " not in t.lower().replace("keinem", "")
    assert "Einsteigerniveau" not in t and "off-policy-demo" in t


def test_regel_r5_nennt_dieselben_zaehlungen_wie_die_tabelle():
    r5 = R.REGELN[4].band
    for tab, zeile, sp in (("T2", "tief (ESS-Anteil höchstens 0,41)", "nach 8000"), ("T2", "hoch (ESS-Anteil mindestens 0,50)", "nach 8000"),
                           ("T1", "hilft n > 1 nach 500 (alle 14 Welten)", "tree"), ("T1", "hilft n > 1 nach 500, nur p = 0,1 (7 Welten)", "tree"),
                           ("T1", "hilft n > 1 nach 500, nur p = 0 (7 Welten)", "tree")):
        z, n = D.zaehlung(tab, zeile, sp)
        assert f"{z} von {n}" in r5, (zeile, f"{z} von {n}")
    assert "11 von 14" in r5 and "0 von 10" in r5


def test_hinweis_original_nennt_alle_vier_verfahren():
    for name in ("V-trace", "Kappung", "Q(σ)", "Watkins-Q(λ)"):
        assert name in T.HINWEIS_ORIGINAL
    assert any("V-trace" in k for k in R.KEINE_AUSSAGE)


def test_begriffsliste_hat_alle_begriffe_des_plans():
    namen = " ".join(w for w, _ in T.BEGRIFFE)
    for b in ("n-step", "Bootstrapping", "λ-Rückgabe", "Eligibility Trace", "Gruppenmerkmal", "Boden", "Fixpunkt", "Besuchsnorm", "Off-policy", "importance sampling", "ESS", "Tree Backup"):
        assert b in namen, b


# --- Zahlen in den Bildunterschriften der App ----------------------------------------------------------------------------------------------------------

def test_grenzwert_zahlen_der_bildunterschrift():
    f = D.fixpunkt()["tabelle"]
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    mc = {g: f[f"{g}|G"]["verhaeltnisse"][-1] for g in (2, 4, 10)}
    assert [round(mc[g], 3) for g in (2, 4, 10)] == [1.012, 1.038, 1.127]
    assert "1,012 bei Gruppe 2, 1,038 bei Gruppe 4, 1,127 bei Gruppe 10" in app
    assert all(round(f[f"{g}|B"]["verhaeltnisse"][-1], 6) == 1.0 for g in (2, 4, 10))              # Besuchsnorm: Monte Carlo ist der Boden
    assert f["2|G"]["verhaeltnisse"][1] < 1.01                                                      # Gruppe 2: schon bei n = 2 am Boden
    ende = D.naeherung(4, 0.0)["ergebnis"]["G"]["Ende"]["zeilen"]
    n16 = next(z for z in ende if z["n"] == 16)
    assert (round(ende[0]["verh_boden"], 2), round(n16["verh_boden"], 2)) == (2.19, 1.14)
    assert (round(f["4|G"]["verhaeltnisse"][0], 2), round(f["4|G"]["verhaeltnisse"][4], 2)) == (3.27, 1.08)
    assert "2,19-Fachen des Bodens, der Grenzwert bei 3,27; n = 16 beim 1,14-Fachen, der Grenzwert bei 1,08" in app


def test_standardraster_zahlen_der_bildunterschrift():
    """Fachteil: Standardraster rundet nach oben; bei λ ≥ 0,9 stand zuerst ein „danach“ von 12 / 24 bis 25 / 50 Schritten, mit Prüfabstand 1 ist es 0."""
    erwartet = {10: (12, 12), 20: (24, 25), 40: (50, 50)}
    for w, (lo, hi) in erwartet.items():
        d = D.gang(w, 0.0)
        std = [round(z["danach_mittel"]) for z in d["standard"]["zerlegung"] if z["lam"] >= 0.9]
        assert min(std) == lo and max(std) == hi, (w, std)
        assert all(z["danach_mittel"] == 0.0 for z in d["fein"]["zerlegung"] if z["lam"] >= 0.9)
    assert "12 (Weg 10), 24 bis 25 (Weg 20) und 50 (Weg 40)" in (ROOT / "app.py").read_text(encoding="utf-8")


def test_readme_gang_tabelle_gegen_die_daten():
    """Die Zahlen der Gang-Tabelle in der README (Mittel der Schritte, Verhältnisse, Faktor) und die Rangfolge der λ."""
    erwartet = {  # (Weg, p): (λ = 0, λ = 0,8, Verhältnis 0,8, λ = 1, Faktor 1/0,8)
        (10, 0.0): (849, 133, 0.120, 133, 1.00), (20, 0.0): (4760, 438, 0.072, 438, 1.00), (40, 0.0): (30693, 1776, 0.045, 1776, 1.00),
        (10, 0.2): (1117, 249, 0.190, 327, 1.23), (20, 0.2): (4856, 844, 0.150, 2068, 1.35), (40, 0.2): (29402, 2048, 0.061, 4167, 1.71),
    }
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for (w, p), (s0, s08, v08, s1, f) in erwartet.items():
        zl = {z["lam"]: z for z in D.gang(w, p)["fein"]["zerlegung"]}
        assert [int(zl[0.0]["schritte"] + 0.5), int(zl[0.8]["schritte"] + 0.5), int(zl[1.0]["schritte"] + 0.5)] == [s0, s08, s1]        # kaufmännisch gerundet
        assert round(zl[0.8]["verh"], 3) == v08 and round(zl[1.0]["verh"] / zl[0.8]["verh"], 2) == f
        fmt = lambda x: f"{x:,}".replace(",", " ") if x >= 10000 else str(x)
        assert f"| {w} | {'nein' if p == 0 else 'p = 0,2'} | {fmt(s0)} | {fmt(s08)} |" in readme, (w, p)
    for w in C.WEGE:
        spur = [z for z in D.gang(w, 0.2)["fein"]["zerlegung"] if z["lam"] > 0]
        assert min(spur, key=lambda z: z["verh"])["lam"] == 0.8 and max(spur, key=lambda z: z["verh"])["lam"] == 1.0
    maxv = max(z["verh"] for w in C.WEGE for p in C.RUTSCHEN for z in D.gang(w, p)["fein"]["zerlegung"] if z["lam"] > 0)
    assert round(maxv, 3) == 0.234 and "höchstens das 0,234-Fache" in readme


def test_readme_start_daneben_und_tabelle_reiter_1():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for v0, n10 in ((0.5, 32), (-0.5, 16)):
        assert [_best(g, v0, "M_10")[0] for g in (1, 2, 4, 10)] == [8, 8, 8, n10]
    assert _best(4, 0.5, "Ende")[0] == 16 and _best(10, 0.5, "Ende")[0] == MC
    zeilen = {1: "| Tabelle (Gruppe 1) | 4 (4) | 4 (4) | 2 (2) | 1 (1) |", 2: "| Gruppe 2 | 4 (2 bis 4) | 2 (2 bis 4) | 4 (4) | 2 (2 bis 4) |",
              4: "| Gruppe 4 | 4 (2 bis 4) | 8 (4 bis 8) | 16 (16) | 16 (16) |", 10: "| Gruppe 10 | 16 (16 bis 32) | 32 (32) | 64 (64) | 64 (64)\\* |"}
    for g, zeile in zeilen.items():
        assert zeile in readme
        zellen = []
        for f in C.FENSTER_FUER_KURVEN:
            n, band = _best(g, 0.0, f)
            lo, hi = band[0], band[-1]
            zellen.append(f"{n} ({lo if lo == hi else f'{lo} bis {hi}'})" + ("\\*" if D.naeherung(g, 0.0)["ergebnis"]["G"][f]["zeilen"][D.naeherung(g, 0.0)["ergebnis"]["G"][f]["best"]]["rand"] == "unten" else ""))
        assert zeile.split("| ", 2)[2].rstrip(" |").split(" | ") == zellen, (g, zellen)


def test_readme_grenzwert_zahlen():
    f = D.fixpunkt()["tabelle"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    n1 = [f[f"{g}|G"]["verhaeltnisse"][0] for g in (2, 4, 10)]
    n16 = [f[f"{g}|G"]["verhaeltnisse"][4] for g in (2, 4, 10)]
    assert [round(x, 3) for x in n1] == [3.975, 3.272, 1.852] and [round(x, 3) for x in n16] == [1.002, 1.079, 1.304]
    assert [round(f[f"{g}|B"]["verhaeltnisse"][0], 3) for g in (2, 4, 10)] == [3.246, 2.519, 1.575]
    assert "3,975 (Gruppe 2), 3,272 (Gruppe 4), 1,852 (Gruppe 10); n = 16: 1,002 / 1,079 / 1,304" in readme and "3,246 / 2,519 / 1,575" in readme


# --- Unabhängige Aussagenprüfung: eingearbeitete Befunde ----------------------------------------------------------------------------------------------

def _zl(weg, p):
    return {z["lam"]: z for z in D.gang(weg, p)["fein"]["zerlegung"]}


def test_a07_befund_3_quotient_der_mittel_gegen_geometrisches_verhaeltnis():
    """Das 0,234-Fache ist das geometrische Mittel der gepaarten Verhältnisse; als Quotient der Tabellenmittel sind es bis 0,43 (Weg 20, Rutschen, λ = 1)."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    quot = {(w, p): max(z["schritte"] / _zl(w, p)[0.0]["schritte"] for lam, z in _zl(w, p).items() if lam > 0) for w in C.WEGE for p in C.RUTSCHEN}
    assert round(quot[(20, 0.2)], 2) == 0.43 and max(quot.values()) == quot[(20, 0.2)]
    assert [round(_zl(w, 0.2)[1.0]["schritte"] / _zl(w, 0.2)[0.0]["schritte"], 3) for w in C.WEGE] == [0.293, 0.426, 0.142]
    assert "geometrische Mittel der gepaarten Läufe-Verhältnisse" in readme and "bis zu 0,43" in readme and "Weg 10: 0,293, Weg 40: 0,142" in readme
    assert "Verhältnis (geometrisch, gepaart) λ = 0,8 gegen λ = 0" in readme


def test_a07_befund_4_hauptposten_erster_treffer_je_lambda():
    """Ohne Rutschen immer; mit Rutschen für λ ≤ 0,9; bei λ = 0,95 (Weg 20) und λ = 1 (Weg 20 und 40) überwiegt das „danach“."""
    for w in C.WEGE:
        assert all(z["schritte"] - z["danach_mittel"] > z["danach_mittel"] for lam, z in _zl(w, 0.0).items() if lam >= 0.5), w
        assert all(z["schritte"] - z["danach_mittel"] > z["danach_mittel"] for lam, z in _zl(w, 0.2).items() if 0.5 <= lam <= 0.9), w
    ueberwiegt = sorted((w, lam) for w in C.WEGE for lam, z in _zl(w, 0.2).items() if lam > 0 and z["danach_mittel"] > z["schritte"] - z["danach_mittel"])
    assert ueberwiegt == [(20, 0.95), (20, 1.0), (40, 1.0)], ueberwiegt
    z = _zl(20, 0.2)[1.0]
    assert (round(z["schritte"] - z["danach_mittel"]), round(z["danach_mittel"])) == (537, 1531)


def test_a07_befund_5_erster_treffer_je_lambda_wegen_epsilon():
    erster = [round(_zl(40, 0.2)[lam]["schritte"] - _zl(40, 0.2)[lam]["danach_mittel"]) for lam in (0.5, 0.8, 0.95, 1.0)]
    assert erster == [1957, 1591, 1591, 1816], erster
    assert "1957 / 1591 / 1816" in (ROOT / "README.md").read_text(encoding="utf-8")
    assert "141,5" not in (ROOT / "README.md").read_text(encoding="utf-8")


def test_a07_befund_7_abstaende_im_bereich_08_bis_095():
    ab9 = [_zl(w, 0.2)[0.9]["verh"] / _zl(w, 0.2)[0.8]["verh"] - 1 for w in C.WEGE]
    ab95 = [_zl(w, 0.2)[0.95]["verh"] / _zl(w, 0.2)[0.8]["verh"] - 1 for w in C.WEGE]
    assert 0.06 <= min(ab9) and max(ab9) < 0.095 and 0.105 <= min(ab95) and max(ab95) < 0.18
    assert "6 bis 9 %" in (ROOT / "README.md").read_text(encoding="utf-8") and "11 bis 18 %" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_a07_befund_17_danach_ohne_rutschen_im_mittel_null_bis_02():
    werte = [z["danach_mittel"] for w in C.WEGE for lam, z in _zl(w, 0.0).items() if lam >= 0.8]
    assert max(werte) == pytest.approx(0.2, abs=0.05) and min(werte) == 0.0
    assert _zl(40, 0.0)[0.5]["danach_mittel"] == pytest.approx(66.1, abs=0.05)
    assert "0 bis 0,2 Schritte" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_a07_befund_18_gewinn_gegen_monte_carlo_der_eigenen_daten():
    """R2 nennt 45 % / 52 % aus Stück 2; die eigene Tabelle dieser Demo gibt 44 % / 52 % (und 23 % / 12 % gegen n = 1)."""
    gew = {}
    for f in ("M_10", "M_100"):
        t = D.naeherung(1, 0.0)["ergebnis"]["G"][f]
        z = t["zeilen"]
        best = z[t["best"]]["mittel"]
        gew[f] = (round((1 - best / z[-1]["mittel"]) * 100), round((1 - best / z[0]["mittel"]) * 100))
    assert gew == {"M_10": (44, 23), "M_100": (52, 12)}, gew
    assert "45 % / 52 %" in R.REGELN[1].band and "44 % / 52 %" in R.REGELN[1].band


def test_a07_befund_2_ess_anteil_ist_der_gemessene_wert():
    f = T.FACHTEIL_FREMDE_DATEN
    assert "(E W)² / E[W²], je Fall gemessen" in f and "Nur wenn keine Fahrt vor n Schritten endet" in f
    assert "= ESS-Anteil q^(n−1)" not in f
    # die Formel gilt nicht in den Welten: ε_b 0,2, n 16: gemessen 0,271 gegen q^(n−1) = 0,85^15 = 0,087
    assert float(D.offpol("T2E", "ESS 0,271 (ε_b 0,2, n 16), nach 8000", "Verhältnis")["wert"]) > 0 and round(0.85 ** 15, 3) == 0.087
    assert "höchstens 41 von 100" not in T.ABSATZ_FREMDE_DATEN and "Schwelle ist aus den Daten gelegt" in T.ABSATZ_FREMDE_DATEN


def test_a07_befunde_13_14_20_absatz_erklaert_die_woerter_und_beschraenkt_tree_backup():
    t = T.ABSATZ_FREMDE_DATEN
    assert "n Schritte zu bündeln (n-step)" in t and "(ois, importance sampling)" in t and "(Fehler mehr als 25 Prozent größer)" in t
    assert "24 mit gieriger, 12 mit weicher Zielpolitik, nach 8000 Datenpunkten" in t
    assert "bei gieriger Zielpolitik (24 Fälle) nach 500 und nach 8000 Datenpunkten in keinem Fall" in t


def test_a07_befunde_1_6_8_9_10_11_15_16_in_den_regeln_und_der_kernbotschaft():
    assert "Gang mit Q₀ = 0, tabellarisch" in T.KERNBOTSCHAFT
    r1, r2, r3, r4, r5, r6, r7 = R.REGELN
    assert "Bei p = 0,5 liegt TD(0) von Anfang an vorn" in r1.regel and "Wahl der Zufalls-Seeds" in r1.regel + r1.voraussetzung
    assert "Tabelle (Gruppengröße 1)" in r2.voraussetzung and "Fenster M_10 bis M_100" in r2.voraussetzung and "Mit groben Merkmalen steigt das beste n" in r2.regel
    assert "dichter Belohnung im Raster ist λ deutlich besser" in r3.regel and "1,038" in r3.band and "bei M = 10 3,9 bis 6,7 %, bei M = 100 1,2 bis 1,7 %" in r3.band + r3.regel
    assert "1 bis 7 %" not in r3.regel + r3.band
    assert "SARSA(0) in 9 Läufen (7 davon nur SARSA(0), 2 beide), SARSA(0,8) in 2, alle in Welt 11" in r4.voraussetzung and "7 von 120" not in r4.voraussetzung
    assert "2,35 bis 2,45" in r4.band and "über 1 heißt: SARSA braucht mehr Schritte" in r4.band
    assert "meiden, wenn das Verhalten oft vom besten Weg abweicht und n groß ist" in r5.regel and "Keine feste ESS-Schwelle" in r5.regel
    assert "(M bis 65536) nie das beste" in r6.regel and "Median ×2,5, einzelne Instanzen bis ×6,7" in r6.band
    assert "Verhältnis der Schritte gegen SARSA(0), geometrisch, gepaart" in r7.band and "0,399" in r7.band
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "SARSA(0) in 9 Läufen" in readme and "Zensur in 7 von 120" not in readme


def test_a07_befund_19_live_hilfetext_nennt_lokal_gemessen():
    assert "lokal gemessen etwa 0,2 bis 11 Sekunden" in (ROOT / "app.py").read_text(encoding="utf-8") and "in der Cloud länger" in (ROOT / "app.py").read_text(encoding="utf-8")


# --- Abgleich der Linie vor dem Push --------------------------------------------------------------------------------------------------------------------

def test_abgleich_keine_verweise_auf_unveroeffentlichte_planungsdateien():
    """README, App, Texte, Regeln, Konstanten und CSV nennen weder Planungsdateien noch ein entfallenes Stück 5."""
    verboten = re.compile(r"PLAN-|BAU-\d|AUSSAGEN-|rl-erweiterung|Planung|entfallen|Stück 5|Plan 5|stueck\d|BEGRIFFE\.md")
    dateien = [ROOT / "README.md", ROOT / "app.py", *sorted(ROOT.glob("msv_*.py")), *sorted((ROOT / "data").glob("*.csv"))]
    for d in dateien:
        treffer = [(i + 1, z[:80]) for i, z in enumerate(d.read_text(encoding="utf-8").splitlines()) if verboten.search(z)]
        assert not treffer, (d.name, treffer[:3])


def test_abgleich_readme_kopf_reihenname_und_links_auf_die_geschwister():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    kopf = "\n".join(readme.splitlines()[:12])
    assert "https://github.com/sebastianhanisch-net/mehrschritt-verfahrenswahl-demo" in kopf and "https://sebastianhanisch-mehrschritt-verfahrenswahl-demo.streamlit.app/" in kopf
    assert "Reihe „Mehrschritt-Lernen“" in kopf and "Reihe „Mehrschritt-Lernen: zwischen" not in readme
    for repo in ("td-gegen-monte-carlo-demo", "n-schritt-td-demo", "lambda-rueckgabe-demo", "sarsa-lambda-demo", "gae-demo"):
        assert f"https://github.com/sebastianhanisch-net/{repo})" in kopf, repo


def test_abgleich_dyna_q_gleichauf_nur_im_haertesten_fall_und_offline_spanne_bei_m10():
    r3, r4 = R.REGELN[2], R.REGELN[3]
    assert "Dyna-Q zieht nur im härtesten Fall gleich" in r4.regel and "nicht gleich" not in r4.regel and "1,028 (p = 0, gleichauf)" in r4.band
    assert "bei M = 10 3,9 bis 6,7 %" in r3.band and "für λ = 0,5 / 0,8 / 0,9 / 1" in r4.band
