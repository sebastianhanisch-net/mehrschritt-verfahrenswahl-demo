"""Eigenschaften der vorgerechneten Daten (`data/*.json`): gelten für jede Zelle, ohne dass ein Wert festgenagelt wird.

* Gang: derselbe erste Treffer für alle λ, Schritte ≥ erster Treffer, Prüfabstand 1 nie schlechter als das Standardraster, Zensuranteile in [0, 1], λ = 0 hat das Verhältnis 1.
* Näherung: der Fehler liegt nie unter dem Boden (die Projektion ist das Minimum), Gruppe 1 hat den Boden 0, das beste n liegt im Band, das beste α liegt im Gitter.
* Aufbau: jede Datei hat genau die erwarteten Zellen und Schlüssel (die App liest sie ohne Rückfrage)."""

import json

import pytest

import msv_constants as C
import msv_daten as D
import msv_evaluation as Ev

GANG_ZELLEN = [(w, p) for w in C.WEGE for p in C.RUTSCHEN]
NAEHERUNG_ZELLEN = [(g, v) for g in C.GRUPPEN for v in C.STARTS]
FENSTER = [f[0] for f in Ev.fenster_liste()]


@pytest.mark.parametrize("weg,p", GANG_ZELLEN)
def test_gang_daten_aufbau_und_eigenschaften(weg, p):
    d = D.gang(weg, p)
    assert (d["weg"], d["rutschen"], d["laeufe"], d["raster"], d["cap"], d["seed"]) == (weg, p, C.GANG_LAEUFE[p], C.GANG_RASTER[p], C.GANG_CAP, C.GANG_SEED_MESSEN)
    assert d["lambdas"] == list(C.LAMBDAS) and d["einstellungen"] == [list(e) for e in C.EINSTELLUNGEN[(weg, p)]]
    zl = d["fein"]["zerlegung"]
    assert [z["lam"] for z in zl] == list(C.LAMBDAS)
    assert zl[0]["verh"] == 1.0
    for eps in {e[1] for e in d["einstellungen"]}:                       # derselbe erste Treffer für alle λ mit gleicher Erkundung ε (gleiche Würfe, Q überall 0)
        assert len({round(z["erster"], 9) for z, e in zip(zl, d["einstellungen"]) if e[1] == eps}) == 1
    for z in zl:
        assert z["schritte"] >= z["erster"] - 1e-9 and z["danach_mittel"] >= 0
        assert 0.0 <= z["zensiert"] <= 1.0 and 0.0 <= z["anteil_danach_null"] <= 1.0
        assert z["danach_mittel"] == pytest.approx(z["schritte"] - z["erster"], abs=1e-6) or z["zensiert"] > 0


@pytest.mark.parametrize("weg", C.WEGE)
def test_pruefabstand_eins_nie_schlechter_als_standardraster(weg):
    d = D.gang(weg, 0.0)
    assert d["raster"] == 1 and "standard" in d and "standard" not in D.gang(weg, 0.2)
    for fein, std in zip(d["fein"]["schritte_mittel"], d["standard"]["schritte_mittel"]):
        assert fein <= std + 1e-9
    for a, b in zip(d["fein"]["steps_erste3"], d["standard"]["steps_erste3"]):
        assert all(x <= y for x, y in zip(a, b))


@pytest.mark.parametrize("weg", C.WEGE)
def test_ohne_rutschen_braucht_jede_spur_nach_dem_ersten_treffer_wenig(weg):
    zl = D.gang(weg, 0.0)["fein"]["zerlegung"]
    assert zl[0]["danach_mittel"] > 10 * max(z["danach_mittel"] for z in zl[1:])      # λ = 0 braucht danach ein Vielfaches jeder Spur
    assert all(z["verh"] < 1.0 for z in zl[1:])


@pytest.mark.parametrize("gs,v0", NAEHERUNG_ZELLEN)
def test_naeherung_daten_aufbau_und_eigenschaften(gs, v0):
    d = D.naeherung(gs, v0)
    assert (d["gruppe"], d["start"], d["pfad_n"], d["episoden"], d["laeufe"], d["seed_abstimmen"], d["seed_messen"]) == (gs, v0, C.PFAD_N, C.EPISODEN, C.LAEUFE, 1101, 2202)
    assert d["alphas"] == list(C.ALPHAS) and d["ns"] == [Ev.n_name(n) for n in C.NS]
    assert set(d["ergebnis"]) == {"G", "B"} and set(d["boden"]) == {"G", "B"}
    for m in ("G", "B"):
        assert list(d["ergebnis"][m]) == FENSTER
        boden = d["boden"][m]
        assert (boden == pytest.approx(0.0, abs=1e-12)) == (gs == 1)
        for name, t in d["ergebnis"][m].items():
            assert [z["n"] for z in t["zeilen"]] == list(C.NS)
            assert t["bestes_n"] in t["band"] and t["bestes_n"] == t["zeilen"][t["best"]]["n"]
            assert t["zeilen"][t["best"]]["mittel"] == min(z["mittel"] for z in t["zeilen"])
            for z in t["zeilen"]:
                assert z["alpha"] in C.ALPHAS and z["se"] >= 0
                assert z["mittel"] >= boden - 1e-9                      # nie unter dem Boden: die Projektion ist das Minimum
                if boden > C.BODEN_MIN:
                    assert z["verh_boden"] >= 1.0 - 1e-9
                else:
                    assert z["verh_boden"] is None
    assert d["start_fehler"]["G"] > 0


def test_fixpunkt_daten_aufbau():
    f = D.fixpunkt()
    assert f["ns"] == ["1", "2", "4", "8", "16", "32", "64", "128", "1000", "MC"] and f["pfad_n"] == C.PFAD_N
    assert set(f["tabelle"]) == {f"{g}|{m}" for g in (2, 4, 10) for m in ("G", "B")}
    for k in f["tabelle"].values():
        assert len(k["verhaeltnisse"]) == 10 and k["boden"] > 0
        assert k["verhaeltnisse"][0] == max(k["verhaeltnisse"][:9])


def test_alle_dateien_sind_gueltiges_json_ohne_nan():
    for pfad in sorted(D.DATA.glob("*.json")):
        text = pfad.read_text(encoding="utf-8")
        json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"{pfad.name}: {c}")))


def test_es_gibt_genau_die_erwarteten_dateien():
    erwartet = {"msv_fixpunkt.json", "msv_offpol_tabellen.csv", "msv_regelzahlen.csv"}
    erwartet |= {D.pfad_gang(w, p).name for w, p in GANG_ZELLEN}
    erwartet |= {D.pfad_naeherung(g, v).name for g, v in NAEHERUNG_ZELLEN}
    assert {p.name for p in D.DATA.iterdir()} == erwartet
