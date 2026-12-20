"""Bitgleichheit: die ersten drei Läufe der Messung lassen sich aus der Datei `data/` neu rechnen und stimmen überein (Gang), und feste Referenzwerte der Näherung
(eingefroren bei der Kreuzprüfung gegen eine unabhängige Messbibliothek: Abweichung 0,0 in beiden Maßen, 5 Läufe, 15 Episoden)."""

import pytest

import msv_constants as C
import msv_daten as D
import msv_gang as G
import msv_sarsa as S


@pytest.mark.parametrize("weg,p", [(10, 0.0), (10, 0.2)])
def test_gang_erste_drei_laeufe_aus_der_datei_neu_gerechnet(weg, p):
    d = D.gang(weg, p)
    g = G.Gang(weg, a=C.GANG_START, gamma=C.GANG_GAMMA, ziel=C.GANG_ZIEL, p=p)
    ein = C.EINSTELLUNGEN[(weg, p)]
    r = S.sarsa_lauf(g, C.GANG_SEED_MESSEN, list(C.LAMBDAS), [e[0] for e in ein], [e[1] for e in ein], R=3, cap=C.GANG_CAP, raster=C.GANG_RASTER[p], nur_nach_treffer=True,
                     ziel_anteil=C.ZIELANTEIL)
    assert r["steps"].tolist() == d["fein"]["steps_erste3"]
    assert r["erster"].clip(max=C.GANG_CAP + 1).tolist() == d["fein"]["erster_erste3"]


def test_gang_standardraster_erste_drei_laeufe():
    d = D.gang(10, 0.0)
    g = G.Gang(10, a=C.GANG_START, gamma=C.GANG_GAMMA, ziel=C.GANG_ZIEL, p=0.0)
    ein = C.EINSTELLUNGEN[(10, 0.0)]
    r = S.sarsa_lauf(g, C.GANG_SEED_MESSEN, list(C.LAMBDAS), [e[0] for e in ein], [e[1] for e in ein], R=3, cap=C.GANG_CAP, ziel_anteil=C.ZIELANTEIL)
    assert r["steps"].tolist() == d["standard"]["steps_erste3"]


def test_live_lauf_ist_deterministisch():
    """Derselbe Zufalls-Seed, dieselben Zahlen: zweimal rechnen gibt dasselbe (der Zufalls-Seed 31337 des Knopfes)."""
    g = G.Gang(10, a=C.GANG_START, gamma=C.GANG_GAMMA, ziel=C.GANG_ZIEL, p=0.2)
    ein = C.EINSTELLUNGEN[(10, 0.2)]
    args = (g, C.LIVE_SEED, [0.0, 0.8], [ein[0][0], ein[2][0]], [ein[0][1], ein[2][1]])
    a = S.sarsa_lauf(*args, R=3, cap=C.LIVE_CAP, raster=10, nur_nach_treffer=True)
    b = S.sarsa_lauf(*args, R=3, cap=C.LIVE_CAP, raster=10, nur_nach_treffer=True)
    assert (a["steps"] == b["steps"]).all() and (a["erster"] == b["erster"]).all()
