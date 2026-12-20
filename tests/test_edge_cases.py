"""Grenzfälle: Zensur (Cap), n weit über der Episodenlänge, eine Episode, ein Lauf, α = 0, eine einzige Gruppe, unbekannte Zellen."""

from fractions import Fraction as F

import numpy as np
import pytest

import msv_daten as D
import msv_evaluation as Ev
import msv_fixpunkt as Fx
import msv_gang as G
import msv_naeherung as Na
import msv_offpol as O
import msv_pfad as P
import msv_sarsa as S


def test_cap_unter_dem_kuerzesten_weg_zensiert_alle_laeufe():
    """Der kürzeste Weg im Gang mit Weg 10 und Start 2 hat 12 Schritte: bei Cap 5 erreicht kein Lauf eine gute Politik, der erste Treffer fehlt (cap + 1), die Läufe zählen mit dem Cap."""
    g = G.Gang(10, a=2, gamma=0.99)
    r = S.sarsa_lauf(g, 1, [0.0, 0.9], [0.5, 0.5], [0.1, 0.1], R=4, cap=5, raster=1)
    assert r["zens"].all() and (r["steps"] == 5).all() and (r["erster"] == 6).all()
    z = Ev.zerlegung(r["steps"], r["erster"], r["zens"], 5, [0.0, 0.9])
    assert all(row["zensiert"] == 1.0 and row["schritte"] == 5.0 and row["erster"] == 5.0 and row["danach_mittel"] == 0.0 for row in z)
    assert z[1]["verh"] == pytest.approx(1.0)


def test_zensur_wird_mitgezaehlt_und_nicht_verschwiegen():
    g = G.Gang(10, a=2, gamma=0.99)
    r = S.sarsa_lauf(g, 4, [0.0], [0.2], [0.05], R=5, cap=20, raster=1)
    z = Ev.zerlegung(r["steps"], r["erster"], r["zens"], 20, [0.0])[0]
    assert z["zensiert"] == pytest.approx(r["zens"].mean()) and z["schritte"] <= 20


def test_n_weit_ueber_der_episodenlaenge_ist_monte_carlo(pfad19):
    gid, ngr = P.gruppen(pfad19, 4)
    a, _ = Na.lerne_online_n_merkmal(pfad19, 5, 3, 6, [1 << 20, P.MC], [0.1, 0.1], gid, ngr)
    assert (a[:, 0] == a[:, 1]).all()


def test_eine_episode_ein_lauf(pfad19):
    gid, ngr = P.gruppen(pfad19, 1)
    eg, eb = Na.lerne_online_n_merkmal(pfad19, 2, 1, 1, [1], [0.5], gid, ngr)
    assert eg.shape == eb.shape == (1, 1, 1) and np.isfinite(eg).all() and eg[0, 0, 0] > 0


def test_alpha_null_laesst_den_startwert_stehen(pfad19):
    gid, ngr = P.gruppen(pfad19, 2)
    eg, _ = Na.lerne_online_n_merkmal(pfad19, 2, 2, 4, [1, 4], [0.0, 0.0], gid, ngr, v0=-0.5)
    assert (eg == eg[0]).all()


def test_eine_einzige_gruppe_hat_den_boden_der_streuung(pfad19):
    """Gruppengröße 19: ein Gewicht für alle Fächer; V* hat den Mittelwert 0, der Boden in gleichem Gewicht ist die Streuung von V*: √(Σ k²/100 / 19) = √0,3."""
    assert Fx.boden(pfad19, 19, "G") == pytest.approx(np.sqrt(0.3))
    gid, ngr = P.gruppen(pfad19, 19)
    assert ngr == 1 and (gid[1:20] == 0).all() and gid[0] == gid[20] == 1


def test_gruppen_teilen_den_pfad_in_bloecke(pfad19):
    for gs, ngr in ((1, 19), (2, 10), (4, 5), (10, 2)):
        gid, n = P.gruppen(pfad19, gs)
        assert n == ngr and gid[0] == gid[20] == ngr and max(gid[1:20]) == ngr - 1
        groesse = np.bincount(gid[1:20], minlength=ngr)
        assert list(groesse[:-1]) == [gs] * (ngr - 1) and groesse[-1] == 19 - gs * (ngr - 1)


def test_gang_mit_p_eins_rutscht_immer_und_bricht_nicht_ab():
    g = G.Gang(5, a=2, gamma=0.99, p=1.0)
    assert 0 < g.Vstar < 10
    r = S.sarsa_lauf(g, 3, [0.0], [0.2], [0.1], R=2, cap=300, raster=10)
    assert r["steps"].shape == (1, 2)


def test_unbekannte_zellen_werfen_einen_klaren_fehler():
    with pytest.raises((FileNotFoundError, KeyError)):
        D.naeherung(5, 0.0)
    with pytest.raises(KeyError):
        D.offpol("T1", "gibt es nicht", "ois")
    with pytest.raises((FileNotFoundError, KeyError)):
        D.gang(15, 0.0)


def test_offpol_ohne_abweichung_hat_das_gewicht_eins():
    assert O.ess_anteil(F(0), 16) == 1 and O.ess_anteil(F(2, 5), 1) == 1
    d = O.hand_fahrt()
    d.pi = d.b                                            # Ziel- gleich Verhaltenspolitik: ρ = 1, das ois-Gewicht ist überall 1
    for t in range(4):
        for n in (1, 2, 3):
            assert O.ziel_ois(d, t, n)[1] == 1


def test_handinstanz_horizont_endet_am_fahrtende():
    d = O.hand_fahrt()
    assert O.horizont(d, 2, 5) == 2 and O.horizont(d, 0, 10) == 4 and O.horizont(d, 0, 3) == 3
