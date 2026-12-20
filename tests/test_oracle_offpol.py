"""Handinstanz des Off-policy-Absatzes (Reiter 3) in Brüchen: vier Ziele (ois, pdcv, Tree Backup, Retrace(1)), ESS-Anteil, Eigenschaften."""

from fractions import Fraction as F

import pytest

import msv_offpol as O


def test_hand_tabelle_gleich_den_handwerten():
    zeilen = {(t, n): (g, w, pd, tr, rt) for t, n, g, w, pd, tr, rt in O.hand_tabelle()}
    assert set(zeilen) == set(O.HANDWERTE)
    for (t, n), h in O.HANDWERTE.items():
        assert zeilen[(t, n)] == (h["ois"], h["W"], h["pdcv"], h["tree"], h["retrace"])


def test_werte_der_tabelle_von_hand():
    """Die drei Zeilen der App: t2, n = 2 (5 / 44/7 / 5 / 5), t1, n = 2 (1 / 11/14 / 1 / 1), t0, n = 3 (1/2 mit Gewicht 0 / 3/2 / 3/2 / 3/2)."""
    d = O.hand_fahrt()
    assert O.ziel_ois(d, 2, 2) == (F(5), F(10, 7))
    assert O.ziel_ois(d, 1, 2) == (F(1), F(10, 7))
    assert O.ziel_rekursion(d, 2, 2, "pdcv") == F(44, 7)
    assert O.ziel_rekursion(d, 1, 2, "pdcv") == F(11, 14)
    assert O.ziel_rekursion(d, 0, 3, "pdcv") == F(3, 2)
    assert O.ziel_ois(d, 0, 3) == (F(1, 2), F(0))


@pytest.mark.parametrize("t", range(4))
def test_bei_n_gleich_1_sind_alle_vier_ziele_gleich(t):
    d = O.hand_fahrt()
    z = {a: O.ziel(d, t, 1, a) for a in O.VERFAHREN}
    assert len(set(z.values())) == 1


@pytest.mark.parametrize("t,n", [(t, n) for t in range(4) for n in (2, 3, 4)])
def test_retrace_gleich_tree_bei_gieriger_zielpolitik(t, n):
    """Bei π ∈ {0, 1} ist min(1, ρ) = π(A|S) überall dort, wo die Faktoren gebraucht werden (ρ ≥ 1 wo π = 1)."""
    d = O.hand_fahrt()
    assert O.ziel(d, t, n, "retrace") == O.ziel(d, t, n, "tree")


def test_tree_und_retrace_ungleich_bei_weicher_zielpolitik():
    d = O.hand_fahrt()
    eps = F(1, 5)
    d.pi = lambda a, s: 1 - 3 * eps / 4 if a == O.OST else eps / 4
    d.b = lambda a, s: F(7, 10) if a == O.OST else F(1, 10)
    unterschiede = [O.ziel(d, t, n, "tree") != O.ziel(d, t, n, "retrace") for t in range(4) for n in (2, 3)]
    assert any(unterschiede)


def test_ess_anteil_exakt_aus_den_gewichten():
    """ESS = (E W)² / E[W²] mit W = q^−(n−1) auf einem Ereignis der Wahrscheinlichkeit q^(n−1): exakt q^(n−1) (an der Handinstanz: 0,7^(n−1))."""
    q = F(7, 10)
    for n in range(1, 8):
        assert O.ess_aus_gewichten(q, n) == q ** (n - 1)
    assert O.ess_anteil(F(2, 5), 3) == F(49, 100)
    assert float(O.ess_anteil(F(2, 5), 8)) == pytest.approx(0.0823543)


def test_ess_anteil_q_aus_eps_b():
    """q = 1 − 0,75 · ε_b: bei ε_b = 0,3 ist q = 0,775 (n = 2: ESS-Anteil q)."""
    assert float(O.ess_anteil(F(3, 10), 2)) == pytest.approx(0.775)
    assert O.ess_anteil(F(3, 10), 1) == 1


def test_bruch_text():
    assert O.bruch_text(F(44, 7)) == "44/7" and O.bruch_text(F(5)) == "5" and O.bruch_text(F(0)) == "0"
