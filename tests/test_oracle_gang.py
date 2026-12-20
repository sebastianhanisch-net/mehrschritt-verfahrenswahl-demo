"""Orakel für den Gang „Schlüssel, dann Tür“ (Reiter 2): Handinstanz in Brüchen gegen den Kern, V* durch Wertiteration, Rutschen als lineares System,
Lauf allein = Lauf im Stapel, Prüfabstand."""

from fractions import Fraction as F

import numpy as np
import pytest

import msv_gang as G
import msv_sarsa as S

PFAD = [0, 1, 1, 1]      # links (nimmt den Schlüssel), dreimal rechts (Tür auf)


def _hand_q():
    """Handinstanz Gang N = 3, Start 1, γ = 9/10, α = 1/2, λ = 4/5: SARSA(λ) mit ersetzenden Spuren in Brüchen, Zustände von Hand mitgeführt."""
    gam, lam, al = F(9, 10), F(4, 5), F(1, 2)
    zust = [(1, 0), (0, 1), (1, 1), (2, 1)]            # (Position, Schlüssel) vor jedem Schritt
    Q, E = {}, {}
    for t, (z, a) in enumerate(zip(zust, PFAD)):
        letzte = t == len(PFAD) - 1
        r = F(10) if letzte else F(0)
        qn = F(0) if letzte else Q.get((zust[t + 1], PFAD[t + 1]), F(0))
        delta = r + gam * qn - Q.get((z, a), F(0))
        for k in E:
            E[k] *= gam * lam
        E[(z, a)] = F(1)
        for k in list(E):
            Q[k] = Q.get(k, F(0)) + al * delta * E[k]
    return Q


def test_handinstanz_brueche():
    c = F(18, 25)
    Q = _hand_q()
    assert Q[((2, 1), 1)] == 5
    assert Q[((1, 1), 1)] == 5 * c == F(18, 5)
    assert Q[((0, 1), 1)] == 5 * c ** 2 == F(324, 125)
    assert Q[((1, 0), 0)] == 5 * c ** 3 == F(5832, 3125)


def test_handinstanz_kern_gleich_brueche(gang_klein):
    """Der Kern mit erzwungener Aktionsfolge liefert dieselben Zahlen; mit λ = 0 bleibt genau ein Eintrag (5) übrig."""
    N = gang_klein.N
    res = S.sarsa_lauf(gang_klein, 7, [0.8, 0.0], [0.5, 0.5], [0.1, 0.1], R=2, cap=10, erzwungen=PFAD)
    Q = res["Q"]
    for ((pos, key), a), v in _hand_q().items():
        assert abs(Q[0, 0, pos + N * key, a] - float(v)) < 1e-14
        assert abs(Q[0, 1, pos + N * key, a] - float(v)) < 1e-14       # beide Läufe haben dieselbe erzwungene Folge
    q0 = Q[1, 0]
    ungleich0 = [(s, a) for s in range(gang_klein.S) for a in (0, 1) if q0[s, a] != 0.0]
    assert ungleich0 == [(2 + N * 1, 1)] and q0[2 + N, 1] == 5.0


def test_vstar_formel_gegen_wertiteration():
    for (n, a, gm) in [(3, 1, 0.9), (10, 2, 0.99), (20, 2, 0.99), (40, 2, 0.99)]:
        g = G.Gang(n, a=a, gamma=gm)
        V = np.zeros(g.S)
        for _ in range(20 * n + 50):
            Vn = np.zeros(g.S)
            for s in range(g.S):
                w = []
                for ak in (0, 1):
                    nx = g.nxt[s, ak]
                    w.append(g.rew[s, ak] + (0.0 if nx == -1 else gm * V[nx]))
                Vn[s] = max(w)
            V = Vn
        assert abs(V[g.start] - g.Vstar) < 1e-9
        assert g.Vstar == pytest.approx(10 * gm ** (a + n - 1))


def test_greedy_wert_hand_q_ist_vstar(gang_klein):
    N = gang_klein.N
    Qb = np.zeros((2, gang_klein.S, 2))
    for ((pos, key), a), v in _hand_q().items():
        Qb[0, pos + N * key, a] = float(v)
    w = gang_klein.greedy_wert(Qb, np.zeros((2, gang_klein.S), dtype=np.int64))
    assert abs(w[0] - 7.29) < 1e-12 and abs(gang_klein.Vstar - 7.29) < 1e-12
    assert w[1] == 0.0                                           # Null-Q, Priorität „links“: nie die Tür
    prio1 = np.ones((2, gang_klein.S), dtype=np.int64)
    assert gang_klein.greedy_wert(np.zeros((2, gang_klein.S, 2)), prio1)[0] == 0.0       # Priorität „rechts“: Tür ohne Schlüssel bleibt zu


def test_rutschen_handinstanz_540_371():
    """N = 2, Start 1, γ = 1/2, p = 1/2: V_C = 420/53, V_B = 180/53, V_A = 540/371; Wertiteration und lineares System der festen Politik stimmen überein."""
    g = G.Gang(2, a=1, gamma=0.5, p=0.5)
    assert abs(g.Vstar - 540 / 371) < 1e-11
    Q = np.zeros((1, g.S, 2))
    Q[0, 1, 0] = 1.0      # A = (1,0): links
    Q[0, 2, 1] = 1.0      # B = (0,1): rechts
    Q[0, 3, 1] = 1.0      # C = (1,1): rechts
    w = g.greedy_wert(Q, np.zeros((1, g.S), dtype=np.int64))
    assert abs(w[0] - 540 / 371) < 1e-12


def test_exakte_bewertung_bei_p_gegen_null_stetig():
    g = G.Gang(5, a=2, gamma=0.99)
    Q = np.zeros((1, g.S, 2))
    for pos in range(1, 5):
        Q[0, pos, 0] = 1.0
    Q[0, 0, 1] = 1.0
    for pos in range(5):
        Q[0, pos + 5, 1] = 1.0
    pr = np.zeros((1, g.S), dtype=np.int64)
    w0 = g.greedy_wert(Q, pr)[0]
    g.p = 1e-14
    w1 = g.greedy_wert(Q, pr)[0]
    assert abs(w0 - w1) < 1e-9 and abs(w0 - g.Vstar) < 1e-12


def test_lauf_allein_gleich_lauf_im_stapel():
    g = G.Gang(10, a=2, gamma=0.99)
    lam, al, ep = [0.0, 0.9, 0.9], [0.5, 0.5, 1.0], [0.1, 0.1, 0.2]
    R = 3
    st = S.sarsa_lauf(g, 99, lam, al, ep, R=R, cap=6000)
    for c in range(3):
        for r in range(R):
            e = S.sarsa_lauf(g, 99, [lam[c]], [al[c]], [ep[c]], R=1, cap=6000, lauf0=r)
            assert e["steps"][0, 0] == st["steps"][c, r] and e["zens"][0, 0] == st["zens"][c, r] and e["erster"][0, 0] == st["erster"][c, r]


def test_lauf_allein_gleich_lauf_im_stapel_mit_rutschen():
    g = G.Gang(8, a=2, gamma=0.99, p=0.2)
    st = S.sarsa_lauf(g, 31, [0.0, 0.9], [0.2, 0.2], [0.1, 0.1], R=3, cap=4000)
    for c, lam in enumerate([0.0, 0.9]):
        for r in range(3):
            e = S.sarsa_lauf(g, 31, [lam], [0.2], [0.1], R=1, cap=4000, lauf0=r)
            assert e["steps"][0, 0] == st["steps"][c, r] and e["erster"][0, 0] == st["erster"][c, r]


def test_erster_treffer_ist_fuer_alle_lambda_derselbe():
    """Solange Q überall 0 ist, hängt die Bahn nicht von λ ab: derselbe Schritt für die ersten Treffer (gleiche Würfe, gleiche ε)."""
    g = G.Gang(10, a=2, gamma=0.99)
    st = S.sarsa_lauf(g, 5, [0.0, 0.9, 1.0], [0.5, 0.5, 0.5], [0.1, 0.1, 0.1], R=20, cap=6000)
    assert (st["erster"][0] == st["erster"][1]).all() and (st["erster"][0] == st["erster"][2]).all()
    assert (st["steps"] >= np.minimum(st["erster"], 6000)).all()


def test_pruefabstand_eins_gegen_standardraster():
    g = G.Gang(10, a=2, gamma=0.99)
    args = dict(R=10, cap=6000)
    std = S.sarsa_lauf(g, 77, [0.0, 0.9], [0.2, 0.2], [0.2, 0.05], **args)
    fein = S.sarsa_lauf(g, 77, [0.0, 0.9], [0.2, 0.2], [0.2, 0.05], raster=1, **args)
    fein_n = S.sarsa_lauf(g, 77, [0.0, 0.9], [0.2, 0.2], [0.2, 0.05], raster=1, nur_nach_treffer=True, **args)
    assert (std["erster"] == fein["erster"]).all()
    assert (fein["steps"] <= std["steps"]).all()
    assert (fein["steps"] >= fein["erster"]).all()
    assert (fein["steps"][1] == fein["erster"][1]).all()           # λ = 0,9 braucht nach dem ersten Treffer keinen Schritt mehr (Weg 10, ohne Rutschen)
    assert (fein["steps"] == fein_n["steps"]).all()
    kurz = std["steps"][std["steps"] <= 500]
    assert (kurz % 25 == 0).all()


def test_zerlegung_summiert():
    import msv_evaluation as Ev
    g = G.Gang(10, a=2, gamma=0.99)
    r = S.sarsa_lauf(g, 3, [0.0, 0.8], [0.2, 0.2], [0.2, 0.05], R=6, cap=6000, raster=1, nur_nach_treffer=True)
    z = Ev.zerlegung(r["steps"], r["erster"], r["zens"], 6000, [0.0, 0.8])
    for row, st, er in zip(z, r["steps"], np.minimum(r["erster"], 6000)):
        assert row["schritte"] == pytest.approx(st.mean())
        assert row["erster"] == pytest.approx(er.mean())
        assert row["danach_mittel"] == pytest.approx((st - er).mean())
