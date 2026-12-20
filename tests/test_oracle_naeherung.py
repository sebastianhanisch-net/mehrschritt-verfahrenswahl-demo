"""Orakel für Reiter 1 (Näherung durch Gruppenmerkmale): unabhängiger skalarer n-Schritt-Lerner, Handrechnung am 5-Fächer-Pfad, Grenzwert (Fixpunkt) und Boden
gegen eine zweite Rechnung, Lauf allein = Lauf im Stapel."""

import numpy as np
import pytest

import msv_constants as C
import msv_fixpunkt as Fx
import msv_naeherung as Na
import msv_pfad as P


def _fehler_skalar(env, gid, w, gew):
    V = np.array([w[int(g)] for g in gid])
    return P.rms(env, V, gew)


@pytest.mark.parametrize("gs,v0", [(1, 0.0), (4, 0.0), (4, 0.5), (10, -0.5), (2, 0.0)])
def test_vektorisierter_lerner_gleich_skalarem_orakel(pfad19, gs, v0):
    """Fünf Einstellungen (n, α) und drei Läufe über 4 Episoden; Abweichung unter 1e-12 in beiden Maßen (Rechenwege: einsum über den Stapel gegen reine Python-Schleifen)."""
    gid, ngr = P.gruppen(pfad19, gs)
    n = [1, 2, 4, 16, P.MC]
    alpha = [0.3, 0.2, 0.1, 0.05, 0.02]
    seed, R, E = 4711, 3, 4
    eg, eb = Na.lerne_online_n_merkmal(pfad19, seed, R, E, n, alpha, gid, ngr, v0=v0)
    assert eg.shape == (E, len(n), R)
    for c in range(len(n)):
        for r in range(R):
            for e in range(1, E + 1):
                w = Na.lerne_online_n_skalar(pfad19, seed, r, e, n[c], alpha[c], gid, ngr, v0=v0)
                assert abs(_fehler_skalar(pfad19, gid, w, pfad19.gew_gleich) - eg[e - 1, c, r]) < 1e-12
                assert abs(_fehler_skalar(pfad19, gid, w, pfad19.gew_besuch) - eb[e - 1, c, r]) < 1e-12


def test_lauf_allein_gleich_lauf_im_stapel(pfad19):
    gid, ngr = P.gruppen(pfad19, 4)
    n, alpha = [1, 4, 16], [0.2, 0.1, 0.05]
    st, _ = Na.lerne_online_n_merkmal(pfad19, 9, 4, 5, n, alpha, gid, ngr)
    for r in range(4):
        e, _ = Na.lerne_online_n_merkmal(pfad19, 9, 1, 5, n, alpha, gid, ngr, lauf0=r)
        assert (e[:, :, 0] == st[:, :, r]).all()


def test_start_wert_ist_der_fehler_vor_der_ersten_episode(pfad19):
    """Mit α = 0 bleibt der Anfangswert stehen: der Fehler ist der des Startwerts in jeder Episode (App: „Der Startwert allein hat den Fehler …“)."""
    gid, ngr = P.gruppen(pfad19, 4)
    eg, _ = Na.lerne_online_n_merkmal(pfad19, 3, 2, 3, [1, 8], [0.0, 0.0], gid, ngr, v0=0.5)
    V = np.zeros(pfad19.Sd)
    V[1:pfad19.N + 1] = 0.5
    erwartet = P.rms(pfad19, V, pfad19.gew_gleich)
    assert np.allclose(eg, erwartet, atol=1e-12)


def test_pfad5_von_hand(pfad5):
    """Fundamentalmatrix des symmetrischen Pfads mit 5 Fächern: G(i, j) = 2 · min(i, j) · (6 − max(i, j)) / 6; ab Fach 3 sind die erwarteten Besuche (1, 2, 3, 2, 1)."""
    assert pfad5.Vstar[1:6] == pytest.approx([-2 / 3, -1 / 3, 0, 1 / 3, 2 / 3])
    assert pfad5.start == 3
    assert pfad5.gew_gleich[1:6] == pytest.approx([0.2] * 5)
    assert pfad5.gew_besuch[1:6] == pytest.approx(np.array([1, 2, 3, 2, 1]) / 9)


@pytest.mark.parametrize("n", [1, 2, 4, 8, 16, 32, None])
def test_grenzwert_der_tabelle_ist_vstar(pfad19, n):
    """Ohne Näherung (Gruppengröße 1) hat jedes n denselben Fixpunkt V*: Boden 0."""
    w = Fx.gewichte(pfad19, 1, n)
    assert w == pytest.approx(pfad19.Vstar[1:20], abs=1e-9)


def test_grenzwert_und_boden_gegen_zweite_rechnung(pfad19):
    """Zweite Rechnung ohne Fixpunkt-Gleichung: das Verfahren (n = 1, Gruppe 4) mit sehr kleinem α und vielen Episoden läuft im Mittel zum Grenzwert.
    Hier genügt die Prüfung der Fixpunktgleichung selbst: Φᵀ D (V̂ − R_n − Pⁿ V̂) = 0 mit den Besuchsgewichten D."""
    for gs in (2, 4, 10):
        Phi = Fx._phi(pfad19, gs)
        D = np.diag(pfad19.gew_besuch)
        Pm, r = Fx._pr(pfad19)
        for n in (1, 3, 8):
            w = Fx.gewichte(pfad19, gs, n)
            Pk, S = np.eye(pfad19.Sd), np.zeros(pfad19.Sd)
            for _ in range(n):
                S += Pk @ r
                Pk = Pk @ Pm
            v = Phi @ w
            assert np.abs(Phi.T @ D @ (S + Pk @ v - v)).max() < 1e-10


def test_monte_carlo_grenzwert_ist_projektion_von_vstar(pfad19):
    """MC-Grenzwert = beste Projektion von V* in der Besuchsnorm: gleiche Werte wie `projektion`, und jede Störung eines Gewichts macht den Fehler größer."""
    for gs in (2, 4, 10):
        gid, ngr = P.gruppen(pfad19, gs)
        Phi = Fx._phi(pfad19, gs)
        w = Fx.gewichte(pfad19, gs, None)
        V, fehler = P.projektion(pfad19, gid, ngr, pfad19.gew_besuch)
        assert (Phi @ w) == pytest.approx(V, abs=1e-9)
        assert Fx._fehler(pfad19, Phi @ w, pfad19.gew_besuch) == pytest.approx(fehler, abs=1e-9)
        for k in range(Phi.shape[1]):
            for d in (0.01, -0.01):
                w2 = w.copy()
                w2[k] += d
                assert Fx._fehler(pfad19, Phi @ w2, pfad19.gew_besuch) >= fehler - 1e-12


def test_boden_gruppe1_ist_null_und_waechst_mit_der_gruppe(pfad19):
    assert Fx.boden(pfad19, 1, "G") == pytest.approx(0.0, abs=1e-12)
    assert Fx.boden(pfad19, 1, "B") == pytest.approx(0.0, abs=1e-12)
    for m in ("G", "B"):
        b = [Fx.boden(pfad19, g, m) for g in (1, 2, 4, 10)]
        assert b == sorted(b) and b[1] > 0


def test_grenzwert_faellt_mit_n_und_erreicht_den_boden(pfad19):
    """Besuchsnorm: Fehler des Grenzwerts / Boden ist für n = 1 am größten, fällt mit n und ist bei Monte Carlo genau 1 (der Boden), bei n = 1000 bis auf 1 % erreicht.
    In gleichem Gewicht ist Monte Carlo nicht der beste Wert (der Lerner sieht die Besuchsverteilung): dort nur n = 1 gegen n = 1000."""
    for gs in (2, 4, 10):
        v = Fx.verhaeltnisse(pfad19, gs, "B")
        assert v[0] == max(v)
        assert all(a >= b - 1e-9 for a, b in zip(v[:-1], v[1:]))
        assert v[-1] == pytest.approx(1.0, abs=1e-9) and v[-2] < 1.01
        vg = Fx.verhaeltnisse(pfad19, gs, "G")
        assert vg[0] > vg[-2]


def test_fixpunkt_n1_gruppe4_besuchsnorm_und_gleiches_gewicht(pfad19):
    """Zahlen einer unabhängigen Rechnung: Gruppe 4, n = 1: 2,519 in der Besuchsnorm, 3,272 in gleichem Gewicht."""
    assert Fx.verhaeltnisse(pfad19, 4, "B", ns=(1,))[0] == pytest.approx(2.519, abs=5e-4)
    assert Fx.verhaeltnisse(pfad19, 4, "G", ns=(1,))[0] == pytest.approx(3.272, abs=5e-4)


def test_gitter_der_demo_steht_wie_vorgesehen():
    assert C.NS == (1, 2, 4, 8, 16, 32, 64, P.MC) and len(C.ALPHAS) == 14 and C.ALPHAS[0] == 0.0001 and C.ALPHAS[-1] == 1.0
    assert (C.EPISODEN, C.LAEUFE, C.SEED_ABSTIMMEN, C.SEED_MESSEN) == (1000, 60, 1101, 2202)
