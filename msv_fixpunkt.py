"""Exakter Grenzwert der Online-n-Schritt-TD mit Gruppenmerkmalen für Schrittweite α → 0, je n. Kein Zufall, kein Lerner.

Der Grenzwert w_n löst Φᵀ D (I − Pⁿ) Φ w = Φᵀ D Σ_(k<n) Pᵏ r (P substochastisch: die Masse im Endzustand fällt weg, Wert 0); für MC (n = unendlich) ist
w die Projektion von V* in der Besuchsnorm D. D = erwartete Besuche ab dem Start: das ist die Stichprobenverteilung des Lerners, in beiden Fehlermaßen.
Gemeldet wird der Fehler des Grenzwerts geteilt durch den **Boden** des jeweiligen Maßes (beste Projektion von V* auf die Gruppenmerkmale in diesem Maß).
"""

import numpy as np

import msv_pfad as P

NS = (1, 2, 4, 8, 16, 32, 64, 128, 1000, None)       # None = MC


def _phi(env, gs):
    gid, ngr = P.gruppen(env, gs)
    Phi = np.zeros((env.Sd, ngr))
    for s in range(1, env.N + 1):
        Phi[s, gid[s]] = 1.0
    return Phi


def _fehler(env, V, gew):
    d = V - env.Vstar
    return float(np.sqrt((gew * d * d).sum()))


def _projektion(env, Phi, gew):
    D = np.diag(gew)
    return Phi @ np.linalg.solve(Phi.T @ D @ Phi, Phi.T @ D @ env.Vstar)


def _pr(env):
    """Substochastische Übergangsmatrix auf Sd Zuständen (Endzeilen 0) und Belohnungsvektor."""
    N = env.N
    Pm = np.zeros((env.Sd, env.Sd))
    Pm[1:N + 1, 1:N + 1] = env.P
    r = np.zeros(env.Sd)
    r[1:N + 1] = env.r
    return Pm, r


def gewichte(env, gs, n):
    """Grenzwert-Gewichte w_n der Gruppenmerkmale (n = None: MC)."""
    Phi = _phi(env, gs)
    D = np.diag(env.gew_besuch)
    if n is None:
        return np.linalg.solve(Phi.T @ D @ Phi, Phi.T @ D @ env.Vstar)
    Pm, r = _pr(env)
    I = np.eye(env.Sd)
    Pk = np.eye(env.Sd)
    S = np.zeros(env.Sd)
    for _ in range(n):
        S += Pk @ r
        Pk = Pk @ Pm
    return np.linalg.solve(Phi.T @ D @ (I - Pk) @ Phi, Phi.T @ D @ S)


def boden(env, gs, mass):
    """Boden (beste Projektion von V*) in dem Maß: 'G' gleiches Gewicht je Fach, 'B' Besuchsnorm."""
    gew = env.gew_gleich if mass == "G" else env.gew_besuch
    return _fehler(env, _projektion(env, _phi(env, gs), gew), gew)


def verhaeltnisse(env, gs, mass, ns=NS):
    """Fehler des Grenzwerts je n geteilt durch den Boden des Maßes."""
    gew = env.gew_gleich if mass == "G" else env.gew_besuch
    b = boden(env, gs, mass)
    Phi = _phi(env, gs)
    return [_fehler(env, Phi @ gewichte(env, gs, n), gew) / b for n in ns]
