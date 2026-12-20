"""Online-n-Schritt-TD mit linearer Näherung durch Gruppenmerkmale (state aggregation, semi-gradient) auf dem Zufallspfad.

V(s) = w[gruppe(s)]; Gruppengröße 1 ist die Tabelle. In-place wie bei Sutton/Barto Kap. 7: im Zeitschritt tau wird V(S_tau) sofort
geändert, das Ziel liest den aktuellen Wert V(S_(tau+n)). n = MC (1 << 40) ist Monte Carlo (every-visit). Der Anfangswert der Gruppengewichte
ist `v0` (0 = „Orakel-Start“: auf dem 19-Fächer-Pfad der Mittelwert von V*, kein neutraler Start).

Vektorisiert über Einstellungen (n, α) und Läufe in einem Stapel; der Lauf r hat in jeder Einstellung dieselben Würfe (gepaart).
Rückgabe: Fehler (E, C, R) nach jeder Episode in zwei Maßen, gleiches Gewicht je Fach (Hauptmaß) und Besuchsnorm (Variante).
"""

import numpy as np

import msv_pfad as P


def lerne_online_n_merkmal(env, seed, R, E, n, alpha, gid, ngr, v0=0.0, lauf0=0):
    """Rückgabe (err_gleich, err_besuch), je (E, C, R): RMS gegen V* nach jeder Episode."""
    n = np.asarray(n, dtype=np.int64)
    alpha = np.asarray(alpha, dtype=float)
    C = len(n)
    G1 = ngr + 1
    W = np.zeros((C, R, G1))
    W[:, :, :ngr] = v0
    base = ((np.arange(C)[:, None] * R + np.arange(R)[None, :]) * G1)
    rk = np.arange(R)
    err_g = np.zeros((E, C, R))
    err_b = np.zeros((E, C, R))
    laeufe = lauf0 + np.arange(R)
    for ep in range(E):
        b = env.episoden(seed, laeufe, ep)
        order, Ls, traj, Gmc, rew, ks, Lmax = P.vorbereiten(b)
        Ws = W[:, order, :].copy()
        Wf = Ws.reshape(-1)
        for tau in range(Lmax):
            k = int(ks[tau])
            m = np.minimum(n[:, None], (Ls[:k] - tau)[None, :])
            p = tau + m
            St = traj[:k, tau]
            Sp = traj[rk[:k][None, :], p]
            bs = base[:, :k]
            Gp = Gmc[rk[:k][None, :], p]
            G = Gmc[:k, tau][None, :] - Gp + Wf[bs + gid[Sp]]
            idx = bs + gid[St][None, :]
            Wf[idx] += alpha[:, None] * (G - Wf[idx])
        W[:, order, :] = Ws
        d = W[:, :, gid] - env.Vstar
        err_g[ep] = np.sqrt(np.einsum("crs,s->cr", d * d, env.gew_gleich))
        err_b[ep] = np.sqrt(np.einsum("crs,s->cr", d * d, env.gew_besuch))
    return err_g, err_b


def lerne_online_n_skalar(env, seed, lauf, E, n, alpha, gid, ngr, v0=0.0):
    """Unabhängiger Rechenweg (Orakel für die Tests): ein Lauf, eine Einstellung, reine Python-Schleifen nach dem Pseudocode von Sutton/Barto 7.2.
    Liest die Bahn aus denselben Episodendaten, rechnet die n-Schritt-Rückgabe aber aus den Belohnungen selbst (nicht aus der Restsummen-Tabelle).
    Rückgabe die Gewichte nach E Episoden (Liste, Länge ngr + 1)."""
    w = [v0] * ngr + [0.0]
    for ep in range(E):
        b = env.episoden(seed, [lauf], ep)
        L = int(b.L[0])
        traj = [int(x) for x in b.traj[0, :L + 1]]
        rew = [float(x) for x in b.rew[0, :L]]
        for tau in range(L):
            m = min(n, L - tau)
            G = sum(rew[tau:tau + m]) + w[int(gid[traj[tau + m]])]
            g = int(gid[traj[tau]])
            w[g] += alpha * (G - w[g])
    return w
