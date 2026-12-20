"""Der Zufallspfad (Vehikel der Näherung, Reiter 1): Zustände 1..N in einer Reihe, Start in der Mitte, Enden links (Belohnung −1) und rechts (+1), γ = 1.

Das exakte V* kommt aus einem linearen System, nie aus Stichproben. Zwei Fehlermaße (BEGRIFFE der Linie):
* **gleiches Gewicht je Fach** (Hauptmaß, wie Sutton/Barto Abb. 7.2 und 9.2): `gew_gleich[s] = 1/N`;
* **Besuchsnorm** (Variante): `gew_besuch[s]` = erwartete Besuche ab dem Start, normiert (Stichprobenverteilung des Lerners).

Zufall nur über `msv_rng` (SplitMix64, zählerbasiert). Die Wege hängen nicht von den gelernten Werten ab; sie werden aus (Zufalls-Seed, Strom, Lauf,
Zähler = Episode · TMAX + Schritt) gezogen. Alle Verfahren sehen je Lauf und Episode dieselben Daten (gepaart).
Zähleinheit: eine Zustandsaktualisierung je besuchtem Zustand und Zeitschritt; jedes Verfahren macht je Episode genau L Aktualisierungen.
"""

import numpy as np

import msv_rng as rng

STROM_PFAD = 30
TMAX = 1 << 13
MC = 1 << 40            # „n = unendlich“: Monte Carlo (every-visit, konstantes α)


class Batch:
    """Daten einer Episode für R Läufe: traj (R, Lmax+1), L (R,), rew (R, Lmax), Gmc (R, Lmax+1) (Restsumme, Gmc[L] = 0)."""

    def __init__(self, traj, L, rew, Gmc):
        self.traj, self.L, self.rew, self.Gmc = traj, L, rew, Gmc


class Pfadwelt:
    """Zufallspfad: Zustände 1..N, Start `start`, Endzustände 0 und N+1; γ = 1. `p_rechts` = Wahrscheinlichkeit des Schritts nach rechts."""

    def __init__(self, N: int = 19, p_rechts: float = 0.5, r_links: float = -1.0, r_rechts: float = 1.0, start=None):
        self.N, self.Sd, self.p, self.gamma = N, N + 2, p_rechts, 1.0
        self.r_links, self.r_rechts = r_links, r_rechts
        self.start = (N + 1) // 2 if start is None else start
        P = np.zeros((N, N))
        r = np.zeros(N)
        for i in range(N):                       # Zustand s = i + 1
            if i + 1 < N:
                P[i, i + 1] += p_rechts
            else:
                r[i] += p_rechts * r_rechts
            if i - 1 >= 0:
                P[i, i - 1] += 1 - p_rechts
            else:
                r[i] += (1 - p_rechts) * r_links
        self.P, self.r = P, r
        self.Vstar = np.zeros(self.Sd)
        self.Vstar[1:N + 1] = np.linalg.solve(np.eye(N) - P, r)
        self.gew_gleich = np.zeros(self.Sd)
        self.gew_gleich[1:N + 1] = 1.0 / N
        e0 = np.zeros(N)
        e0[self.start - 1] = 1.0
        v = np.linalg.solve((np.eye(N) - P).T, e0)       # erwartete Besuche ab dem Start (Fundamentalmatrix)
        self.gew_besuch = np.zeros(self.Sd)
        self.gew_besuch[1:N + 1] = v / v.sum()

    def episoden(self, seed: int, laeufe, ep: int) -> Batch:
        laeufe = np.asarray(laeufe, dtype=np.int64)
        R, N = len(laeufe), self.N
        B = 1024
        while True:
            z = ep * TMAX + np.arange(B)
            u = rng.uniform(seed, STROM_PFAD, laeufe[:, None], z[None, :])
            pos = self.start + np.cumsum(np.where(u < self.p, 1, -1), axis=1)
            hit = (pos <= 0) | (pos >= N + 1)
            if hit.any(axis=1).all():
                break
            B *= 2
            if B > TMAX:
                raise RuntimeError("Episode länger als TMAX")
        first = hit.argmax(axis=1)
        L = first + 1
        Lmax = int(L.max())
        ar = np.arange(R)
        traj = np.empty((R, Lmax + 1), dtype=np.int64)
        traj[:, 0] = self.start
        traj[:, 1:] = pos[:, :Lmax]
        endwert = pos[ar, first]
        t = np.arange(Lmax + 1)[None, :]
        traj = np.where(t > L[:, None], endwert[:, None], traj)
        rend = np.where(endwert == 0, self.r_links, self.r_rechts)
        rew = np.zeros((R, Lmax))
        rew[ar, L - 1] = rend
        Gmc = np.where(t < L[:, None], rend[:, None], 0.0)        # γ = 1: jede Restsumme ist die Endbelohnung
        return Batch(traj, L, rew, Gmc)


def vorbereiten(b: Batch):
    """Läufe nach Länge sortieren (lange zuerst), damit im Zeitschritt tau nur die ersten k Läufe noch laufen."""
    order = np.argsort(-b.L, kind="stable")
    Ls = b.L[order]
    Lmax = int(Ls[0])
    ks = (Ls[None, :] > np.arange(Lmax)[:, None]).sum(axis=1)
    return order, Ls, b.traj[order], b.Gmc[order], b.rew[order], ks, Lmax


def gruppen(env: Pfadwelt, gs: int):
    """gid[s] = Gruppe des Zustands s (Fächer 1..N in Blöcken der Größe gs); die Endzustände bekommen die Hilfsgruppe ngr (Gewicht bleibt 0)."""
    N = env.N
    ngr = -(-N // gs)
    gid = np.full(env.Sd, ngr, dtype=np.int64)
    for s in range(1, N + 1):
        gid[s] = (s - 1) // gs
    return gid, ngr


def projektion(env: Pfadwelt, gid, ngr, gew):
    """Beste Projektion von V* auf Gruppenmerkmale im Maß `gew` (gewichtetes Gruppenmittel). Rückgabe (V, RMS-Fehler) = Boden des Fehlers."""
    V = np.zeros(env.Sd)
    for g in range(ngr):
        m = (gid == g)
        V[m] = (gew[m] * env.Vstar[m]).sum() / gew[m].sum()
    d = V - env.Vstar
    return V, float(np.sqrt((gew * d * d).sum()))


def rms(env: Pfadwelt, V, gew):
    """RMS-Fehler gegen V* im Maß `gew` für ein Array V (..., Sd)."""
    d = V - env.Vstar
    return np.sqrt(np.einsum("...s,s->...", d * d, gew))
