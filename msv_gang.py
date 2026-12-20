"""Der Gang „Schlüssel, dann Tür“ (Vehikel der Verzögerung, Reiter 2): Steuern, tabellarisch, optional mit Rutschen.

Positionen 0..N−1 auf einer Linie. Der Schlüssel liegt in Position 0 (wird beim Betreten genommen und bleibt), die Tür hinter Position N−1.
Aktionen 0 = links, 1 = rechts. Rechts aus N−1 mit Schlüssel: Tür auf, Belohnung `ziel` (+10, die einzige Belohnung), Episodenende; ohne Schlüssel bleibt man stehen.
Links aus 0 bleibt man stehen. Start in Position `a` (2) ohne Schlüssel. Zustand s = pos + N · Schlüssel. γ = 0,99.
Kürzester Weg: a Schritte links, N Schritte rechts (a + N Schritte), V*(Start) = ziel · γ^(a+N−1) (p = 0).
Mit Rutschen p > 0: mit Wahrscheinlichkeit p wird statt der gewählten Aktion eine zufällige (links/rechts je 1/2) ausgeführt;
V* per Wertiteration, die Politikbewertung exakt per linearem System.
"""

import numpy as np


class Gang:
    def __init__(self, N: int, a: int = 2, gamma: float = 0.99, ziel: float = 10.0, p: float = 0.0):
        self.N, self.a, self.gamma, self.ziel, self.p = N, a, gamma, ziel, p
        self.S = 2 * N
        self.start = a
        self.Vstar = ziel * gamma ** (a + N - 1)
        self.nxt = np.zeros((self.S, 2), dtype=np.int64)      # Folgezustand (Endmarke −1)
        self.rew = np.zeros((self.S, 2))
        for key in (0, 1):
            for pos in range(N):
                s = pos + N * key
                if pos == 0:
                    nl = s
                else:
                    npos = pos - 1
                    nk = 1 if npos == 0 else key
                    nl = npos + N * nk
                self.nxt[s, 0] = nl
                if pos == N - 1:
                    if key == 1:
                        self.nxt[s, 1] = -1
                        self.rew[s, 1] = ziel
                    else:
                        self.nxt[s, 1] = s
                else:
                    self.nxt[s, 1] = (pos + 1) + N * key
        self.maxweg = a + N + 4
        self.T = np.zeros((2, self.S, self.S))                  # Übergangsmatrizen je Aktion (die Endmarke fällt weg)
        for s in range(self.S):
            for ak in (0, 1):
                if self.nxt[s, ak] >= 0:
                    self.T[ak, s, self.nxt[s, ak]] = 1.0
        if p > 0.0:
            V = np.zeros(self.S)
            for _ in range(60 * (N + 10)):
                Q2 = self.rew + gamma * (self.T @ V).T
                Qm = (1 - p) * Q2 + p * 0.5 * Q2.sum(axis=1, keepdims=True)
                Vn = Qm.max(axis=1)
                if np.max(np.abs(Vn - V)) < 1e-13:
                    V = Vn
                    break
                V = Vn
            self.Vstar = float(V[self.start])
            self.Vtab = V

    def greedy_wert(self, Q, prio):
        """Exakter Wert der gierigen Politik (feste Priorität `prio` bei Gleichstand) ab dem Start, für B Q-Tabellen (B, S, 2). Rückgabe (B,).
        Ohne Rutschen: die gierige Politik wird abgelaufen (höchstens `maxweg` Schritte, sonst Wert 0: Schleife oder zu lang).
        Mit Rutschen: lineares System (I − γ P_π) V = r_π, für alle Tabellen zugleich gelöst."""
        B = Q.shape[0]
        if self.p > 0.0:
            S = self.S
            act = np.where(Q[:, :, 1] > Q[:, :, 0], 1, np.where(Q[:, :, 1] < Q[:, :, 0], 0, prio))
            w1 = (1 - self.p) * (act == 1) + self.p * 0.5
            w0 = (1 - self.p) * (act == 0) + self.p * 0.5
            A = np.eye(S)[None] - self.gamma * (w0[:, :, None] * self.T[0][None] + w1[:, :, None] * self.T[1][None])
            r = w0 * self.rew[:, 0][None] + w1 * self.rew[:, 1][None]
            V = np.linalg.solve(A, r[:, :, None])[:, :, 0]
            return V[:, self.start]
        ar = np.arange(B)
        s = np.full(B, self.start, dtype=np.int64)
        wert = np.zeros(B)
        lebt = np.ones(B, bool)
        for t in range(self.maxweg):
            q0, q1 = Q[ar, s, 0], Q[ar, s, 1]
            act = np.where(q1 > q0, 1, np.where(q1 < q0, 0, prio[ar, s]))
            nx = self.nxt[s, act]
            r = self.rew[s, act]
            fertig = lebt & (nx == -1)
            wert[fertig] = r[fertig] * self.gamma ** t
            lebt &= ~fertig
            s = np.where(nx == -1, 0, nx)
            if not lebt.any():
                break
        return wert
