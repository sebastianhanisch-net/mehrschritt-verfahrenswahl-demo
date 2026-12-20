"""Tabellarisches SARSA(λ) mit ersetzenden Spuren auf dem Gang, im Gleichschritt über Läufe und Einstellungen (SplitMix64).

Zufall nur über `msv_rng`: Ströme 10 (ε-Münze), 11 (zufällige Aktion), 13 (Gleichstand beim Wählen), 14 (feste Priorität je Zustand für die gierige Politik),
40 und 41 (Rutschen: Münze und Richtung; nur bei p > 0 gezogen, bei p = 0 bleiben die Läufe bitgleich). Die Ströme gelten nur innerhalb dieser Demo.
Der Lauf r hat in jeder Einstellung dieselben Würfe (gepaart).

Zielgüte: der exakte Wert der gierigen Politik erreicht mindestens `ziel_anteil` · V*(Start). **Zähleinheit: Umgebungsschritte** bis zu diesem Punkt; der Fortsetzungsrest
heißt Zensur: ein Lauf, der die Zielgüte nach `cap` Schritten nicht erreicht, zählt mit dem Cap und ist als zensiert markiert.
**Prüfabstand** (`raster`): alle `raster` Schritte wird die Güte geprüft; 1 = nach jedem Schritt. Ohne Angabe gilt das Standardraster (alle 25 Schritte bis 500, alle 100 bis 5000,
alle 250 danach), das die Schritte nach oben rundet; ein grobes Raster verfälscht die Zerlegung „erster Treffer / danach“ (Befund der Planprüfung, im README genannt).
"""

import numpy as np

import msv_rng as rng

STROM_ERK, STROM_ZUF, STROM_TIE, STROM_PRIO = 10, 11, 13, 14
STROM_RUTSCH, STROM_RUTSCHAKT = 40, 41


def sarsa_lauf(gang, seed: int, lam, alpha, eps, R: int, cap: int = 60000, ziel_anteil: float = 0.95, lauf0: int = 0, erzwungen=None, raster=None,
               nur_nach_treffer=False):
    """lam, alpha, eps: Listen der Länge C (Einstellungen); R Läufe je Einstellung. Rückgabe dict:
    steps (C, R) (cap bei Zensur), zens (C, R) bool, erster (C, R) Schritt des ersten Treffers der Tür (cap + 1, falls keiner).
    `erzwungen`: nur für Handinstanzen und Tests (feste Aktionsfolge, danach Abbruch; Rückgabe Q, E, erster).
    `nur_nach_treffer`: vor dem ersten Treffer ist Q überall 0, geprüft wird erst danach (Unterschied nur, wenn die feste Priorität bei Q = 0 die Tür zufällig öffnet)."""
    lam = np.asarray(lam, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    eps = np.asarray(eps, dtype=float)
    C = len(lam)
    B = C * R
    lamB = np.repeat(lam, R)
    alB = np.repeat(alpha, R)
    epB = np.repeat(eps, R)
    lauf = lauf0 + np.tile(np.arange(R), C)
    S = gang.S
    gam = gang.gamma
    Q = np.zeros((B, S, 2))
    E = np.zeros((B, S, 2))
    ar = np.arange(B)
    prio = (rng.uniform(seed, STROM_PRIO, lauf[:, None], np.arange(S)[None, :]) < 0.5).astype(np.int64)
    steps = np.full(B, cap, dtype=np.int64)
    fertig = np.zeros(B, bool)
    erster = np.full(B, cap + 1, dtype=np.int64)
    s = np.full(B, gang.start, dtype=np.int64)
    BL = 1024

    def draws(t0):                           # Spalten t0 .. t0 + BL (BL + 1 Stück): Schritt t braucht die Würfe t und t + 1
        z = t0 + np.arange(BL + 1)
        u = rng.uniform(seed, STROM_ERK, lauf[:, None], z[None, :])
        a_z = rng.uniform(seed, STROM_ZUF, lauf[:, None], z[None, :])
        tie = rng.uniform(seed, STROM_TIE, lauf[:, None], z[None, :])
        if gang.p > 0.0:
            ru = rng.uniform(seed, STROM_RUTSCH, lauf[:, None], z[None, :])
            ra = (rng.uniform(seed, STROM_RUTSCHAKT, lauf[:, None], z[None, :]) < 0.5).astype(np.int64)
            tie = (tie, ru, ra)
        return u, a_z, tie

    def waehle(Qs, u, az, tie, t):
        if isinstance(tie, tuple):
            tie = tie[0]
        q0, q1 = Qs[:, 0], Qs[:, 1]
        gier = np.where(q1 > q0, 1, np.where(q1 < q0, 0, (tie[:, t] < 0.5).astype(np.int64)))
        zuf = (az[:, t] < 0.5).astype(np.int64)
        return np.where(u[:, t] < epB, zuf, gier)

    def haltepunkt(t):                       # t = Zahl der gemachten Schritte
        if raster is not None:
            return t % raster == 0
        if t <= 500:
            return t % 25 == 0
        if t <= 5000:
            return t % 100 == 0
        return t % 250 == 0

    u, az, tie = draws(0)
    a = waehle(Q[ar, s], u, az, tie, 0)
    if erzwungen is not None:
        a = np.full(B, int(erzwungen[0]), dtype=np.int64)
    for t in range(cap):
        if t % BL == 0 and t > 0:
            u, az, tie = draws(t)
        tl = t % BL
        akt = ~fertig
        if gang.p > 0.0:
            aex = np.where(tie[1][:, tl] < gang.p, tie[2][:, tl], a)         # ausgeführte Aktion (Rutschen)
        else:
            aex = a
        nx = gang.nxt[s, aex]
        r = gang.rew[s, aex]
        term = (nx == -1)
        snew = np.where(term, 0, nx)
        a2 = waehle(Q[ar, snew], u, az, tie, tl + 1)
        if erzwungen is not None and t + 1 < len(erzwungen):
            a2 = np.full(B, int(erzwungen[t + 1]), dtype=np.int64)
        qn = np.where(term, 0.0, Q[ar, snew, a2])
        delta = r + gam * qn - Q[ar, s, a]
        E *= (gam * lamB)[:, None, None]
        E[ar, s, a] = 1.0
        upd = (alB * delta)[:, None, None] * E
        upd[fertig] = 0.0
        Q += upd
        if term.any():
            erster = np.where(term & (erster > cap) & akt, t + 1, erster)
            E[term] = 0.0
            snew = np.where(term, gang.start, snew)
            a2 = np.where(term, waehle(Q[ar, snew], u, az, tie, tl + 1), a2)
        s, a = snew, a2
        if erzwungen is not None and t + 1 >= len(erzwungen):
            return dict(Q=Q.reshape(C, R, S, 2), E=E.reshape(C, R, S, 2), erster=erster.reshape(C, R))
        if haltepunkt(t + 1):
            offen = ~fertig
            if nur_nach_treffer:
                offen = offen & (erster <= t + 1)
            idx = np.nonzero(offen)[0]
            w = gang.greedy_wert(Q[idx], prio[idx])
            gut = idx[w >= ziel_anteil * gang.Vstar - 1e-12]
            steps[gut] = t + 1
            fertig[gut] = True
            if fertig.all():
                break
    zens = ~fertig
    return dict(steps=steps.reshape(C, R), zens=zens.reshape(C, R), erster=erster.reshape(C, R))
