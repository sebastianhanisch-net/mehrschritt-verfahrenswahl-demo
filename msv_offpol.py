"""Reiter 3 „Fremde Daten, langes Fenster“: die Handinstanz in Brüchen (Rekursion) und der ESS-Anteil. Die gemessenen Tabellen stehen in `data/msv_offpol_tabellen.csv`
und werden über `msv_daten.py` geladen; hier wird nichts gelernt.

Gang 1 × 4 (Zustände 0, 1, 2, Ziel 3), ohne Rutschen, Belohnung +10 nur beim Betreten des Ziels, γ = 1/2. Zielpolitik π: immer Osten (gierig).
Verhalten b: Osten 7/10, jede andere Aktion 1/10 (ε_b = 0,4); Umrechnungsfaktor ρ = π/b: Osten 10/7, sonst 0. Aktuelle Schätzung Q(0,O) = 2, Q(1,O) = 3, Q(2,O) = 4,
alles andere 0; Erwartungs-Bootstrap V(s) = Σ_a π(a|s) Q(s,a). Daten: vier Übergänge (0,O) → 1; (1,N) → 1; (1,O) → 2; (2,O), +10, Ziel.

Vier Ziele für n Schritte ab dem Übergang t (Gleichungen 7.11, 7.14, 7.16 aus Sutton/Barto 2018, 7.3 bis 7.6, und Retrace nach Munos u. a. 2016):
* ois (gewöhnliche Gewichte): G = Σ_(i<h) γⁱ R + γʰ V(S'), Gewicht W = Π ρ über die Schritte 1 bis h−1;
* pdcv (per-decision mit Kontrollvariate): G_t = R_t + γ [V(S'_t) + ρ_(t+1) (G_(t+1) − Q(S_(t+1), A_(t+1)))];
* Tree Backup: dieselbe Rekursion mit π(A|S) statt ρ;
* Retrace(1): dieselbe Rekursion mit min(1, ρ).
Bei n = 1 sind alle vier gleich. Bei gieriger Zielpolitik sind Tree Backup und Retrace(1) gleich (π ∈ {0, 1}, ρ ≥ 1 wo π = 1).
"""

from dataclasses import dataclass
from fractions import Fraction as F
from typing import Callable

GAMMA = F(1, 2)
NORD, OST = 0, 1
VERFAHREN = ("ois", "pdcv", "tree", "retrace")


@dataclass
class Fahrt:
    """Eine gespeicherte Fahrt: Zustand, Aktion, Belohnung, Folgezustand, Endmarke je Übergang; Q-Tabelle als Wörterbuch; π und b als Funktionen (a, s) → Bruch."""
    S: list
    A: list
    R: list
    S2: list
    TERM: list
    Q: dict
    pi: Callable
    b: Callable
    gamma: F = GAMMA
    aktionen: tuple = (0, 1, 2, 3)

    def q(self, s, a):
        return self.Q.get((s, a), F(0))

    def rho(self, t):
        return self.pi(self.A[t], self.S[t]) / self.b(self.A[t], self.S[t])

    def v(self, s):
        """Erwartungs-Bootstrap V(s) = Σ_a π(a|s) Q(s,a)."""
        return sum(self.pi(a, s) * self.q(s, a) for a in self.aktionen)

    def zahl(self):
        return len(self.S)


def hand_fahrt():
    return Fahrt(S=[0, 1, 1, 2], A=[OST, NORD, OST, OST], R=[F(0), F(0), F(0), F(10)], S2=[1, 1, 2, 3], TERM=[False, False, False, True],
                 Q={(0, OST): F(2), (1, OST): F(3), (2, OST): F(4)},
                 pi=lambda a, s: F(1) if a == OST else F(0), b=lambda a, s: F(7, 10) if a == OST else F(1, 10))


def horizont(d: Fahrt, t, n):
    """Zahl der Übergänge, die das Ziel ab t nutzt: höchstens n, höchstens bis zum Ende der gespeicherten Fahrt."""
    return min(n, d.zahl() - t)


def ziel_ois(d: Fahrt, t, n):
    """(G, W) nach Gleichung 7.11 mit Erwartungs-Bootstrap am Ende; W = Produkt der Umrechnungsfaktoren der Schritte t+1 bis t+h−1."""
    h = horizont(d, t, n)
    G = sum((d.gamma ** i) * d.R[t + i] for i in range(h))
    last = t + h - 1
    if not d.TERM[last]:
        G += d.gamma ** h * d.v(d.S2[last])
    W = F(1)
    for i in range(1, h):
        W *= d.rho(t + i)
    return G, W


def _faktor(d: Fahrt, art):
    return {"pdcv": d.rho, "tree": lambda t: d.pi(d.A[t], d.S[t]), "retrace": lambda t: min(F(1), d.rho(t))}[art]


def ziel_rekursion(d: Fahrt, t, n, art):
    """G_t = R_t + γ [ V(S'_t) + c_(t+1) (G_(t+1) − Q(S_(t+1), A_(t+1))) ] mit c = ρ (pdcv), π(A|S) (tree), min(1, ρ) (retrace); Ende nach h Übergängen."""
    c = _faktor(d, art)
    last = t + horizont(d, t, n) - 1

    def g(u):
        inner = F(0) if d.TERM[u] else d.v(d.S2[u])
        if u < last:
            inner += c(u + 1) * (g(u + 1) - d.q(d.S[u + 1], d.A[u + 1]))
        return d.R[u] + d.gamma * inner
    return g(t)


def ziel(d: Fahrt, t, n, art):
    """Ziel G (Bruch) des Verfahrens `art` ab dem Übergang t mit n Schritten; bei ois ohne das Gewicht."""
    return ziel_ois(d, t, n)[0] if art == "ois" else ziel_rekursion(d, t, n, art)


def ess_anteil(eps_b, n):
    """ESS-Anteil eines n-Schritt-Fensters, wenn jeder Schritt mit Wahrscheinlichkeit q = 1 − 3/4 ε_b ganz zur gierigen Zielpolitik passt: q^(n−1).
    Bei 4 Aktionen und ε_b-weichem Verhalten ist b(Osten) = 1 − 3/4 ε_b (hier ε_b = 0,4: 7/10)."""
    q = 1 - F(3, 4) * F(eps_b)
    return q ** (n - 1)


def ess_aus_gewichten(q, n):
    """Der ESS-Anteil aus dem Gewicht W selbst: W = (1/q)^(n−1) mit Wahrscheinlichkeit q^(n−1), sonst 0; ESS = (E W)² / E[W²] (exakt in Brüchen)."""
    k = n - 1
    ew = (q ** k) * (1 / q) ** k
    ew2 = (q ** k) * (1 / q) ** (2 * k)
    return ew ** 2 / ew2


# Handwerte (Brüche, aus der Rekursion), die Tabelle der App (Start, n) → Werte
HANDWERTE = {
    (2, 2): dict(ois=F(5), W=F(10, 7), pdcv=F(44, 7), tree=F(5), retrace=F(5)),
    (1, 2): dict(ois=F(1), W=F(10, 7), pdcv=F(11, 14), tree=F(1), retrace=F(1)),
    (0, 3): dict(ois=F(1, 2), W=F(0), pdcv=F(3, 2), tree=F(3, 2), retrace=F(3, 2)),
}


def hand_tabelle():
    """Die drei Zeilen der Handinstanz, aus der Rekursion gerechnet: Liste (t, n, ois G, W, pdcv, tree, retrace)."""
    d = hand_fahrt()
    zeilen = []
    for (t, n) in HANDWERTE:
        G, W = ziel_ois(d, t, n)
        zeilen.append((t, n, G, W, ziel_rekursion(d, t, n, "pdcv"), ziel_rekursion(d, t, n, "tree"), ziel_rekursion(d, t, n, "retrace")))
    return zeilen


def bruch_text(x: F):
    """Bruch als Text mit Schrägstrich, ganze Zahlen ohne Nenner."""
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"
