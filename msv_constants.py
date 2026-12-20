"""Feste Annahmen, Gitter, Reglergrenzen und Farben der Demo „Wie weit voraus schauen?“ (mehrschritt-verfahrenswahl-demo, Präfix msv_).

Alle Zahlen der Demo gelten nur für diese Vehikel und Einstellungen (README, „Ehrliche Grenzen“)."""

import msv_pfad as P

# --- Reiter 1: Näherung (Zufallspfad) ---------------------------------------------------------------------------------------------------------
PFAD_N = 19                  # Fächer; Start in der Mitte, Belohnung −1/+1 an den Enden, γ = 1, p = 1/2
GRUPPEN = (1, 2, 4, 10)      # Gruppengröße (1 = Tabelle); 19, 10, 5 beziehungsweise 2 Gewichte
STARTS = (0.0, 0.5, -0.5)    # Anfangswert V₀: 0 = Orakel-Start (Mittel von V*), ±0,5 = Start daneben
NS = (1, 2, 4, 8, 16, 32, 64, P.MC)
ALPHAS = (0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0)
EPISODEN = 1000
LAEUFE = 60
SEED_ABSTIMMEN, SEED_MESSEN = 1101, 2202     # α je n wird auf dem ersten, der Fehler auf dem zweiten Zufalls-Seed gemessen
FENSTER_FUER_KURVEN = ("M_10", "M_100", "M_1000", "Ende")
FENSTER_NAMEN = {"M_10": "Mittel der ersten 10 Episoden", "M_100": "Mittel der ersten 100 Episoden", "M_1000": "Mittel aller 1000 Episoden",
                 "Ende": "Ende (Mittel der letzten 100 von 1000)"}
FENSTER_KURZ = {"M_10": "erste 10 Episoden", "M_100": "erste 100", "M_1000": "alle 1000", "Ende": "Ende"}
BODEN_MIN = 1e-9            # kleiner gilt der Boden als 0 (Tabelle: 4e-17 aus Rundung)
MASS_NAMEN = {"G": "gleiches Gewicht je Fach", "B": "Besuchsnorm"}

# --- Reiter 2: Gang „Schlüssel, dann Tür“ -------------------------------------------------------------------------------------------------------
WEGE = (10, 20, 40)
RUTSCHEN = (0.0, 0.2)
GANG_START = 2
GANG_GAMMA = 0.99
GANG_ZIEL = 10.0
LAMBDAS = (0.0, 0.5, 0.8, 0.9, 0.95, 1.0)
ZIELANTEIL = 0.95
GANG_CAP = 60000
GANG_SEED_MESSEN = 7202
GANG_LAEUFE = {0.0: 100, 0.2: 60}
GANG_RASTER = {0.0: 1, 0.2: 10}
# (α, ε) je λ, auf Zufalls-Seed 7101 abgestimmt (12 beziehungsweise 8 Läufe; aus einer Abstimmung vor dieser Demo), hier übernommen
EINSTELLUNGEN = {
    (10, 0.0): [(0.2, 0.2)] + [(0.2, 0.05)] * 5,
    (20, 0.0): [(0.2, 0.05)] * 6,
    (40, 0.0): [(0.2, 0.05)] * 6,
    (10, 0.2): [(0.05, 0.1), (0.1, 0.2), (0.5, 0.2), (0.5, 0.2), (0.5, 0.2), (0.5, 0.2)],
    (20, 0.2): [(0.1, 0.1), (0.5, 0.05), (0.5, 0.1), (0.5, 0.1), (0.5, 0.1), (0.5, 0.1)],
    (40, 0.2): [(0.5, 0.05), (0.5, 0.1), (0.5, 0.2), (0.5, 0.2), (0.5, 0.2), (0.5, 0.05)],
}
# Live-Knopf: nur λ = 0 gegen ein λ > 0, höchstens Weg 20 und 10 Läufe
LIVE_WEG_MAX = 20
LIVE_LAEUFE = 10
LIVE_SEED = 31337
LIVE_CAP = 60000
LIVE_LAMBDA = (0.5, 0.8, 0.9, 0.95, 1.0)

# --- Reiter 3: Fremde Daten (Tabellen aus einer früheren Messung der Reihe, data/msv_offpol_tabellen.csv) ----------------------------------------------
WELTEN = 14

# --- Farben ----------------------------------------------------------------------------------------------------------------------------------------
FARBE_FEHLER = "#1f77b4"
FARBE_BANDPUNKT = "#7bc67b"
FARBE_BODEN = "#6b7280"
FARBE_BESTES = "#2ca02c"
FARBE_ERSTER = "#9ca3af"
FARBE_DANACH = "#d62728"

