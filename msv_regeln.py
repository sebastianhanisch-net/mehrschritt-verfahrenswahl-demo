"""Die Regeltabelle „Welche Regel gilt wann?“: sieben Richtungs- und Schutzregeln R1 bis R7 nach Aufgabenart, jede mit Zahlenband, Voraussetzung, Maß und Start,
Beleg und Stufe. **Keine Punktregel** („wähle n = 4“) ist belegt; nicht gemessene Kombinationen stehen unter `KEINE_AUSSAGE`.

Jede Zahl in den Texten dieses Moduls steht in `data/msv_regelzahlen.csv` mit Bedeutung und Quelle (Test `tests/test_regeln_zahlen.py`: keine Zahl ohne Quelle).
Stufe: M = eigene Messung der Linie (Kern, SplitMix64), V = Messung eines früheren Stücks der Reihe, hier nicht neu gerechnet."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Regel:
    nr: str
    aufgabe: str
    regel: str
    band: str
    voraussetzung: str
    mass: str
    beleg: str
    stufe: str
    demo: str


AUFGABEN = ("Wert schätzen", "Steuern", "Fremde Daten", "Gradient (GAE)")

REGELN = (
    Regel(
        "R1", "Wert schätzen",
        "Bei schiefem Wind (p = 0,55 und 0,6) liegt Monte Carlo vorn, solange ein falscher Startwert noch abgebaut wird; danach gewinnt TD(0), wo es überhaupt vorn liegt (gemessen: p ≤ 0,6, Start im Mittel von V*). "
        "Bei p = 0,5 liegt TD(0) von Anfang an vorn, obwohl der Startwert danebenliegt: der Satz „Monte Carlo vorn, solange der Start abgebaut wird“ gilt dort nicht. "
        "Wie lange Monte Carlo vorn bleibt, hängt vom Zufall der Wege und vom Abstand des Startwerts zum Mittel der wahren Werte ab; warum es bei p ≥ 0,65 vorn bleibt, ist nicht erklärt. "
        "Die Episodenzahlen bei p = 0,6 hängen von der Wahl der Zufalls-Seeds ab (mit anderen Zufalls-Seeds ändert sich die Zahl der TD(0)-Episoden um ein Mehrfaches); die Reihenfolge, erst Monte Carlo, später TD(0) oder offen, blieb in der unabhängigen Prüfung von Stück 1 bestehen.",
        "Episoden von 1000 mit Monte Carlo klar besser / TD(0) klar besser / dazwischen (Start V₀ = 0): p = 0,5: 0 / 1000 / 0; p = 0,55: 12 / 983 / 5; p = 0,6: 344 / 149 / 507; p = 0,65: 1000 / 0 / 0. "
        "Bei 3000 Episoden bleibt p = 0,65 bei Monte Carlo (−0,0178 ± 0,0042, z −4,3). Start im Mittel von V*: TD(0) vorn in 14 von 15 Zellen (p = 0,5 / 0,55 / 0,6), in 3 von 5 bei p = 0,65, in 1 von 5 bei p = 0,7.",
        "Zufallspfad N = 19 (Länge 3 bis 61), p = Wahrscheinlichkeit des Schritts nach rechts, γ = 1, α je Verfahren abgestimmt, 100 Läufe (N = 31: 50); Urteil nur bei |z| > 2; "
        "alle Zahlen bei der gewählten Wahl der Zufalls-Seeds. "
        "Start 0 ist nur bei p = 0,5 der Orakel-Start (Mittel von V*); bei p > 0,5 liegt er daneben.",
        "Horizontfehler: RMS gegen V* nach genau E Episoden, gleiches Gewicht je Fach (nicht das Fenstermittel M_E von R2).",
        "Stück 1 der Reihe (Hüllkurven nach Wind und Start)", "M", "td-gegen-monte-carlo-demo"),
    Regel(
        "R2", "Wert schätzen",
        "Mit einer Tabelle (Gruppengröße 1) sinkt das beste n mit α und mit der Lernzeit; abgestimmt liegt ein flaches Tal bei n = 4 (2 bis 8) im Fenster M_10 bis M_100, nur beim Orakel-Start. Bei schlechtem Start (V₀ = 0,5) liegt das beste n bei 8; im Dauerbetrieb (V₀ = V*) bei 1. "
        "Mit groben Merkmalen steigt das beste n mit der Lernzeit (Reiter 1).",
        "Fenster M_10: α 0,01 → n 64, α 0,1 → n 16, α 0,4 → n 4, α 1,0 → n 1. Gewinn gegen n = 1: 23 % (M_10) / 12 % (M_100); gegen Monte Carlo 45 % / 52 % (Stück 2; die eigene Messung dieser Demo mit der Tabelle gibt 44 % / 52 %). "
        "Bestes n abgestimmt (M_10 / M_30 / M_100): γ = 1 und 0,99: 4 / 4 / 4; γ = 0,9: 2 / 2 / 2; γ = 0,7: 2 / 1 / 1; n = 1 erst ab γ = 0,5.",
        "Tabelle (Gruppengröße 1), Zufallspfad N = 19, Fenster M_10 bis M_100, p = 0,5, Orakel-Start V₀ = 0 (auf dem Pfad das Mittel von V*, kein neutraler Start); das Tal gilt für 200 Läufe (Stück 2), bei 100 Läufen und anderen Zufalls-Seeds ist bei γ = 1 und M = 100 das beste n 3 (Stück 3).",
        "Fenstermittel M_E, gleiches Gewicht je Fach; Besuchsnorm als Variante (Start 0: gleiches Gewicht 4 / 4 / 4, Besuchsnorm 8 / 4 / 4).",
        "Stück 2 der Reihe (Tal, Start, γ)", "M", "n-schritt-td-demo"),
    Regel(
        "R3", "Wert schätzen",
        "Die λ-Mischung bringt bei Pfad und spärlicher Belohnung wenig gegen das beste n (bei M = 10 3,9 bis 6,7 %, bei M = 100 1,2 bis 1,7 % des Fehlers); bei dichter Belohnung im Raster ist λ deutlich besser. Online weicht jede Spur von der Offline-Sicht ab; nur die wahre Online-TD(λ) (Dutch) trifft die Online-Sicht.",
        "Offline gegen das beste n: bei M = 10 3,9 bis 6,7 % (γ = 0,9: 6,0 bis 6,7 %; γ = 0,95: 3,9 %; γ = 1: 4,5 %), bei M = 100 1,2 bis 1,7 %; dichtes Raster: λ klar besser (−0,0201 / −0,0185 bei M = 10). Offline-Vorwärtssicht = akkumulierende Spur bis 1,4e-15 (V eingefroren). "
        "Die Abweichung online wächst wie α² nur bis α ≈ 0,03. Gegen das beste Online-n kehrt sich das Vorzeichen um; robust erst ab M = 100. Grenzwert mit Gruppenmerkmalen (Gruppe 4) in der Besuchsnorm: λ = 0 beim 2,519-Fachen des Bodens, λ = 1 beim 1,000-Fachen; in gleichem Gewicht je Fach, dem Hauptmaß dieser Demo: 3,272 und 1,038.",
        "Pfad und Raster, konstantes α, γ, λ; Gruppenmerkmale: exakter Grenzwert für α → 0.",
        "Fenstermittel M_E; der Grenzwert in der Besuchsnorm (in gleichem Gewicht für n = 1: 3,272, eigene Rechnung dieses Stücks, Gruppe 4).",
        "Stück 3 der Reihe (Offline- und Online-Vergleich, Grenzwert)", "M", "lambda-rueckgabe-demo"),
    Regel(
        "R4", "Steuern",
        "Späte Belohnung: eine Spur lohnt. SARSA(0,8) braucht gegen SARSA(0) etwa 0,2 bis 0,35 der Schritte (je Welt 0,12 bis 0,74); der erste Treffer ist der größte Posten (Suchanteil 80 bis 94 %). Dyna-Q zieht nur im härtesten Fall gleich (p = 0, spärlich, Anfangswert 0), sonst ist es schneller.",
        "Gepaart, geometrisch: 0,222 (p = 0), 0,281 (p = 0,1), breit 0,350; ohne Welt 11: 0,205 / 0,257. Mit Q₀ = +10 oder dichter Belohnung etwa 0,5. "
        "λ-Kurve flach (bei p = 0: 0,223 / 0,222 / 0,222 / 0,212 für λ = 0,5 / 0,8 / 0,9 / 1); λ = 1 bei dichter Belohnung 1,134. Verhältnis SARSA(0,8) gegen Dyna-Q (k = 20), über 1 heißt: SARSA braucht mehr Schritte: 1,028 (p = 0, gleichauf) bis 1,163 (breit); mit Q₀ = +10 oder dichter Belohnung 2,35 bis 2,45.",
        "Raster, Belohnung nur am Ziel, Zielgüte 95 % von V*, Rutschen p; Zensur (p = 0, 120 Läufe): SARSA(0) in 9 Läufen (7 davon nur SARSA(0), 2 beide), SARSA(0,8) in 2, alle in Welt 11; die Zahlen sind Obergrenzen; der erste Treffer kostet 5043 Schritte, für alle Verfahren derselbe.",
        "Umgebungsschritte bis zur Zielgüte; Mittelwerte geometrisch und gepaart (Läufe mit denselben Würfen).",
        "Stück 4 der Reihe (Verzögerung, Dyna-Q, λ-Kurve)", "M", "sarsa-lambda-demo"),
    Regel(
        "R5", "Fremde Daten",
        "Off-policy: Tree Backup war in keinem der 36 Fälle (nach 8000 Übergängen) um mehr als 25 % schlechter bei z > 3 als n = 1 (größtes Verhältnis 0,99). "
        "Gewöhnliche Gewichte (ois) meiden, wenn das Verhalten oft vom besten Weg abweicht und n groß ist (gemessen: ESS-Anteil höchstens 0,41 → 11 von 14 Fällen nach 8000 Übergängen schlechter; ab 0,50 keiner). Bei wenig Daten hilft n > 1 am ehesten mit Tree Backup. Keine feste ESS-Schwelle: die Grenze liegt in der Lücke der Daten zwischen 0,41 und 0,50.",
        "Nach 8000 Übergängen schadet ois in 11 von 14 Fällen mit ESS-Anteil höchstens 0,41, in 0 von 10 ab 0,50. Nach 500 Übergängen hilft Tree Backup in 12 von 24 Fällen (alle 14 Welten), nur in den 7 Welten mit p = 0,1: 22 von 24; in den 7 Welten mit p = 0: 0 von 24.",
        "14 Welten (Lagerroboter-Raster 6×6 und 8×8, Pfad 1×19), Rutschen p = 0 und 0,1, γ = 0,99, 54 Läufe je Fall, α je Fall auf 20 Abstimmläufen; schadet = Verhältnis > 1,25 und z > 3, hilft = Verhältnis < 0,80 und z < −3, z je Welt.",
        "Besuchsverteilung der Zielpolitik (nicht gleiches Gewicht je Fach); für das Maß der Linie nicht neu gerechnet.",
        "Absatz und Tabellen 1 bis 3 dieses Stücks (aus einer eigenen früheren Messung der Reihe übernommen)", "M", "off-policy-demo"),
    Regel(
        "R6", "Gradient (GAE)",
        "λ tauscht Verzerrung gegen Streuung: wenig Episoden je Gradientenschritt (kleines M) heißt kleines λ; mit M wächst das beste λ; λ = 1 wird das beste erst bei einigen Tausend Episoden; mit exaktem Kritiker wurde λ = 1 im getesteten Bereich (M bis 65536) nie das beste.",
        "Bestes λ (Median): 0 bei M ≤ 16, 0,5 bei 32 bis 64, 0,8 bei 128 bis 256, 0,95 bei 1024, 0,98 bei 4096, 1 ab 16384 (Gitter). λ = 1 wird das beste ab M ≈ 8000 (stetig: Median 8071, Quartile 3941 bis 22108). Kosten eines schlechten Kritikers (TD(0) mit 3000 Schritten, gegen den exakten Kritiker): Median ×2,5, einzelne Instanzen bis ×6,7.",
        "Lagerroboter-Raster 6×6 und 8×8, γ = 0,95, 36 Instanzen, Kritiker TD(0) mit 300 oder 3000 Schritten; M = Episoden je Gradientenschritt.",
        "Wie in Stück 6 der Reihe; hier nicht neu gerechnet.",
        "Stück 6 der Reihe (bestes λ, Kosten des Kritikers)", "M/V", "gae-demo"),
    Regel(
        "R7", "Steuern",
        "Schutz: Bei Rutschen, bei dichter Belohnung (Raster) oder bei GAE mit wenigen Episoden je Gradientenschritt (kleines M) das λ = 1 meiden; im deterministischen Gang ist es nicht schlechter.",
        "Gang mit Rutschen p = 0,2: λ = 1 gegen λ = 0,8 um den Faktor 1,2 / 1,4 / 1,7 schlechter (Weg 10 / 20 / 40; Verhältnis der gepaarten Verhältnisse, nicht gepaart getestet); Zensur 2 % (1 von 60 Läufen) bei Weg 20 und 40. "
        "Ohne Rutschen: λ = 1 gleich λ ≥ 0,8. Raster (Verhältnis der Schritte gegen SARSA(0), geometrisch, gepaart; unter 1 heißt: weniger Schritte): bei dichter Belohnung λ = 1: 1,134; breite Welten, λ = 1: 0,300 (p = 0) bis 0,732 (p = 0,2); bei p = 0,2 liegt λ = 0,5 mit 0,399 deutlich darunter. GAE: λ = 1 erst ab M ≈ 8000 (R6).",
        "Gang (Reiter 2) und Raster (Stück 4).",
        "Umgebungsschritte bis zur Zielgüte, gepaart, geometrisch; Gang-Zahlen aus den Daten dieses Stücks, Raster- und GAE-Zahlen aus Stück 4 und 6.",
        "Messung des Gangs in diesem Stück, Stück 4 und 6 der Reihe", "M", "sarsa-lambda-demo"),
)

KEINE_AUSSAGE = (
    "Funktionsapproximation jenseits von Gruppenmerkmalen (state aggregation): nicht gemessen.",
    "Off-policy mit Näherung (Baird-Divergenz): nicht gemessen.",
    "Spuren mit Näherung: nicht gemessen.",
    "Verzögerung mit dichter Zwischenbelohnung, mit mehr als einem Schlüssel oder im Raster statt auf der Linie: nicht gemessen.",
    "V-trace, Kappung, Q(σ), Watkins-Q(λ): am Original prüfen, hier nicht gemessen.",
    "Eine Punktregel („wähle n = 4“, „wähle λ = 0,8“) oder eine feste Schwelle (ESS-Anteil 0,25, Grenze für p): aus den Messungen nicht belegbar.",
)


def regeln_nach_aufgabe():
    """Die Regeln in der Reihenfolge der Aufgabenarten: {Aufgabe: [Regel, ...]}."""
    return {a: [r for r in REGELN if r.aufgabe == a] for a in AUFGABEN}
