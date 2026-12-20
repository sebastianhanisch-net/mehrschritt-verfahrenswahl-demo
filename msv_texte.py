"""Texte, die in der App und wörtlich auch in der README stehen (ein Test vergleicht beide Fassungen): Kernbotschaft, Absatz „Fremde Daten“, Voraussetzungszeilen, Begriffsliste.
Jede Zahl darin wird in `tests/test_claims.py` gegen die Messdaten oder die Tabellen geprüft."""

KERNBOTSCHAFT = (
    "**Wie weit man vorausschauen sollte, hängt davon ab, womit man seine Schätzung ablegt und wie lange man schon lernt.** "
    "Mit einer Tabelle wird der beste Blick mit der Lernzeit kürzer (am Ende reicht ein Schritt), mit groben Merkmalen (Gruppe 4 und 10) wird er länger; "
    "bei Gruppe 2 liegt das beste n in jedem Fenster bei 2 oder 4, ohne klare Richtung (alle Zahlen für den Orakel-Start V₀ = 0). "
    "**Kommt die Belohnung erst spät (Gang mit Q₀ = 0, tabellarisch), spart eine Spur das Weitergeben nach dem ersten Treffer; λ = 1 ist dabei kein sicherer Griff:** "
    "mit Rutschen ist es schlechter als ein mittleres λ, im deterministischen Gang nicht besser."
)

GRENZE = (
    "**Was du hier siehst und was nicht:** sieben Richtungs- und Schutzregeln mit Zahlenband, jede mit ihrer Voraussetzung. "
    "Eine Punktregel („wähle n = 4“) lässt sich aus den Messungen nicht belegen; wo nichts gemessen wurde, steht „keine Aussage“."
)

ABSATZ_FREMDE_DATEN = (
    "**Fremde Daten: weit vorausschauen oder nicht?** Stell dir vor, der Roboter lernt aus Fahrten eines anderen Roboters, der öfter vom besten Weg abweicht (auf Englisch: Off-policy). "
    "Weit vorausschauen heißt hier, n Schritte zu bündeln (n-step); dabei muss er diese fremden Fahrten umrechnen. Das gewöhnliche Verfahren (ois, importance sampling) multipliziert dafür für jeden Schritt einen Umrechnungsfaktor, "
    "und dieses Produkt wird schnell null oder riesig. Mit diesem gewöhnlichen Verfahren war weit vorausschauen nach 8000 Datenpunkten in 11 von 14 Fällen deutlich schlechter als nur einen Schritt (Fehler mehr als 25 Prozent größer), "
    "wenn nur noch wenige Fahrtstücke zur besten Route passten (gemessener ESS-Anteil höchstens 0,41); passte mindestens die Hälfte (ab 0,50), war es das in keinem von 10 Fällen. "
    "Die Schwelle ist aus den Daten gelegt und kein fester Wert; der ESS-Anteil ist ein gemessener Wert je Fall und nicht der Anteil der exakt passenden Fahrtstücke. "
    "Das Verfahren Tree Backup (es mittelt über alle möglichen Aktionen, statt umzurechnen) braucht dieses Produkt nicht: In keinem der 36 gemessenen Fälle (24 mit gieriger, 12 mit weicher Zielpolitik, nach 8000 Datenpunkten) war es deutlich schlechter als ein Schritt, "
    "und bei wenig Daten (500) war es in den Welten mit Rutschen in 22 von 24 Fällen deutlich besser (zählt man alle 14 Welten zusammen, in 12 von 24). "
    "Gemessen wurde in 14 Lagerroboter- und Pfad-Welten: 7 ohne Rutschen (deterministisch; dort liegt der Fehler schon bei einem Schritt nach 8000 Datenpunkten praktisch bei null, "
    "und Tree Backup half dort bei gieriger Zielpolitik (24 Fälle) nach 500 und nach 8000 Datenpunkten in keinem Fall nach der Regel) und 7 mit 10 Prozent Rutschen; das ist kein Beleg für andere Aufgaben. "
    "Was solche Umrechnungsfaktoren bei der Bewertung aus Protokollen leisten, zeigt die [off-policy-demo](https://sebastianhanisch-off-policy-demo.streamlit.app/)."
)

FACHTEIL_FREMDE_DATEN = (
    "* *Fall* = eine Kombination aus Abweichung des anderen Roboters (ε_b) und Länge des Vorausschauens n (36 = 24 mit gieriger + 12 mit weicher Zielpolitik).\n"
    "* *deutlich schlechter / besser* = Regel: Fehler um mehr als 25 Prozent größer (Verhältnis > 1,25) und z > 3 beziehungsweise um mehr als 20 Prozent kleiner (< 0,80) und z < −3; "
    "z je Welt gerechnet (Welt-Cluster-z, 14 Welten).\n"
    "* *Umrechnungsfaktor* = gewöhnliche Gewichte (importance sampling, ρ).\n"
    "* *Fahrtstücke, die zur besten Route passen* = ESS-Anteil (E W)² / E[W²], je Fall gemessen. Nur wenn keine Fahrt vor n Schritten endet und die Zielpolitik gierig ist, ist er q^(n−1) mit q = 1 − 0,75·ε_b (so an der Handinstanz); "
    "in den Welten enden Fahrten früher, deshalb liegt der gemessene Wert höher (ε_b 0,2, n 16: gemessen 0,271, Formel 0,087).\n"
    "* *Datenpunkt* = Übergang.\n"
    "* *Tree Backup* = Verfahren, das über alle Aktionen mittelt statt umzurechnen.\n"
    "* *Boden* (in diesem Abschnitt) = Fehler unter 1e-4."
)

VORAUSSETZUNG_OFFPOL = (
    "Lagerroboter-Raster 6×6 und 8×8 (je 3 Welten je Größe und Rutschen-Wert, zusammen 6) und Pfad 1×19 (1 Welt je Rutschen-Wert) = 7 Welten je Rutschen-Wert, 14 zusammen "
    "(der Pfad 1×19 dieser Welten, Start links, Ziel rechts, 4 Aktionen, ist nicht der Gang mit Schlüssel und Tür); Rutschen p ∈ {0; 0,1}, γ = 0,99, Belohnung +10 nur am Ziel; "
    "Verhalten ε_b-weich um dieselbe gierige Politik, ε_b ∈ {0,1; 0,2; 0,3; 0,45; 0,6; 0,8}, n ∈ {2; 4; 8; 16} gegen n = 1 desselben Verfahrens; 54 Messläufe je Fall (Zufalls-Seed 6202), "
    "α je Fall auf 20 eigenen Abstimmläufen (Zufalls-Seed 5101); Fehler = RMS(V̂ − V^π), gewichtet mit der Besuchsverteilung der Zielpolitik (nicht „gleiches Gewicht je Fach“), "
    "geteilt durch den Fehler der Nullschätzung; Zähleinheit Datenübergänge. Urteil vorab festgelegt: schadet = Verhältnis > 1,25 und z > 3; hilft = < 0,80 und z < −3; sonst gleich; "
    "z je Welt-Cluster (14 beziehungsweise 7 Welten). Die Zeilenangaben der Ergebnisdateien dieser Messung (A2, A3) stehen in `data/msv_offpol_tabellen.csv`."
)

LESEHINWEIS_TABELLE_1 = (
    "12 von 24 (alle 14 Welten) und 22 von 24 (nur die 7 Welten mit p = 0,1) sind dieselbe Messung in zwei Teilmengen, kein Zählfehler: das z wird je Welt-Cluster gerechnet "
    "(14 beziehungsweise 7 Welten), die Teilmengen sind deshalb nicht additiv; in den 7 Welten mit p = 0 hilft Tree Backup nach 500 Übergängen in 0 von 24. Nach Läufe-z "
    "(statt Welt-Cluster-z) sind es 23 von 24 (alle 14 Welten) und 24 von 24 (7 Welten mit p = 0,1). Bei p = 0 liegt n = 1 nach 8000 Übergängen in 162 von 162 Läufen unter dem Boden 1e-4 "
    "(nach 500: 111 von 162; bei p = 0,1: 0 von 162); deshalb steht „hilft nach 8000“ nur für p = 0,1. Bei gieriger Zielpolitik ist Retrace(1) mit Tree Backup bitgleich; "
    "bei weicher Zielpolitik zählt Retrace nach Läufe-z 2-mal „schadet“, nach Welt-Cluster-z 0-mal."
)

BODEN_ALPHA = (
    "Die Größe des ois-Schadens hängt am Abstimmkriterium für α (ε_b = 0,3, n = 16, nach 8000 Übergängen über alle 54 Läufe: ×25,3 mit dem hier verwendeten Kriterium K1 gegen ×3,5 bis ×5,9 mit K2 bis K5, "
    "nur für ε_b = 0,3 nachgemessen; aus einer früheren Messung der Reihe übernommen, hier nicht neu gerechnet). Darum nennt der Absatz keine Faktoren."
)

HINWEIS_ORIGINAL = "V-trace, Kappung, Q(σ), Watkins-Q(λ): am Original prüfen; hier weder gemessen noch gerechnet."

BEGRIFFE = (
    ("n-step", "Das Ziel für den Wert eines Fachs nimmt die nächsten n Belohnungen und den geschätzten Wert des Fachs nach n Schritten; n = 1 ist TD(0), n bis zum Ende ist Monte Carlo."),
    ("Bootstrapping", "Ein Wert wird aus einem anderen geschätzten Wert berechnet statt aus dem, was am Ende wirklich kam."),
    ("λ-Rückgabe", "Ein gewichtetes Mittel aller n-Schritt-Ziele; λ = 0 ist n = 1, λ = 1 ist Monte Carlo."),
    ("Eligibility Trace (Spur)", "Ein Merkzettel je Zustand und Aktion: wer kürzlich besucht wurde, bekommt von einer späten Belohnung noch etwas ab; λ bestimmt, wie schnell der Zettel verblasst."),
    ("Zustandsaggregation (Gruppenmerkmal)", "Mehrere benachbarte Fächer teilen sich einen gelernten Wert; die Gruppengröße ist die Zahl der Fächer je Wert (Gruppengröße 1 ist die Tabelle)."),
    ("Boden (Reiter 1)", "Der kleinste Fehler, den die Gruppenmerkmale überhaupt erreichen können: die beste Projektion der wahren Werte auf die Gruppen, im jeweiligen Fehlermaß. Bei der Tabelle ist er 0."),
    ("Boden (Reiter 3)", "Ein Fehler unter 1e-4: der Wert ist dann praktisch exakt."),
    ("Fixpunkt (Grenzwert)", "Der Wert, zu dem das Lernverfahren bei sehr kleiner Lernrate α im Mittel läuft; er hängt vom Verfahren und von n ab, nicht vom Startwert."),
    ("Besuchsnorm", "Ein Fehlermaß, in dem jedes Fach so viel zählt, wie der Lerner es besucht (erwartete Besuche ab dem Start); das Hauptmaß hier zählt dagegen jedes Fach gleich."),
    ("Orakel-Start", "V₀ = 0 ist auf dem Pfad der Mittelwert der wahren Werte: der Lerner beginnt mit einem Wert, den ein neutraler Lerner nicht kennt."),
    ("Off-policy", "Gelernt wird aus Fahrten eines anderen Roboters, der eine andere Regel fährt als die, die bewertet wird."),
    ("importance sampling (gewöhnliche Gewichte, ois)", "Fremde Fahrten werden mit dem Produkt der Verhältnisse der Wahrscheinlichkeiten je Schritt umgerechnet; das Produkt wird schnell null oder riesig."),
    ("ESS (effektive Stichprobengröße)", "Wie viele gleich gute Fahrten die gewichteten Fahrten wert sind; hier als Anteil: (E W)² / E[W²]."),
    ("Tree Backup", "Ein n-Schritt-Ziel, das über alle Aktionen mittelt statt umzurechnen."),
)
