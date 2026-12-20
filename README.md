# Wie weit voraus schauen? Verfahrenswahl zwischen Monte Carlo und TD – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-mehrschritt-verfahrenswahl-demo.streamlit.app/)** · [GitHub](https://github.com/sebastianhanisch-net/mehrschritt-verfahrenswahl-demo)

*Hinweis: Die Live- und die GitHub-Adresse stehen schon vor dem Anlegen und Deployen hier; bis dahin führen sie ins Leere.*

Siebtes und letztes Stück der Reihe „Mehrschritt-Lernen“ in der „Konzepte“-Linie der Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Teil der Reihe „Mehrschritt-Lernen“: [TD gegen Monte Carlo](https://github.com/sebastianhanisch-net/td-gegen-monte-carlo-demo) (Stück 1), [n-Schritt-TD](https://github.com/sebastianhanisch-net/n-schritt-td-demo) (Stück 2), [λ-Rückgabe und Spuren](https://github.com/sebastianhanisch-net/lambda-rueckgabe-demo) (Stück 3), [SARSA(λ)](https://github.com/sebastianhanisch-net/sarsa-lambda-demo) (Stück 4) und [GAE](https://github.com/sebastianhanisch-net/gae-demo) (Stück 6); der Fall fremder Daten wird hier miterklärt.
Ein **Methodenreihen-Stück** (kein Einsteigerstück): Es ordnet die Messungen der Stücke 1 bis 4 und 6 zu sieben Richtungs- und Schutzregeln (Zahlenband, Voraussetzung, Maß, Start) und misst zwei Dinge selbst: die **Näherung durch Gruppenmerkmale** (Reiter 1) und die **Verzögerung im Gang „Schlüssel, dann Tür“** (Reiter 2); dazu ein Absatz mit drei Zähltabellen zu **fremden Daten** (Reiter 3, aus einer früheren Messung der Reihe übernommen).
Verwandt (Live-Adressen): [TD gegen Monte Carlo](https://sebastianhanisch-td-gegen-monte-carlo-demo.streamlit.app/), [n-Schritt-TD](https://sebastianhanisch-n-schritt-td-demo.streamlit.app/), [λ-Rückgabe und Spuren](https://sebastianhanisch-lambda-rueckgabe-demo.streamlit.app/), [SARSA(λ)](https://sebastianhanisch-sarsa-lambda-demo.streamlit.app/), [GAE](https://sebastianhanisch-gae-demo.streamlit.app/), [Off-Policy-Evaluation](https://sebastianhanisch-off-policy-demo.streamlit.app/), [Q-Learning](https://sebastianhanisch-q-learning-demo.streamlit.app/), [SARSA gegen Q-Learning](https://sebastianhanisch-sarsa-demo.streamlit.app/) und [Spärlich oder dicht?](https://sebastianhanisch-sparse-dicht-demo.streamlit.app/).

## Warum dieses Problem

Wer ein Lernverfahren auswählt, fragt: **Wie weit soll der Lerner vorausschauen?** Ein Schritt (TD(0)), n Schritte, der ganze Weg (Monte Carlo), oder eine Mischung mit Spuren (λ)? Aus den Stücken 1 bis 6 gibt es Messungen, jede für ein eigenes Vehikel und ein eigenes Fehlermaß. Dieses Stück stellt sie nebeneinander und sagt, **was daraus folgt und was nicht**: Es gibt keine Punktregel („wähle n = 4“), nur Richtungen mit Zahlenband, und wo nichts gemessen wurde, steht „keine Aussage“.

## Modell

* **Reiter 1, Zufallspfad:** 19 Fächer in einer Reihe, Start in der Mitte (Fach 10), je Schritt links oder rechts mit Wahrscheinlichkeit 1/2, am linken Ende −1, am rechten +1, γ = 1. Der Wert wird in **Gruppen benachbarter Fächer** abgelegt (Gruppengröße 1 = Tabelle, 2, 4, 10; 19, 10, 5 und 2 Gewichte). Gelernt wird online mit n-Schritt-TD (semi-gradient), n ∈ {1, 2, 4, 8, 16, 32, 64, MC}; MC ist Monte Carlo (jeder Besuch, konstantes α).
* **Reiter 2, Gang „Schlüssel, dann Tür“:** eine Reihe mit Weg N ∈ {10, 20, 40} Fächern; der Schlüssel liegt links in Fach 0, die Tür hinter dem letzten Fach; der Roboter startet in Fach 2 ohne Schlüssel. Belohnung +10 nur an der Tür (mit Schlüssel), γ = 0,99; zwei Aktionen (links, rechts); optional **Rutschen** (p = 0,2: statt der gewählten Aktion links oder rechts mit gleicher Wahrscheinlichkeit). SARSA(λ) mit ersetzenden Spuren, ε-gierig, λ ∈ {0; 0,5; 0,8; 0,9; 0,95; 1}.
* **Reiter 3, fremde Daten:** keine neue Rechnung; ein Absatz und die Zähltabellen 1 bis 3 aus den 14 Lagerroboter- und Pfad-Welten einer früheren Messung der Reihe (Voraussetzung unter den Tabellen).

## Methodik

* **Zufall:** SplitMix64, zählerbasiert (Kern-Kopie `msv_rng.py`); jeder Lauf hat in jeder Einstellung dieselben Würfe (gepaart). Die Ströme gelten nur innerhalb dieser Demo (Pfad 30; Gang 10, 11, 13, 14, 40, 41). Das Wort heißt „Zufalls-Seed“.
* **Reiter 1:** 60 Läufe, 1000 Episoden; α je n aus 14 Werten (0,0001 bis 1,0) auf dem **Zufalls-Seed 1101** abgestimmt, der Fehler auf dem **Zufalls-Seed 2202** gemessen. **Hauptmaß: RMS-Fehler gegen V\*, gleiches Gewicht je Fach**; die Besuchsnorm steht als Variante im Fachteil. Fenster: Mittel der ersten 10 / 100 / 1000 Episoden (M_10, M_100, M_1000), „Ende“ = Mittel der letzten 100 Episoden, dazu der Fehler nach genau 10 / 100 / 1000 Episoden. Das **Band** enthält alle n, deren Fehler höchstens einen Standardfehler über dem besten liegt; bei Gleichstand zählt das kleinere n.
* **Boden und Grenzwert:** der **Boden** ist der kleinste Fehler, den die Gruppenmerkmale überhaupt erreichen (beste Projektion von V\* im jeweiligen Maß). Der **Grenzwert** für α → 0 je n ist exakt gerechnet (lineares System, kein Zufall): Φᵀ D (I − Pⁿ) Φ w = Φᵀ D Σₖ<ₙ Pᵏ r mit den erwarteten Besuchen D ab dem Start.
* **Start:** V₀ = 0 ist auf diesem Pfad das Mittel der wahren Werte (**„Orakel-Start“**, kein neutraler Start); ±0,5 ist „Start daneben“.
* **Reiter 2:** Zähleinheit sind **Umgebungsschritte, bis die gierige Politik mindestens 95 % des besten Wertes erreicht**; Cap 60 000, zensierte Läufe zählen mit dem Cap (die Zahlen sind dann Obergrenzen). **Prüfabstand** 1 ohne Rutschen (100 Läufe), 10 mit Rutschen (60 Läufe), **Zufalls-Seed 7202**. (α, ε) je λ stammen aus einer Abstimmung vor dieser Demo auf dem Zufalls-Seed 7101 (12 beziehungsweise 8 Läufe) und sind in `msv_constants.py` übernommen.
* **Verhältnisse** in Reiter 2 sind geometrische Mittel der Läufe-Verhältnisse gegen λ = 0 (gepaart, ÷/× Standardfehler).
* **Live:** nur der eine Knopf rechnet: λ = 0 gegen λ = 0,8, höchstens Weg 20, 10 Läufe, Zufalls-Seed 31337. Alles andere liegt vorgerechnet in `data/` und wird mit `python tools/msv_messen.py alle` neu erzeugt.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen stehen mit ihrer Voraussetzung; sie gelten nur für diese Vehikel.

### Reiter 1: Das Tal mit Merkmalen

**Bestes n (Band) je Fenster, gleiches Gewicht je Fach, Orakel-Start V₀ = 0**, Pfad mit 19 Fächern, p = 1/2, 60 Läufe, Zufalls-Seed 2202; „\*“: das beste α liegt am Rand des Gitters (0,0001), das beste n ist ein **Mindestwert**:

| Merkmale | M_10 | M_100 | M_1000 | Ende |
|---|---|---|---|---|
| Tabelle (Gruppe 1) | 4 (4) | 4 (4) | 2 (2) | 1 (1) |
| Gruppe 2 | 4 (2 bis 4) | 2 (2 bis 4) | 4 (4) | 2 (2 bis 4) |
| Gruppe 4 | 4 (2 bis 4) | 8 (4 bis 8) | 16 (16) | 16 (16) |
| Gruppe 10 | 16 (16 bis 32) | 32 (32) | 64 (64) | 64 (64)\* |

* **Mit einer Tabelle wird der beste Blick mit der Lernzeit kürzer** (am Ende reicht ein Schritt); **mit groben Merkmalen (Gruppe 4 und 10) wird er länger**, die Bänder von M_10 und Ende überlappen sich nicht. **Bei Gruppe 2 liegt das beste n in jedem der vier Fenster bei 2 oder 4**, ohne klare Richtung. Alles nur beim Orakel-Start.
* **Gruppe 4, Fenster Ende:** Fehler geteilt durch den Boden 2,19 bei n = 1, 1,14 beim besten n = 16 (Boden 0,1076; Fehler des Startwerts allein 0,5477).
* **Start daneben (V₀ = ±0,5), M_10, gleiches Gewicht:** das beste n ist bei Tabelle, Gruppe 2 und Gruppe 4 in beiden Starts 8, bei Gruppe 10 32 (+0,5) beziehungsweise 16 (−0,5); das Band ist dabei oft breit (Gruppe 4, +0,5: 1 bis 16; Tabelle, −0,5, Ende: 1 bis 16). Im Fenster Ende liegt es bei +0,5 und Gruppe 4 bei 16, bei Gruppe 10 bei MC (Band 64 bis MC, Mindestwert); die Reihenfolge von n = 64 und MC ist nicht abgesichert. Die Tabellen aller Starts und beider Maße stehen im Fachteil der App.
* **Exakter Grenzwert (α → 0), Fehler geteilt durch den Boden, gleiches Gewicht je Fach:** n = 1: 3,975 (Gruppe 2), 3,272 (Gruppe 4), 1,852 (Gruppe 10); n = 16: 1,002 / 1,079 / 1,304; Monte Carlo 1,012 / 1,038 / 1,127. **In der Besuchsnorm** ist Monte Carlo genau der Boden (1,000), n = 1 liegt bei 3,246 / 2,519 / 1,575.

### Reiter 2: Schlüssel, dann Tür

Gang, Zufalls-Seed 7202, ohne Rutschen mit 100 Läufen und Prüfabstand 1, mit Rutschen (p = 0,2) mit 60 Läufen und Prüfabstand 10; Schritte bis zur guten Politik (Mittel), Zerlegung in „bis zum ersten Treffer der Tür“ und „danach“:

| Weg | Rutschen | λ = 0 | λ = 0,8 | Verhältnis (geometrisch, gepaart) λ = 0,8 gegen λ = 0 | λ = 1 | Faktor (Verhältnis der gepaarten Verhältnisse) λ = 1 gegen λ = 0,8 |
|---|---|---|---|---|---|---|
| 10 | nein | 849 | 133 | 0,120 | 133 | 1,00 |
| 20 | nein | 4760 | 438 | 0,072 | 438 | 1,00 |
| 40 | nein | 30 693 | 1776 | 0,045 | 1776 | 1,00 |
| 10 | p = 0,2 | 1117 | 249 | 0,190 | 327 | 1,23 |
| 20 | p = 0,2 | 4856 | 844 | 0,150 | 2068 | 1,35 |
| 40 | p = 0,2 | 29 402 | 2048 | 0,061 | 4167 | 1,71 |

* **Eine Spur lohnt, wenn die Belohnung spät kommt (Gang mit Q₀ = 0, tabellarisch):** jedes λ ≥ 0,5 braucht höchstens das 0,234-Fache der Schritte von λ = 0; das ist das **geometrische Mittel der gepaarten Läufe-Verhältnisse** (größtes Verhältnis: Weg 10 mit Rutschen, λ = 1; ohne Rutschen 0,120 bis 0,045). Als **Quotient der Mittel der Tabelle** sind es bis zu 0,43 (Weg 20 mit Rutschen, λ = 1: 2068 gegen 4856; Weg 10: 0,293, Weg 40: 0,142); die Verhältnis-Spalte ist deshalb nicht Spalte 4 geteilt durch Spalte 3. Der erste Treffer der Tür ist der Hauptposten: **ohne Rutschen immer, mit Rutschen für λ ≤ 0,9**; bei λ = 0,95 (Weg 20) und λ = 1 (Weg 20 und 40) überwiegt mit Rutschen das Schleifen danach (Weg 20, λ = 1: 537 Schritte bis zum ersten Treffer, danach 1531). (α, ε) je λ stehen im Fachteil der App.
* **Ohne Rutschen sind alle λ ab 0,8 gleich** (im Mittel 0 bis 0,2 Schritte nach dem ersten Treffer beim Prüfabstand 1; bei Weg 40 gibt es einzelne Läufe mit Dutzenden bis Hunderten, bei λ = 0,5 und Weg 40 im Mittel sogar 66,1); der Gang trägt dann die Frage „welches λ“ nicht. **Mit Rutschen** hat λ = 0,8 in allen drei Wegen das kleinste Verhältnis (0,190 / 0,150 / 0,061); die Reihenfolge innerhalb λ = 0,8 bis 0,95 ist aber nicht abgesichert (nicht gepaart getestet; λ = 0,9 liegt 6 bis 9 %, λ = 0,95 11 bis 18 % über λ = 0,8; (α, ε) je λ stammen aus nur 8 bis 12 Abstimmläufen, und ε unterscheidet sich je λ, der λ-Vergleich ist also teilweise mit ε vermischt). **λ = 1 hat das größte: um den Faktor 1,2 / 1,4 / 1,7 hinter λ = 0,8** (Weg 10 / 20 / 40; Verhältnis der gepaarten Verhältnisse, nicht gepaart getestet). **Zensur:** 1 von 60 Läufen (2 %) bei λ = 1 und Weg 20 und 40 sowie bei λ = 0,95 und Weg 20; die Zahlen sind dort Obergrenzen.
* **Der erste Treffer ist nur bei gleichem ε gleich:** vor dem ersten Treffer ist Q überall 0, die Bahn hängt also nur von der je λ abgestimmten Erkundung ε ab. Mit Rutschen ist der erste Treffer je λ ein wenig verschieden, weil ε je λ abgestimmt ist (Weg 40: 1957 / 1591 / 1816 Schritte für λ = 0,5 / 0,8 bis 0,95 / 1). Ohne Rutschen liegen die Unterschiede im Rauschen (100 Läufe).
* **Prüfabstand:** mit einem groben Standardraster (alle 25 Schritte bis 500, alle 100 bis 5000, danach alle 250) rundet man die Schritte nach oben und gibt λ ≥ 0,9 ein „danach“ von 12 / 24 bis 25 / 50 Schritten (Weg 10 / 20 / 40) – ein Artefakt: mit Prüfabstand 1 sind es 0.

### Reiter 3: Fremde Daten, langes Fenster

Übernommen aus einer früheren Messung der Reihe (nicht neu gemessen, Zeile für Zeile gegen deren Ergebnisdateien geprüft). 14 Welten (Lagerroboter-Raster 6×6 und 8×8, Pfad 1×19), Rutschen p ∈ {0; 0,1}, γ = 0,99, 54 Läufe je Fall, α je Fall auf 20 Abstimmläufen; „schadet“ = Verhältnis zu n = 1 über 1,25 mit z > 3, „hilft“ = unter 0,80 mit z < −3; z je Welt-Cluster; **Maß: Besuchsverteilung der Zielpolitik**, nicht „gleiches Gewicht je Fach“.

* Nach 8000 Übergängen schadet weit vorausschauen mit gewöhnlichen Gewichten in **11 von 14** Fällen mit ESS-Anteil höchstens 0,41 und in **0 von 10** ab 0,50. Tree Backup schadet in **0 von 36** Fällen (größtes Verhältnis zu n = 1: 0,99).
* Nach 500 Übergängen hilft Tree Backup in **12 von 24** Fällen (alle 14 Welten), in den 7 Welten mit p = 0,1 in **22 von 24**, in den 7 deterministischen Welten in **0 von 24**; dort liegt n = 1 nach 8000 Übergängen in 162 von 162 Läufen unter dem Boden 1e-4.
* **Die Handinstanz** (Gang 1×4, γ = 1/2, Zielpolitik immer Osten, Verhalten Osten 7/10, ρ = 10/7) steht in Brüchen im Fachteil der App und wird in den Tests aus der Rekursion nachgerechnet (z. B. t2, n = 2: 5 / 44/7 / 5 / 5 für ois, pdcv, Tree Backup, Retrace(1)); dort ist der ESS-Anteil 0,7ⁿ⁻¹ exakt.
* **ESS-Anteil und Schwelle:** der ESS-Anteil ist der je Fall **gemessene** Wert (E W)² / E[W²], nicht die Formel q^(n−1) mit q = 1 − 0,75·ε_b; beide stimmen nur an der Handinstanz, weil dort keine Fahrt früher endet (ε_b 0,2, n 16: gemessen 0,271, Formel 0,087; ε_b 0,2, n 8: 0,409 gegen 0,321; ε_b 0,1, n 16: 0,558 gegen 0,311). Die Grenze 0,41 / 0,50 liegt in der Lücke der Daten (0,409 und 0,500) und ist aus ihnen gelegt; „höchstens 0,41“ ist kein Anteil der exakt passenden Fahrtstücke. Tree Backup half bei gieriger Zielpolitik (24 Fälle) nach 500 und nach 8000 Übergängen in den 7 deterministischen Welten in keinem Fall nach der Regel.

### Die sieben Regeln

R1 bis R7 (Wert schätzen, Steuern, fremde Daten, Gradient) stehen mit Zahlenband, Voraussetzung, Maß und Start im Expander „Welche Regel gilt wann?“; jede Zahl der Regeltexte steht in `data/msv_regelzahlen.csv` mit Regel und Stück der Reihe, aus dem sie stammt (aus den Stücken 1 bis 4 und 6 übernommen, hier nicht neu gerechnet; R7 trägt zusätzlich die Zahlen von Reiter 2).

## Ehrliche Grenzen

1. **Keine Punktregel.** „Bester Blick“ steht nie als einzelne Zahl, sondern als Richtung mit Band, Vehikel und Fehlermaß.
2. **Alle Zahlen** gelten für den Pfad mit 19 Fächern (Reiter 1), den Gang mit Schlüssel und Tür (Reiter 2) und die 14 Welten (Reiter 3); sie sind nicht auf andere Welten, größere Räume oder andere γ übertragbar. R1 ist ein Horizontfehler nach genau E Episoden, nicht das Fenstermittel M_E von R2.
3. **Näherung nur als Gruppenmerkmale, on-policy.** Funktionsapproximation darüber hinaus, Off-policy mit Näherung (Baird-Divergenz) und Spuren mit Näherung sind **nicht gemessen**. Bei Gruppe 10 ist n = 64 im Fenster Ende ein Mindestwert.
4. **Der Gang ist ein Anfangswert-Fall (Q₀ = 0):** „irgendein λ ≥ 0,5 hilft, nach dem ersten Treffer alles“ ist belegt, „welches λ“ nur mit Rutschen. Dichte Zwischenbelohnung, mehr als ein Schlüssel und das Raster statt der Linie sind nicht gemessen.
5. **Dyna-Q** „zieht nicht gleich“ und „SARSA(0,8) braucht 0,2 bis 0,35 der Schritte“ stammen aus Stück 4 und gelten bis zum Cap (Obergrenzen; Zensur bei p = 0 in 120 Läufen: SARSA(0) in 9 Läufen, davon 7 nur SARSA(0) und 2 beide, SARSA(0,8) in 2; alle in Welt 11).
6. **Deutungen sind keine Messungen:** „TD mittelt über Nachbarn“, „die Spur wird bei groben Merkmalen zum Boden-Ausgleich“, „der Wert der frühen Fächer wird subnormal“, „der Grenzwert will großes n, die Streuung kleines n“.
7. **Reiter 3** ist aus einer früheren Messung der Reihe übernommen, im Maß der Besuchsverteilung der Zielpolitik und nicht neu in gleichem Gewicht gerechnet; die Größe des ois-Schadens hängt am Abstimmkriterium für α (ε_b = 0,3, n = 16, nach 8000: ×25,3 mit dem hier verwendeten Kriterium gegen ×3,5 bis ×5,9 mit vier anderen, nur dort nachgemessen), darum nennt der Absatz keine Faktoren. V-trace, Kappung, Q(σ) und Watkins-Q(λ): am Original prüfen.
8. **„100 Läufe live“ der Reihe wird nicht erfüllt:** nur der eine Knopf rechnet live (10 Läufe); alles andere ist vorgerechnet.
9. **Die (α, ε) je λ im Gang** sind aus einer Abstimmung vor dieser Demo übernommen, nicht neu abgestimmt; ein anderes Abstimmgitter ist nicht geprüft.
10. **Rechenzeit** (unten) sind obere Grenzen: die Messungen liefen auf einem belegten Rechner mit parallelen Prozessen.

## Quellen

* Sutton, Barto (2018), *Reinforcement Learning: An Introduction*, 2. Auflage, Kapitel 6, 7 (n-Schritt-Bootstrapping, Tree Backup), 9 (Beispiel 9.2, Zustandsaggregation auf dem Zufallspfad) und 12 (Spuren): Definitionen und Aufgabenstellung; keine Zahl dieser Demo ist dem Buch entnommen.
* Precup, Sutton, Singh (2000), Eligibility Traces for Off-Policy Policy Evaluation (Tree Backup; nur Kontext); Munos, Stepleton, Harutyunyan, Bellemare (2016), Safe and Efficient Off-Policy Reinforcement Learning (Retrace; nur Kontext).
* van Seijen, Sutton (2014), True Online TD(λ) (Vorwärts- und Rückwärtssicht; nur Kontext); Schulman, Moritz, Levine, Jordan, Abbeel (2016), High-Dimensional Continuous Control Using Generalized Advantage Estimation (GAE; Stück 6).

## Verifikation

Die Suite hat 210 Tests (`pytest --collect-only -q tests`), alle bestanden auf Windows mit Python 3.14; die Linux-CI läuft mit Python 3.12.

* **Handrechnung** (`tests/test_oracle_gang.py`, `tests/test_oracle_offpol.py`): Gang N = 3 in Brüchen (Q = 5, 18/5, 324/125, 5832/3125, V\* = 7,29), Rutschen als lineares System (540/371), Handinstanz der fremden Daten in Brüchen (vier Ziele, ESS-Anteil 0,7ⁿ⁻¹, Retrace(1) = Tree Backup bei gieriger Zielpolitik).
* **Orakel** (`tests/test_oracle_naeherung.py`, `tests/test_oracle_gang.py`): ein unabhängiger skalarer n-Schritt-Lerner in reinen Python-Schleifen gegen den vektorisierten Stapel (beide Maße, Abweichung unter 1e-12), V\* durch Wertiteration, Fixpunktgleichung des Grenzwerts, Monte-Carlo-Grenzwert gleich Projektion, Boden 0 für die Tabelle.
* **Bitgleichheit** (`tests/test_bitgleich.py`): die ersten drei Läufe der Messdateien lassen sich neu rechnen; Lauf allein gleich Lauf im Stapel; Prüfabstand 1 nie schlechter als das Standardraster.
* **Eigenschaften** (`tests/test_eigenschaften.py`): derselbe erste Treffer bei gleichem ε, Schritte nicht unter dem ersten Treffer, Fehler nie unter dem Boden, jede Datei vollständig.
* **Zahlen der README und der App** (`tests/test_claims.py`, `tests/test_regeln_zahlen.py`, `tests/test_offpol_tabellen.py`): jede Richtung der Kernbotschaft und jede Zahl der Regeltexte wird aus den Daten oder der Zahlentabelle mit ihrer Quelle abgeleitet; die Off-policy-Zählungen sind in sich stimmig.
* **Oberfläche:** AppTest (jede Gruppe mit jedem Start, jeder Weg mit und ohne Rutschen, der Live-Knopf, Weg 40 gesperrt), Verdikte als reine Funktionen, Layout (fester Kopf, drei Reiter, höchstens zwei Regler je Reiter, genau ein Knopf), Footer, Laufzeit-Importe, Kern-Kopie.

## Rechenzeit

Gemessen auf einem Windows-Rechner unter Last (andere Prozesse liefen parallel; die Zeiten sind obere Grenzen).

| Was | Zeit |
|---|---|
| Live-Knopf (λ = 0 gegen λ = 0,8, 10 Läufe, je 5 Wiederholungen) | Weg 10: 0,22 s bis 0,24 s mit Rutschen, 0,96 s bis 1,19 s ohne; Weg 20: 1,05 s bis 1,08 s mit Rutschen, 10,15 s bis 10,41 s ohne |
| Reiter 1, eine der 12 Zellen (Gruppe × Start), je Zufalls-Seed (24 Läufe) | 54,7 s bis 127,7 s, Median 77,1 s; zusammen 1917 s |
| Reiter 2, Prüfabstand 1, 100 Läufe ohne Rutschen | Weg 10: 2,4 s; Weg 20: 24,2 s; Weg 40: 188,7 s |
| Reiter 2, 60 Läufe mit Rutschen, Prüfabstand 10 | Weg 10: 1,9 s; Weg 20: 63,6 s; Weg 40: 147,2 s |
| Die ganze Neuberechnung (`python tools/msv_messen.py alle`, ein Prozess) | etwa 2430 s (rund 40 Minuten) |

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `msv_constants.py` | Gitter, Reglergrenzen, feste Annahmen, (α, ε) des Gangs, Farben |
| `msv_rng.py` | Kern-Kopie: SplitMix64 |
| `msv_pfad.py`, `msv_naeherung.py`, `msv_fixpunkt.py` | Zufallspfad, Online-n-Schritt-TD mit Gruppenmerkmalen (vektorisiert und skalares Orakel), exakter Grenzwert und Boden |
| `msv_gang.py`, `msv_sarsa.py` | Gang „Schlüssel, dann Tür“, SARSA(λ) mit ersetzenden Spuren im Gleichschritt über Läufe |
| `msv_offpol.py` | Handinstanz und ESS-Anteil der fremden Daten in Brüchen |
| `msv_evaluation.py` | Fenster, Band, Zerlegung „erster Treffer / danach“, Verdikte |
| `msv_regeln.py`, `msv_texte.py` | Regeln R1 bis R7, Texte von App und README |
| `msv_daten.py` | Lesen der vorgerechneten Daten |
| `msv_visualization.py`, `msv_layout.py` | Plotly-Abbildungen (Achsen gesperrt), fester Kopf |
| `data/` | Vorgerechnete Messungen (JSON), Off-policy-Tabellen und Regelzahlen (CSV mit Quelle) |
| `tools/msv_messen.py` | Erzeugt die Messdaten neu |
| `tests/` | Handrechnung, Orakel, Bitgleichheit, Eigenschaften, Zahlen, Verdikte, Randfälle, Layout, Rauchtest, Footer, Laufzeit-Importe, Kern-Kopie |
| `requirements.txt`, `requirements-dev.txt` | Laufzeit-Bibliotheken (ungepinnt), dazu pytest |
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |

## Bewusst nicht umgesetzt

* **Eine Punktregel oder ein Fragebogen mit Karte** (wie bei den Nachbarlinien): keine Punktregel ist belegt; eine bräuchte eine neue Messreihe mit Entwurfs- und Prüfmengen.
* **Voreinstellungen und Seitenleiste:** die Regler stehen im Reiter, zwei je Reiter.
* **Allgemeine Funktionsapproximation, Off-policy mit Näherung, Baird-Divergenz, V-trace, Q(σ), Watkins-Q(λ):** nicht gemessen.
* **Neue Messungen zu fremden Daten im Maß „gleiches Gewicht je Fach“:** nicht gerechnet.
* **PDF-Export:** nicht vorhanden.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Die Messdaten neu erzeugen (rund 40 Minuten, ein Prozess): `python tools/msv_messen.py alle` (vorhandene Dateien bleiben, `--neu` rechnet alles).

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
