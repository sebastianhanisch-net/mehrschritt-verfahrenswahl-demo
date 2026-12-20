"""Wie weit voraus schauen? Verfahrenswahl zwischen Monte Carlo und TD - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Siebtes und letztes Stück der Reihe „Mehrschritt-Lernen: zwischen Monte Carlo und TD“ (Methodenreihen-Stück): drei Reiter (Näherung, Verzögerung, fremde Daten) und die
Regeltabelle „Welche Regel gilt wann?“. Fast alles ist vorgerechnet (data/); live rechnet nur der Knopf im Reiter „Schlüssel, dann Tür“.

Lauffähig mit: streamlit run app.py
"""

import os

# BLAS auf einen Thread: muss vor dem ersten numpy-Import stehen.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import streamlit as st  # noqa: E402

import msv_constants as C  # noqa: E402
import msv_daten as D  # noqa: E402
import msv_evaluation as Ev  # noqa: E402
import msv_gang as G  # noqa: E402
import msv_offpol as O  # noqa: E402
import msv_regeln as R  # noqa: E402
import msv_sarsa as S  # noqa: E402
import msv_texte as T  # noqa: E402
import msv_visualization as V  # noqa: E402
from msv_layout import dunkles_design, kopf_css  # noqa: E402

st.set_page_config(page_title="Wie weit voraus schauen? – Sebastian Hanisch", layout="wide")


def _z(x, n=None):
    s = f"{x:.{n}f}" if n is not None else f"{x:g}"
    return s.replace(".", ",").replace("-", "−")


def _lam(x):
    return _z(x)


START_KURZ = {0.0: "Orakel-Start (0)", 0.5: "daneben (+0,5)", -0.5: "daneben (−0,5)"}


@st.cache_data(show_spinner=False, max_entries=12)
def _live(weg, p, lam, laeufe):
    """Der einzige Live-Lauf: λ = 0 gegen ein λ > 0 auf dem Gang (höchstens Weg 20, 10 Läufe). Prüfabstand wie in der Vorrechnung: 1 ohne Rutschen, 10 mit Rutschen."""
    gang = G.Gang(weg, a=C.GANG_START, gamma=C.GANG_GAMMA, ziel=C.GANG_ZIEL, p=p)
    ein = C.EINSTELLUNGEN[(weg, p)]
    i = list(C.LAMBDAS).index(lam)
    r = S.sarsa_lauf(gang, C.LIVE_SEED, [0.0, lam], [ein[0][0], ein[i][0]], [ein[0][1], ein[i][1]], R=laeufe, cap=C.LIVE_CAP, raster=C.GANG_RASTER[p], nur_nach_treffer=True,
                     ziel_anteil=C.ZIELANTEIL)
    return Ev.zerlegung(r["steps"], r["erster"], r["zens"], C.LIVE_CAP, [0.0, lam])


# --- Kopf --------------------------------------------------------------------------------------------------------------------------------------------
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🔭 Wie weit voraus schauen?")
st.markdown(T.KERNBOTSCHAFT)
st.markdown(T.GRENZE)
st.markdown(
    "Weiter unten: drei Reiter (**Das Tal mit Merkmalen**, **Schlüssel, dann Tür**, **Fremde Daten, langes Fenster**), **Welche Regel gilt wann?**, der **Fachteil**, "
    "**🚧 Wo die Annahmen enden** und **📐 Mathematische Formulierung**."
)

with st.expander("So ist die Demo aufgebaut", expanded=True):
    st.markdown(
        f"""
Dies ist das **siebte und letzte Stück** der Reihe „Mehrschritt-Lernen“: ein **Methodenreihen-Stück**, kein Einsteigerstück. Es rechnet die Messungen der Stücke 1 bis 4 und 6 nicht nach, sondern ordnet sie und misst zwei Dinge selbst.

1. **Reiter 1, Näherung:** Zufallspfad mit {C.PFAD_N} Fächern, der Wert wird in Gruppen benachbarter Fächer abgelegt. Gemessen: das beste n (Länge des Vorausschauens) in vier Zeiträumen des Lernens. Vorgerechnet, nichts live.
2. **Reiter 2, Verzögerung:** Gang „Schlüssel, dann Tür“, SARSA(λ) mit Spur. Gemessen: Schritte bis zur guten Politik, zerlegt in „bis zum ersten Treffer“ und „danach“. Vorgerechnet; live nur λ = 0 gegen ein λ > 0.
3. **Reiter 3, fremde Daten:** ein Absatz mit vorgerechneten Zählungen aus 14 Welten (der Fall fremder Daten wird hier miterklärt; die Zählungen stammen aus einer früheren Messung der Reihe).
4. **Welche Regel gilt wann?** Sieben Richtungs- und Schutzregeln mit Zahlenband, geordnet nach Aufgabenart.

Die Bilder zeigen Mittel über Läufe mit festem Zufalls-Seed; jedes Bild nennt darunter seine Voraussetzung. Zahlen gelten nur für diese Vehikel.
        """
    )

tab1, tab2, tab3 = st.tabs(["Das Tal mit Merkmalen", "Schlüssel, dann Tür", "Fremde Daten, langes Fenster"])

# --- Reiter 1 -------------------------------------------------------------------------------------------------------------------------------------------
with tab1:
    st.markdown(
        f"**Die Frage:** Wie weit soll der Lerner vorausschauen, wenn er seine Schätzung nicht in einer Tabelle, sondern in groben Gruppen von Fächern ablegt? "
        f"Der Pfad hat {C.PFAD_N} Fächer, der Lerner läuft zufällig nach links oder rechts und lernt den Wert jedes Fachs. **Gruppengröße 4** heißt: je 4 benachbarte Fächer teilen sich einen Wert. "
        "Jedes Bild zeigt den Fehler gegen n (n Schritte vorausschauen, MC = bis zum Ende) für einen anderen Zeitraum des Lernens; der grüne Stern ist das beste n, die größeren grünen Punkte sind das Band."
    )
    c1, c2 = st.columns(2)
    with c1:
        gs = st.select_slider("Merkmale (Gruppengröße)", options=list(C.GRUPPEN), value=4, key="gruppe", format_func=lambda g: "Tabelle (1)" if g == 1 else str(g),
                              help="Wie viele benachbarte Fächer sich einen gelernten Wert teilen. 1 = Tabelle (jedes Fach hat seinen Wert).")
    with c2:
        v0 = st.select_slider("Start", options=list(C.STARTS), value=0.0, key="start", format_func=lambda v: START_KURZ[v],
                              help="Anfangswert V₀ aller Fächer. 0 ist hier der Mittelwert der wahren Werte (Orakel-Start, kein neutraler Start); ±0,5 ist „Start daneben“.")
    daten = D.naeherung(gs, v0)
    erg = daten["ergebnis"]["G"]
    st.plotly_chart(V.build_kurven(erg, daten["boden"]["G"]), width="stretch", key="kurven", config=V.CONFIG)
    st.caption(
        f"Zufallspfad N = {daten['pfad_n']}, p = 1/2, γ = 1, Start in der Mitte; Maß: RMS gegen die wahren Werte, **gleiches Gewicht je Fach**; Start: {Ev.start_name(v0)}; "
        f"{daten['laeufe']} Läufe, {daten['episoden']} Episoden, α je n auf Zufalls-Seed {daten['seed_abstimmen']} aus 14 Werten (0,0001 bis 1,0) abgestimmt, Fehler auf Zufalls-Seed {daten['seed_messen']} gemessen; "
        "Band = alle n, deren Fehler höchstens einen Standardfehler über dem besten liegt (Fehlerbalken: ± ein Standardfehler). "
        + (f"Gestrichelt: der Boden ({_z(daten['boden']['G'], 4)}). " if daten["boden"]["G"] > C.BODEN_MIN else "Die Tabelle hat keinen Boden (0). ")
        + f"Der Startwert allein hat den Fehler {_z(daten['start_fehler']['G'], 4)}."
    )
    art, text = Ev.verdikt_naeherung(gs, v0, daten)
    getattr(st, art)(text)
    st.markdown("**Was bleibt, wenn man sehr langsam lernt (α → 0)?** Der Fehler des exakten Grenzwerts, geteilt durch den Boden (gleiches Gewicht je Fach, Pfad N = 19):")
    fx = D.fixpunkt()
    zeilen = []
    for k, n in enumerate(fx["ns"]):
        if n in ("128", "1000"):
            continue
        zeilen.append({"n": n, **{f"Gruppe {g}": _z(fx["tabelle"][f"{g}|G"]["verhaeltnisse"][k], 3) for g in (2, 4, 10)}})
    st.dataframe(zeilen, hide_index=True, width="stretch")
    st.caption(
        "Der Ein-Schritt-Fehler (n = 1) bleibt bei groben Merkmalen auch ohne Rauschen weit über dem Boden; er fällt mit n stark bis etwa n = 16 (Gruppe 2: schon bei n = 2). "
        "Monte Carlo ist in der Besuchsnorm genau der Boden, in gleichem Gewicht liegt es darüber (1,012 bei Gruppe 2, 1,038 bei Gruppe 4, 1,127 bei Gruppe 10). "
        "Lerner und Grenzwert stimmen nicht überein (Gruppe 4, Ende, abgestimmtes α: n = 1 liegt beim 2,19-Fachen des Bodens, der Grenzwert bei 3,27; n = 16 beim 1,14-Fachen, der Grenzwert bei 1,08). "
        "Deutung, nicht gemessen: der Grenzwert will großes n, die Streuung kleines n, das beste n im Lernversuch ist eine Abwägung."
    )

# --- Reiter 2 -------------------------------------------------------------------------------------------------------------------------------------------
with tab2:
    st.markdown(
        "**Die Frage:** Kommt die Belohnung erst spät (der Roboter muss erst den **Schlüssel** holen und dann zur **Tür**), hilft eine Spur (λ > 0)? "
        f"Der Gang hat Weg N Fächer; der Schlüssel liegt links in Fach 0, die Tür hinter dem letzten Fach, der Roboter startet in Fach {C.GANG_START} ohne Schlüssel. Belohnung +{C.GANG_ZIEL:g} nur an der Tür, γ = {_z(C.GANG_GAMMA)}. "
        "SARSA(λ) lernt mit ε-gieriger Wahl; gezählt werden Schritte, bis die gierige Politik mindestens 95 % des besten Wertes erreicht."
    )
    c1, c2 = st.columns(2)
    with c1:
        weg = st.select_slider("Weg N (Fächer zwischen Schlüssel und Tür)", options=list(C.WEGE), value=20, key="weg",
                               help="Je länger der Weg, desto später kommt die Belohnung nach dem Schlüssel.")
    with c2:
        rutschen = st.toggle("Mit Rutschen (p = 0,2)", value=True, key="rutschen",
                             help="Mit Wahrscheinlichkeit 0,2 wird statt der gewählten Aktion eine zufällige (links oder rechts) ausgeführt. Ohne Rutschen sind alle λ ab 0,8 gleich: dieser Gang trägt dann die Frage „welches λ“ nicht.")
    p = 0.2 if rutschen else 0.0
    gd = D.gang(weg, p)
    zl = gd["fein"]["zerlegung"]
    st.plotly_chart(V.build_gang(zl, weg, p), width="stretch", key="gang", config=V.CONFIG)
    st.caption(
        f"Gang, Weg {weg}, {'mit Rutschen p = 0,2' if rutschen else 'ohne Rutschen'}; Prüfabstand {gd['raster']}; {gd['laeufe']} Läufe, Zufalls-Seed {gd['seed']}; "
        f"V*(Start) = {_z(gd['vstar'], 3)}; (α, ε) je λ auf Zufalls-Seed 7101 abgestimmt (Einstellungen im Fachteil); zensierte Läufe zählen mit dem Cap {gd['cap']} (die Zahlen sind dann Obergrenzen). "
        "Grau: Schritte bis zum ersten Treffer der Tür (für λ mit gleicher Erkundung ε dieselben; ε ist je λ abgestimmt, daher kleine Unterschiede); rot: Schritte danach."
    )
    art, text = Ev.verdikt_gang(zl, weg, p)
    getattr(st, art)(text)
    tab = []
    for z in zl:
        tab.append({"λ": _lam(z["lam"]), "Schritte (Mittel)": _z(z["schritte"], 0), "davon danach (Mittel / Median / Maximum)": f"{_z(z['danach_mittel'], 0)} / {_z(z['danach_median'], 0)} / {_z(z['danach_max'], 0)}",
                    "Verhältnis zu λ = 0 (÷/× Standardfehler)": "1" if z["lam"] == 0 else f"{_z(z['verh'], 3)} (÷/× {_z(z['verh_se'], 2)})", "zensiert": f"{_z(z['zensiert'] * 100, 0)} %"})
    st.dataframe(tab, hide_index=True, width="stretch")
    st.caption("Verhältnis = geometrisches Mittel der Läufe-Verhältnisse (gleiche Würfe in jeder Zeile, gepaart), nicht der Quotient der Mittel in der Spalte davor (Weg 20 mit Rutschen, λ = 1: Quotient der Mittel 0,43, geometrisches Verhältnis 0,203). "
               "Die Reihenfolge innerhalb der λ von 0,8 bis 0,95 ist nicht gepaart getestet und nicht abgesichert; (α, ε) je λ stammen aus nur 8 bis 12 Abstimmläufen, und ε unterscheidet sich je λ.")
    st.markdown("**Selbst nachrechnen (live):** λ = 0 gegen λ = 0,8, höchstens Weg 20 und 10 Läufe. Das zeigt den Faktor, nicht die Rangfolge der λ.")
    geht = weg <= C.LIVE_WEG_MAX
    if st.button(f"▶ Live rechnen: λ = 0 gegen λ = 0,8 ({C.LIVE_LAEUFE} Läufe)", key="live", disabled=not geht,
                 help=f"Rechnet {C.LIVE_LAEUFE} Läufe je λ neu (lokal gemessen etwa 0,2 bis 11 Sekunden, je nach Weg und Rutschen; in der Cloud länger). Bei Weg 40 nur vorgerechnet." if geht else "Bei Weg 40 nur vorgerechnet (der Lauf dauert zu lange für die App)."):
        with st.spinner("Rechne …"):
            rl = _live(weg, p, 0.8, C.LIVE_LAEUFE)
        gesp = next(z["verh"] for z in zl if z["lam"] == 0.8)
        art, text = Ev.verdikt_live(rl, C.LIVE_LAEUFE, weg, p, 0.8, gesp)
        getattr(st, art)(text)
    elif not geht:
        st.caption("Bei Weg 40 gibt es keinen Live-Lauf (nur vorgerechnet).")

# --- Reiter 3 -------------------------------------------------------------------------------------------------------------------------------------------
with tab3:
    st.markdown(T.ABSATZ_FREMDE_DATEN)
    st.markdown("**Zählung der Fälle** (gierige Zielpolitik, 24 Fälle je Verfahren; „schadet“ = Verhältnis zu n = 1 über 1,25 mit z > 3, „hilft“ = unter 0,80 mit z < −3):")
    zeilen_t1 = []
    namen_t1 = ["schadet nach 500 Übergängen", "schadet nach 8000 Übergängen", "hilft n > 1 nach 500 (alle 14 Welten)", "hilft n > 1 nach 500, nur p = 0,1 (7 Welten)",
                "hilft n > 1 nach 500, nur p = 0 (7 Welten)", "hilft n > 1 nach 8000, nur p = 0,1 (7 Welten)", "weiche Zielpolitik (12 Fälle), schadet nach 8000"]
    for zeile in namen_t1:
        row = {"": zeile}
        for spalte, kopf in (("ois", "ois (gewöhnliche Gewichte)"), ("pdcv", "pdcv"), ("tree", "Tree Backup")):
            row[kopf] = D.zaehl_text("T1", zeile, spalte)
        zeilen_t1.append(row)
    st.dataframe(zeilen_t1, hide_index=True, width="stretch")
    st.caption(
        "Voraussetzung: 14 Welten (Lagerroboter-Raster 6×6 und 8×8, Pfad 1×19), Rutschen p = 0 und 0,1, γ = 0,99, 54 Läufe je Fall, z je Welt-Cluster; Maß: Besuchsverteilung der Zielpolitik, "
        "nicht „gleiches Gewicht je Fach“ (für das Maß der Linie nicht neu gerechnet). Die Zählung „schadet / hilft“ gilt nur für diese Welten und diese Regel. "
        "Näheres und Tabelle 2 und 3 im Fachteil."
    )
    st.info("Nicht gemessen: Off-policy mit Näherung (Baird-Divergenz), Spuren mit Näherung, V-trace, Kappung, Q(σ), Watkins-Q(λ).")

# --- Regeltabelle ----------------------------------------------------------------------------------------------------------------------------------------
with st.expander("Welche Regel gilt wann? (R1 bis R7, nach Aufgabenart)"):
    st.markdown(
        "Jede Regel ist eine **Richtung mit Zahlenband**, keine Punktregel. Stufe M = Messung der Linie (Kern, SplitMix64), V = Messung eines früheren Stücks der Reihe. "
        "Was nicht gemessen wurde, steht unter „keine Aussage“."
    )
    for aufgabe, regeln in R.regeln_nach_aufgabe().items():
        st.markdown(f"#### {aufgabe}")
        for r in regeln:
            st.markdown(
                f"**{r.nr}. {r.regel}**\n\n"
                f"* *Zahlenband:* {r.band}\n"
                f"* *Voraussetzung:* {r.voraussetzung}\n"
                f"* *Maß und Start:* {r.mass}\n"
                f"* *Beleg:* {r.beleg} (Stufe {r.stufe}); mehr in der Demo `{r.demo}`."
            )
    st.markdown("#### Keine Aussage (nicht gemessen oder nicht belegbar)")
    for k in R.KEINE_AUSSAGE:
        st.markdown(f"* {k}")

# --- Fachteil --------------------------------------------------------------------------------------------------------------------------------------------
with st.expander("Fachteil: Tabellen, Fenster, Zensur, Handinstanz"):
    st.markdown("**Reiter 1: bestes n je Fenster und Maß** (gewählte Gruppengröße und gewählter Start; Band in Klammern; „genau E“ = Fehler nach genau E Episoden, „M_E“ = Mittel der ersten E Episoden):")
    zeilen = []
    for name in ("M_10", "M_100", "M_1000", "Ende", "genau10", "genau100", "genau1000"):
        row = {"Fenster": name}
        for m in ("G", "B"):
            t = daten["ergebnis"][m][name]
            row[C.MASS_NAMEN[m]] = f"{Ev.n_name(t['bestes_n'])} ({Ev.band_text(t['band'])})"
        zeilen.append(row)
    st.dataframe(zeilen, hide_index=True, width="stretch")
    st.caption(f"Gruppe {gs}, {Ev.start_name(v0)}. Ein Gleichstand im Fehler zählt für das kleinere n. Das Band ist keine Konfidenzaussage über das beste n.")
    st.markdown("**Bestes n im Fenster „Ende“, alle Gruppen und Starts** (gleiches Gewicht je Fach; „MC“ = bis zum Ende; Mindestwert, wenn das beste α am Gitterrand 0,0001 liegt):")
    zeilen = []
    for g in C.GRUPPEN:
        row = {"Gruppe": "Tabelle" if g == 1 else str(g)}
        for v in C.STARTS:
            d = D.naeherung(g, v)
            t = d["ergebnis"]["G"]["Ende"]
            b = t["zeilen"][t["best"]]
            row[START_KURZ[v]] = f"{Ev.n_name(t['bestes_n'])} ({Ev.band_text(t['band'])})" + (" Mindestwert" if b["rand"] == "unten" else "")
        zeilen.append(row)
    st.dataframe(zeilen, hide_index=True, width="stretch")
    st.markdown("**Exakter Grenzwert (α → 0), Fehler geteilt durch den Boden, beide Maße:**")
    zeilen = []
    for g in (2, 4, 10):
        for m in ("G", "B"):
            k = fx["tabelle"][f"{g}|{m}"]
            zeilen.append({"Gruppe, Maß": f"{g}, {C.MASS_NAMEN[m]}", "Boden": _z(k["boden"], 4), **{n: _z(x, 3) for n, x in zip(fx["ns"], k["verhaeltnisse"])}})
    st.dataframe(zeilen, hide_index=True, width="stretch")
    st.caption("Der Grenzwert gilt für die Stichprobenverteilung des Lerners (Besuchsnorm). In gleichem Gewicht ist der Monte-Carlo-Grenzwert nicht der beste; in der Besuchsnorm schon.")

    st.markdown("**Reiter 2: Prüfabstand und Einstellungen.** Mittel der Schritte bei p = 0, Prüfabstand 1 gegen das Standardraster (alle 25 / 100 / 250 Schritte), gleiche Läufe:")
    zeilen = []
    for w in C.WEGE:
        g0 = D.gang(w, 0.0)
        zeilen.append({"Weg": w, **{f"λ = {_lam(l)}": f"{_z(a, 0)} / {_z(b, 0)}" for l, a, b in zip(g0["lambdas"], g0["fein"]["schritte_mittel"], g0["standard"]["schritte_mittel"])}})
    st.dataframe(zeilen, hide_index=True, width="stretch")
    st.caption("Fein / Standardraster. Das Standardraster rundet nach oben und verfälscht die Zerlegung „erster Treffer / danach“: damit stand bei λ ≥ 0,9 zuerst ein „danach“ von 12 (Weg 10), 24 bis 25 (Weg 20) und 50 (Weg 40) Schritten, mit Prüfabstand 1 ist es überall 0.")
    zeilen = [{"Weg, Rutschen": f"{w}, {_z(q, 1)}", **{f"λ = {_lam(l)}": f"α {_z(a)}, ε {_z(e)}" for l, (a, e) in zip(C.LAMBDAS, C.EINSTELLUNGEN[(w, q)])}} for q in C.RUTSCHEN for w in C.WEGE]
    st.dataframe(zeilen, hide_index=True, width="stretch")
    st.caption("(α, ε) je λ auf Zufalls-Seed 7101 abgestimmt (12 beziehungsweise 8 Läufe), hier übernommen; ein anderes Abstimmgitter ist nicht geprüft.")

    st.markdown("**Reiter 3: Begriffe, Tabelle 2 und 3, Handinstanz.**")
    st.markdown(T.FACHTEIL_FREMDE_DATEN)
    st.markdown("*Voraussetzungen der Tabellen 1 bis 3:* " + T.VORAUSSETZUNG_OFFPOL)
    st.markdown("**Tabelle 1, Lesehinweise.** " + T.LESEHINWEIS_TABELLE_1)
    st.markdown("**Tabelle 2: Schwelle über den ESS-Anteil** (ois, gierig, Welt-Cluster-z, 24 Fälle; gemessener ESS-Anteil (E W)² / E[W²] des Falls, nicht die Formel q^(n−1): tief = höchstens 0,41 (14 Fälle), hoch = mindestens 0,50 (10 Fälle); die Grenze liegt in der Lücke der Daten):")
    zeilen = []
    for zeile in ("tief (ESS-Anteil höchstens 0,41)", "hoch (ESS-Anteil mindestens 0,50)"):
        zeilen.append({"": zeile, **{sp: D.zaehl_text("T2", zeile, sp) for sp in ("nach 500", "nach 8000", "nach 8000, nur p = 0,1")}})
    st.dataframe(zeilen, hide_index=True, width="stretch")
    st.markdown("Die drei tiefen Fälle, die nach 8000 Übergängen nach Welt-Cluster-z nicht schaden, einzeln (Verhältnis zu n = 1, z nach Welt-Cluster, z nach Läufen):")
    zeilen = []
    for fall in ("ESS 0,116 (ε_b 0,3, n 16), nach 8000", "ESS 0,271 (ε_b 0,2, n 16), nach 8000", "ESS 0,409 (ε_b 0,2, n 8), nach 8000"):
        zeilen.append({"Fall": fall, "Verhältnis": _z(float(D.offpol("T2E", fall, "Verhältnis")["wert"]), 2), "z (Welt-Cluster)": _z(float(D.offpol("T2E", fall, "z")["wert"]), 1),
                       "z (Läufe)": _z(float(D.offpol("T2E", fall, "z Läufe")["wert"]), 1)})
    st.dataframe(zeilen, hide_index=True, width="stretch")
    st.caption("Der Fall mit ESS-Anteil 0,116 ist kein „unschädlicher“, sondern ein nach Welt-Cluster-z nicht abgesicherter: nur in den Welten mit p = 0,1 schadet er mit dem 21,81-Fachen (z = 3,2). Die Schwelle ist eine Zählung, keine feste Zahl.")
    st.markdown("**Tabelle 3: Größe des Effekts**, nur p = 0,1 (27 Läufe, 7 Welten), n = 16, Verhältnis zu n = 1 (geometrisch gemittelt):")
    zeilen = []
    for eps in ("0,1", "0,2", "0,3", "0,45", "0,6", "0,8"):
        row = {"ε_b": eps}
        for sp in ("ois nach 500", "tree nach 500", "ois nach 8000", "tree nach 8000"):
            z = D.offpol("T3", eps, sp)
            row[sp.replace("tree", "Tree Backup")] = f"×{_z(float(z['wert']), 2)} {z['urteil']}" + (f" (Läufe-z: {z['urteil_laeufe']})" if z["urteil_laeufe"] != z["urteil"] else "")
        zeilen.append(row)
    st.dataframe(zeilen, hide_index=True, width="stretch")
    st.caption(T.BODEN_ALPHA)
    st.markdown("**Handinstanz zum Nachrechnen** (Gang 1×4, γ = 1/2, Zielpolitik immer Osten, Verhalten Osten 7/10 und sonst 1/10, also ρ = 10/7 bei Osten und 0 sonst; Brüche aus der Rekursion gerechnet):")
    zeilen = []
    for t, n, g, w, pd, tr, rt in O.hand_tabelle():
        zeilen.append({"Start t, n": f"t{t}, n = {n}", "ois G (Gewicht W)": f"{O.bruch_text(g)} (W = {O.bruch_text(w)})", "pdcv G": O.bruch_text(pd), "Tree G": O.bruch_text(tr), "Retrace G": O.bruch_text(rt)})
    st.dataframe(zeilen, hide_index=True, width="stretch")
    st.caption(
        "Bei n = 1 sind alle vier Ziele gleich. ESS-Anteil des Gangs = 0,7^(n−1) exakt (0,49 für n = 3). Die Zeile „t0, n = 3“ zeigt die Kernbotschaft: ein einziger abweichender Schritt macht das ois-Gewicht null, "
        "Tree Backup nutzt die Rückgabe trotzdem."
    )
    st.markdown(T.HINWEIS_ORIGINAL)
    st.markdown("**Begriffe**")
    for wort, erklaerung in T.BEGRIFFE:
        st.markdown(f"* **{wort}:** {erklaerung}")
    st.caption("Mehr zu Grundbegriffen der Reihe: Seite „Grundlagen“ auf sebastianhanisch.net.")

with st.expander("🚧 Wo die Annahmen enden"):
    st.markdown(
        """
* **Keine Punktregel.** „Bester Blick“ steht nie als einzelne Zahl, sondern als Richtung mit Band, Vehikel und Fehlermaß.
* **Reiter 1:** nur Gruppenmerkmale (state aggregation), on-policy, ein Pfad mit 19 Fächern. Das beste n ist ein Band mit α-Boden, kein Punktwert; bei Gruppe 10 ist n = 64 im Fenster „Ende“ ein Mindestwert (das beste α liegt am Gitterrand 0,0001). Keine allgemeinen linearen Merkmale, keine Off-policy-Näherung, keine Spuren mit Näherung.
* **Reiter 2:** der Gang ist ein Anfangswert-Fall (Q₀ = 0): irgendein positiver Wert auf dem Weg genügt, damit die gierige Politik ihn wählt. „Irgendein λ ≥ 0,5 hilft, nach dem ersten Treffer alles“ ist belegt; „welches λ“ nur mit Rutschen. Nicht gemessen: dichte Zwischenbelohnung, mehr als ein Schlüssel, Raster statt Linie.
* **Reiter 3:** Zählungen aus 14 Welten, Maß Besuchsverteilung der Zielpolitik; kein Beleg für andere Aufgaben.
* **Deutungen sind keine Messungen:** „TD mittelt über Nachbarn“, „die Spur wird bei groben Merkmalen zum Boden-Ausgleich“, „der Wert der frühen Fächer wird subnormal“.
* **Vorgerechnet statt live:** die Reihe nennt „100 Läufe live“; hier rechnet nur ein Knopf mit 10 Läufen live, alles andere ist vorgerechnet (112 Einstellungen, 60 Läufe, 1000 Episoden je Zufalls-Seed brauchen auf einem belegten Rechner 1 bis 4 Minuten).
        """
    )

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind ein Zufallspfad oder ein Gang und eine feste oder lernende Politik; gesucht ist der Wert $V$ der Fächer beziehungsweise eine gute Politik.

| Symbol | Bedeutung |
|---|---|
| $n$ | Zahl der Schritte, die das Ziel vorausschaut ($n = 1$: TD(0); $n \ge$ Episodenlänge: Monte Carlo) |
| $\alpha$ | Lernrate |
| $\gamma$ | Abzinsung ($\gamma = 1$ auf dem Pfad, $0{,}99$ im Gang) |
| $\Phi$ | Merkmalsmatrix: Zeile $s$ hat eine 1 in der Gruppe von Fach $s$ |
| $D$ | Besuchsverteilung des Lerners (erwartete Besuche ab dem Start, als Diagonalmatrix) |
| $\lambda$ | Spurparameter ($\gamma\lambda$ ist der Abklingfaktor der Spur) |

**n-Schritt-Ziel:** $G_{t:t+n} = R_{t+1} + \gamma R_{t+2} + \dots + \gamma^{n-1} R_{t+n} + \gamma^{n}\,\hat V(S_{t+n})$, bei Episodenende die Restsumme. **Aktualisierung mit Gruppenmerkmalen:**
$w_g \leftarrow w_g + \alpha\,(G_{t:t+n} - w_g)$ für die Gruppe $g$ von $S_t$ (semi-gradient: das Ziel zählt als fest).

**Grenzwert für $\alpha \to 0$:** $\Phi^\top D\,(I - P^n)\,\Phi\, w_n = \Phi^\top D \sum_{k<n} P^k r$ mit der substochastischen Übergangsmatrix $P$ und den erwarteten Belohnungen $r$ (Masse im Endzustand fällt weg); für Monte Carlo ist $w$ die Projektion von $V^*$ in der Norm $D$.

**SARSA($\lambda$), ersetzende Spuren:** $\delta = r + \gamma Q(s',a') - Q(s,a)$, $E \leftarrow \gamma\lambda E$, $E(s,a) \leftarrow 1$, $Q \leftarrow Q + \alpha\,\delta\,E$.

**Off-policy-Ziele** (Brüche in der Handinstanz): importance sampling $W = \prod \rho$ mit $\rho = \pi/b$; Tree Backup ersetzt $\rho$ durch $\pi(A|S)$, Retrace durch $\min(1,\rho)$; ESS-Anteil $= (\mathbb E W)^2 / \mathbb E[W^2]$.
        """
    )

st.markdown("---")
st.markdown(
    "**Die Messungen dieser Reihe:** [TD gegen Monte Carlo](https://sebastianhanisch-td-gegen-monte-carlo-demo.streamlit.app/) · [n-Schritt-TD](https://sebastianhanisch-n-schritt-td-demo.streamlit.app/) · "
    "[λ-Rückgabe und Spuren](https://sebastianhanisch-lambda-rueckgabe-demo.streamlit.app/) · [SARSA(λ)](https://sebastianhanisch-sarsa-lambda-demo.streamlit.app/) · "
    "[GAE](https://sebastianhanisch-gae-demo.streamlit.app/). **Nachbarn:** [Off-Policy-Evaluation](https://sebastianhanisch-off-policy-demo.streamlit.app/) · "
    "[Q-Learning](https://sebastianhanisch-q-learning-demo.streamlit.app/) · [SARSA gegen Q-Learning](https://sebastianhanisch-sarsa-demo.streamlit.app/) · "
    "[Spärlich oder dicht?](https://sebastianhanisch-sparse-dicht-demo.streamlit.app/)."
)
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
