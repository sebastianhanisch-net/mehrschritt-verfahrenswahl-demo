"""Auswertung der Messungen: bestes n je Fenster mit Band (Reiter 1), Zerlegung „erster Treffer / danach“ (Reiter 2) und die Urteilstexte der App als reine Funktionen
(`verdikt_*(...) -> (Art, Text)`, DEMO-PLAYBOOK §12). Die Messfunktionen selbst stehen in `msv_naeherung.py` und `msv_sarsa.py`."""

import numpy as np

import msv_constants as C
import msv_pfad as P

# --- Reiter 1: Fenster, bestes n, Band ---------------------------------------------------------------------------------------------------------------


def fenster_liste(E=C.EPISODEN):
    """(Name, erste Episode, letzte Episode + 1); „M_E“ = Mittel über die ersten E Episoden, „genau E“ = Fehler nach genau E Episoden."""
    return [("M_10", 0, 10), ("M_100", 0, 100), (f"M_{E}", 0, E), ("Ende", E - 100, E), ("genau10", 9, 10), ("genau100", 99, 100), (f"genau{E}", E - 1, E)]


def n_name(n):
    return "MC" if n == P.MC else str(n)


def fenster_tabelle(err_abstimmen, err_messen, ns, alphas, boden, lo, hi):
    """Je n: bestes α auf den Abstimmläufen (kleineres α bei Gleichstand), Fehler auf den Messläufen (Mittel ± Standardfehler), Fehler/Boden, gepaarte
    Differenz gegen n = 1 (Differenz, Standardfehler, z), Rand des α-Gitters; dazu das beste n (kleineres n bei Gleichstand) und das Band (alle n, deren Fehler
    höchstens einen Standardfehler über dem besten liegt). `err_*`: Arrays (E, C, R) mit C = len(ns) · len(alphas), n-major."""
    na = len(alphas)
    R = err_messen.shape[2]
    mA = err_abstimmen[lo:hi].mean(axis=0).mean(axis=1)
    mM = err_messen[lo:hi].mean(axis=0)
    zeilen = [i * na + int(np.argmin(mA[i * na:(i + 1) * na])) for i in range(len(ns))]
    base = mM[zeilen[0]]
    out = []
    for i, n in enumerate(ns):
        x = mM[zeilen[i]]
        d = x - base
        se = float(d.std(ddof=1) / np.sqrt(R)) if i > 0 else 0.0
        a = alphas[zeilen[i] - i * na]
        out.append(dict(n=int(n), alpha=a, rand="unten" if a == alphas[0] else ("oben" if a == alphas[-1] else ""),
                        mittel=float(x.mean()), se=float(x.std(ddof=1) / np.sqrt(R)),
                        verh_boden=float(x.mean() / boden) if boden > C.BODEN_MIN else None,
                        d=float(d.mean()), dse=se, z=float(d.mean() / se) if se > 0 else 0.0))
    mittel = [z_["mittel"] for z_ in out]
    best = int(np.argmin(mittel))
    sb = out[best]["se"]
    band = [out[i]["n"] for i in range(len(ns)) if mittel[i] <= mittel[best] + sb]
    return dict(zeilen=out, best=best, bestes_n=out[best]["n"], band=band)


# --- Reiter 2: Zerlegung ---------------------------------------------------------------------------------------------------------------------------


def zerlegung(steps, erster, zens, cap, lams):
    """Je λ: Schritte (Mittel), erster Treffer (Mittel), Schritte danach (Mittel / Median / Maximum), Anteil Läufe ohne Schritte danach, Zensuranteil, gepaartes
    geometrisches Verhältnis gegen λ = 0 (÷/× Standardfehler, z) und Verhältnis der Mittel. Zensierte Läufe zählen mit dem Cap (Obergrenze)."""
    st = np.asarray(steps, dtype=float)
    er = np.minimum(np.asarray(erster), cap).astype(float)
    dan = np.maximum(st - er, 0.0)
    R = st.shape[1]
    zeilen = []
    for i, lam in enumerate(lams):
        rat = np.log(st[i] / st[0])
        mu, se = float(rat.mean()), float(rat.std(ddof=1) / np.sqrt(R))
        zeilen.append(dict(lam=lam, schritte=float(st[i].mean()), erster=float(er[i].mean()), danach_mittel=float(dan[i].mean()),
                           danach_median=float(np.median(dan[i])), danach_max=float(dan[i].max()), anteil_danach_null=float((dan[i] == 0).mean()),
                           zensiert=float(np.asarray(zens)[i].mean()), verh=float(np.exp(mu)), verh_se=float(np.exp(se)),
                           z=mu / se if se > 0 else 0.0, verh_mittel=float(st[i].mean() / st[0].mean())))
    return zeilen


# --- Texte -----------------------------------------------------------------------------------------------------------------------------------------


def z2(x, n=2):
    return f"{x:.{n}f}".replace(".", ",")


def band_text(band):
    namen = [n_name(n) for n in band]
    return namen[0] if len(namen) == 1 else f"{namen[0]} bis {namen[-1]}"


def start_name(v0):
    if v0 == 0:
        return "Orakel-Start (V₀ = 0, das Mittel der wahren Werte; kein neutraler Start)"
    return f"Start daneben (V₀ = {v0:+.1f})".replace(".", ",").replace("-", "−")


def gruppen_name(gs):
    return "Tabelle (Gruppengröße 1)" if gs == 1 else f"Gruppengröße {gs}"


def richtung(erg, fenster=C.FENSTER_FUER_KURVEN):
    """Vergleich des besten n im letzten Fenster („Ende“) mit dem im ersten (M_10): ('größer' | 'kleiner' | 'gleich', Bänder überlappen?)."""
    a, b = erg[fenster[0]], erg[fenster[-1]]
    ueberlapp = bool(set(a["band"]) & set(b["band"]))
    if b["bestes_n"] > a["bestes_n"]:
        return "größer", ueberlapp
    if b["bestes_n"] < a["bestes_n"]:
        return "kleiner", ueberlapp
    return "gleich", ueberlapp


def verdikt_naeherung(gs, v0, daten):
    """Urteil unter den vier Kurven. `daten` = Inhalt von data/msv_naeherung_G{gs}_V{v0}.json. Rein beschreibend: bestes n je Fenster mit Band, die Lücke von n = 1 zum Boden
    im Ende, die Richtung (beste n im Ende gegen die ersten 10 Episoden) mit dem Hinweis, wenn sich die Bänder überlappen, und der Mindestwert-Hinweis am Gitterrand."""
    erg = daten["ergebnis"]["G"]
    boden = daten["boden"]["G"]
    teile = [f"{C.FENSTER_KURZ[f]}: {n_name(erg[f]['bestes_n'])} (Band {band_text(erg[f]['band'])})" for f in C.FENSTER_FUER_KURVEN]
    text = f"**{gruppen_name(gs)}, {start_name(v0)}.** Bestes n je Fenster: " + "; ".join(teile) + ". "
    ende = erg["Ende"]
    z1 = ende["zeilen"][0]
    bst = ende["zeilen"][ende["best"]]
    mc = ende["zeilen"][-1]
    if boden > C.BODEN_MIN:
        text += (f"Im Ende liegt der Fehler von n = 1 beim {z2(z1['verh_boden'], 2)}-Fachen des Bodens, der des besten n beim {z2(bst['verh_boden'], 2)}-Fachen"
                 f" (Monte Carlo: das {z2(mc['verh_boden'], 2)}-Fache). ")
    else:
        text += f"Die Tabelle hat keinen Boden (0); im Ende liegt der Fehler von n = 1 bei {z2(z1['mittel'], 4)}, der von Monte Carlo bei {z2(mc['mittel'], 4)}. "
    r, ue = richtung(erg)
    if r == "gleich":
        text += "Das beste n ist im Ende so groß wie in den ersten 10 Episoden. "
    else:
        text += f"Das beste n ist im Ende {r} als in den ersten 10 Episoden" + (" (die Bänder überlappen: der Unterschied ist nicht gesichert). " if ue else ". ")
    if bst["rand"] == "unten":
        text += f"Das beste α liegt am Rand des Gitters ({z2(bst['alpha'], 4)}): das beste n ist ein Mindestwert."
    return ("warning" if bst["rand"] == "unten" else "info"), text.strip()


def verdikt_gang(zeilen, weg, p):
    """Urteil unter dem Balkenbild des Gangs: Kosten ohne Spur nach dem ersten Treffer; ohne Rutschen der Bereich der Verhältnisse aller λ > 0 und die Gleichheit der λ ≥ 0,8
    (ein „bestes λ“ gibt es dort nicht: sie sind gleich); mit Rutschen das beste λ > 0 mit seinem Verhältnis, der Rang von λ = 1 (Faktor gegen λ = 0,8 als Verhältnis der gepaarten
    Verhältnisse) und die Zensur."""
    z0 = zeilen[0]
    spur = [z for z in zeilen if z["lam"] > 0]
    hoch = [z for z in spur if z["lam"] >= 0.8]
    text = (f"Weg {weg}, {'mit Rutschen p = ' + z2(p, 1) if p > 0 else 'ohne Rutschen'}: λ = 0 braucht im Mittel {z0['schritte']:.0f} Schritte, davon {z0['danach_mittel']:.0f} nach dem ersten Treffer. ")
    art = "info"
    if p == 0:
        text += (f"Jedes λ > 0 braucht das {z2(min(z['verh'] for z in spur), 3)}- bis {z2(max(z['verh'] for z in spur), 3)}-Fache der Schritte von λ = 0 (geometrisch, gepaart). "
                 f"Alle λ ≥ 0,8 brauchen danach höchstens {z2(max(z['danach_mittel'] for z in hoch), 1)} Schritte im Mittel (Verhältnisse {z2(min(z['verh'] for z in hoch), 3)} bis "
                 f"{z2(max(z['verh'] for z in hoch), 3)}): welches λ, sagt dieser Gang nicht.")
    else:
        best = min(spur, key=lambda z: z["verh"])
        z08 = next(z for z in zeilen if z["lam"] == 0.8)
        z1 = next(z for z in zeilen if z["lam"] == 1.0)
        faktor = z1["verh"] / z08["verh"]
        text += (f"Das kleinste Verhältnis hat λ = {z2(best['lam'], 2).rstrip('0').rstrip(',')} mit dem {z2(best['verh'], 3)}-Fachen der Schritte von λ = 0 (geometrisch, gepaart)"
                 + ("; im Bereich 0,8 bis 0,95 ist die Reihenfolge der λ nicht getrennt. " if best["lam"] in (0.8, 0.9, 0.95) else ". ")
                 + f"λ = 1 liegt um den Faktor {z2(faktor, 1)} hinter λ = 0,8 (Verhältnis der gepaarten Verhältnisse)")
        if z1["zensiert"] > 0:
            text += f"; {z2(z1['zensiert'] * 100, 0)} % der Läufe von λ = 1 erreichen die Zielgüte nicht (zensiert, zählen mit dem Cap)"
        text += "."
        if faktor > 1.0:
            art = "warning"
    return art, text


def verdikt_live(r, laeufe, weg, p, lam, gespeichert):
    """Urteil nach dem Live-Knopf: `r` = Zerlegung mit zwei Zeilen (λ = 0 und λ > 0); `gespeichert` = vorgerechnetes Verhältnis desselben λ (oder None)."""
    z0, z1 = r[0], r[1]
    text = (f"Live, {laeufe} Läufe: λ = 0 braucht im Mittel {z0['schritte']:.0f} Schritte, λ = {z2(lam, 2).rstrip('0').rstrip(',')} braucht {z1['schritte']:.0f}; "
            f"Verhältnis {z2(z1['verh'], 3)} (geometrisch, gepaart; {laeufe} Läufe tragen keine Rangfolge der λ)")
    if gespeichert is not None:
        text += f". Vorgerechnet mit mehr Läufen: {z2(gespeichert, 3)}"
    return "info", text + "."
