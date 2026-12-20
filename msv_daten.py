"""Lädt die vorgerechneten Messdaten (`data/*.json`, `data/*.csv`). Neuberechnung: `tools/msv_messen.py`. Nichts davon wird in der App live gerechnet, außer dem Gang-Knopf."""

import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
DATEIEN_NAEHERUNG = {0.0: "V0", 0.5: "Vp05", -0.5: "Vm05"}


def pfad_naeherung(gs, v0):
    return DATA / f"msv_naeherung_G{gs}_{DATEIEN_NAEHERUNG[v0]}.json"


def pfad_gang(weg, p):
    return DATA / f"msv_gang_N{weg}_p{str(p).replace('.', '')}.json"


def sha256(pfad):
    return hashlib.sha256(Path(pfad).read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def naeherung(gs, v0):
    return json.loads(pfad_naeherung(gs, v0).read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def gang(weg, p):
    return json.loads(pfad_gang(weg, p).read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def fixpunkt():
    return json.loads((DATA / "msv_fixpunkt.json").read_text(encoding="utf-8"))


def _csv(name):
    with open(DATA / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


@lru_cache(maxsize=None)
def offpol_zeilen():
    """Alle Zeilen der Off-policy-Tabellen (T1 bis T4, T2E) als Liste von Wörterbüchern; Quelle = Kürzel:Zeile der Ergebnisdateien der früheren Messung."""
    return tuple(_csv("msv_offpol_tabellen.csv"))


def offpol(tabelle, zeile, spalte):
    """Die eine Zeile (Tabelle, Zeilentext, Spaltentext); Fehler, wenn sie nicht genau einmal vorkommt."""
    treffer = [z for z in offpol_zeilen() if z["tabelle"] == tabelle and z["zeile"] == zeile and z["spalte"] == spalte]
    if len(treffer) != 1:
        raise KeyError((tabelle, zeile, spalte, len(treffer)))
    return treffer[0]


def zaehlung(tabelle, zeile, spalte):
    """(Zähler, Nenner) einer Zählung; (None, None) bei „nicht ausgewertet“."""
    z = offpol(tabelle, zeile, spalte)
    return (int(z["zaehler"]), int(z["nenner"])) if z["zaehler"] != "" else (None, None)


def zaehl_text(tabelle, zeile, spalte):
    z, n = zaehlung(tabelle, zeile, spalte)
    return "nicht ausgewertet" if z is None else f"{z} von {n}"


@lru_cache(maxsize=None)
def regelzahlen():
    """Alle Zahlen der Regeltabelle (`data/msv_regelzahlen.csv`): Regel, Feld, Zahl (wie im Text), Quelle (Regel und Stück der Reihe) und Herkunft (Regelvorlage, andere Stelle der Vorlage, eigene Daten oder Messdatei der Reihe)."""
    return tuple(_csv("msv_regelzahlen.csv"))
