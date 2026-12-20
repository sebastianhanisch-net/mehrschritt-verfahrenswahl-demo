"""Die Kern-Kopie `msv_rng.py` ist wortgleich zum gemeinsamen Kern der Reihe (`rw_rng.py`).

* Prüfsumme: ändert jemand die Logik, schlägt der Test an (Textkorrekturen in der kopierten Datei vermeiden, DEMO-PLAYBOOK §11a Punkt 11).
* SplitMix64 gegen eine reine Python-Ganzzahlrechnung und gegen die Referenzwerte des Kerns; zählerbasiert (Reihenfolge der Abfrage egal).
* Liegt der gemeinsame Kern-Ordner der Reihe auf dem Rechner (nur lokal), ist die Kopie zusätzlich textgleich.
* Die Ströme dieser Demo (Pfad 30, Gang 10/11/13/14/40/41) sind je Demo eindeutig; sie werden nur hier festgehalten, damit niemand sie versehentlich ändert (die Messdaten hängen daran)."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

import msv_pfad as P
import msv_rng as R
import msv_sarsa as S

ROOT = Path(__file__).resolve().parent.parent
SHA256 = {"msv_rng.py": "76eb2bca74ed0acf557f780937f4f2bf8b07178ec9a36f6b27da0f28e8cdd186"}


@pytest.mark.parametrize("datei", sorted(SHA256))
def test_pruefsumme_der_kopie(datei):
    assert hashlib.sha256((ROOT / datei).read_bytes()).hexdigest() == SHA256[datei]


def _splitmix_python(seed, i):
    """SplitMix64, Wert Nummer i (ab 0), mit Python-Ganzzahlen (unabhängig von numpy)."""
    m = (1 << 64) - 1
    z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & m
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
    return z ^ (z >> 31)


def test_splitmix_gegen_ganzzahlrechnung_und_referenz():
    assert tuple(int(x) for x in R.splitmix_u64(0, [0, 1, 2])) == R.REFERENZ_SEED0
    for seed in (0, 1234567, 5777, 2 ** 63 + 5):
        werte = R.splitmix_u64(seed, np.arange(50))
        assert [int(x) for x in werte] == [_splitmix_python(seed, i) for i in range(50)]


def test_zaehlerbasiert_reihenfolge_egal():
    a = R.uniform(5000, 1, 0, np.arange(100))
    b = R.uniform(5000, 1, 0, np.arange(100)[::-1])[::-1]
    assert (a == b).all() and ((0 <= a) & (a < 1)).all()


def test_textgleich_zum_kern_wenn_vorhanden():
    kern = ROOT.parent / "rl-erweiterung-planung" / "kern" / "rw_rng.py"
    if not kern.exists():
        pytest.skip("Kern-Ordner der Reihe liegt nicht auf diesem Rechner (nur lokal prüfbar)")
    assert (ROOT / "msv_rng.py").read_text(encoding="utf-8") == kern.read_text(encoding="utf-8")


def test_stroeme_dieser_demo():
    assert P.STROM_PFAD == 30
    assert (S.STROM_ERK, S.STROM_ZUF, S.STROM_TIE, S.STROM_PRIO) == (R.STROM_ERKUNDEN, R.STROM_ZUFALLSAKTION, R.STROM_TIEBREAK, R.STROM_PRIORITAET) == (10, 11, 13, 14)
    assert (S.STROM_RUTSCH, S.STROM_RUTSCHAKT) == (40, 41)
