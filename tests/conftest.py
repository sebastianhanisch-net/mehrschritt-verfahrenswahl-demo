"""Gemeinsame Pfade, BLAS auf einem Thread (vor dem ersten numpy-Import) und die Mini-Instanzen, an denen jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import msv_gang as G  # noqa: E402
import msv_pfad as P  # noqa: E402


@pytest.fixture(scope="session")
def pfad19():
    """Der Zufallspfad der Demo: 19 Fächer, p = 1/2, γ = 1, Start Fach 10."""
    return P.Pfadwelt(19)


@pytest.fixture(scope="session")
def pfad5():
    """Kleiner Pfad (5 Fächer) für die Handrechnung: V* = −2/3, −1/3, 0, 1/3, 2/3."""
    return P.Pfadwelt(5)


@pytest.fixture(scope="session")
def gang_klein():
    """Gang mit Weg 3, Start 1, γ = 9/10, Belohnung 10 an der Tür (Handrechnung in test_oracle_hand.py): V* = 10 · 0,9^3 = 7,29."""
    return G.Gang(3, a=1, gamma=0.9, ziel=10.0, p=0.0)
