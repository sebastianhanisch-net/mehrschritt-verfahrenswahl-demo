"""Neuberechnung der vorgerechneten Messdaten der Demo (data/*.json). Aufruf (Test-venv, `< /dev/null`, ein Rechenprozess):

    python tools/msv_messen.py naeherung <Gruppengröße> <V0>     # Reiter 1, eine Zelle (112 Einstellungen, 60 Läufe, 1000 Episoden, zwei Zufalls-Seeds: etwa 1 bis 4 min)
    python tools/msv_messen.py gang <Weg> <Rutschen>             # Reiter 2, eine Zelle (Weg 40 ohne Rutschen mit Prüfabstand 1: etwa 3 bis 4 min)
    python tools/msv_messen.py fixpunkt                          # exakter Grenzwert je n (Sekunden)
    python tools/msv_messen.py alle                              # alles, der Reihe nach; fertige Zellen werden übersprungen (--neu erzwingt die Neuberechnung)

Die Zellen sind unabhängig und wiederaufnehmbar. Jede Datei nennt Einstellungen, Zufalls-Seeds, Boden, Rechenzeit und das Ergebnis; die App und die Tests lesen sie
über `msv_daten.py`. Zufall nur SplitMix64 (`msv_rng.py`)."""

import json
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import msv_constants as C  # noqa: E402
import msv_evaluation as Ev  # noqa: E402
import msv_fixpunkt as Fx  # noqa: E402
import msv_gang as G  # noqa: E402
import msv_naeherung as Na  # noqa: E402
import msv_pfad as P  # noqa: E402
import msv_sarsa as S  # noqa: E402

DATA = ROOT / "data"


def v0_name(v0):
    return {0.0: "V0", 0.5: "Vp05", -0.5: "Vm05"}[v0]


def datei_naeherung(gs, v0):
    return DATA / f"msv_naeherung_G{gs}_{v0_name(v0)}.json"


def datei_gang(N, p):
    return DATA / f"msv_gang_N{N}_p{str(p).replace('.', '')}.json"


def schreibe(pfad, obj):
    pfad.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def messe_naeherung(gs, v0, E=C.EPISODEN, R=C.LAEUFE):
    env = P.Pfadwelt(C.PFAD_N)
    gid, ngr = P.gruppen(env, gs)
    ns = list(C.NS)
    n_cfg = [n for n in ns for _ in C.ALPHAS]
    a_cfg = list(C.ALPHAS) * len(ns)
    boden = {m: Fx.boden(env, gs, m) for m in ("G", "B")}
    V = np.zeros(env.Sd)
    V[1:env.N + 1] = v0
    start_fehler = {m: float(np.sqrt(((V - env.Vstar) ** 2 * (env.gew_gleich if m == "G" else env.gew_besuch)).sum())) for m in ("G", "B")}
    sek = []
    err = {}
    for name, seed in (("abstimmen", C.SEED_ABSTIMMEN), ("messen", C.SEED_MESSEN)):
        t0 = time.perf_counter()
        eg, eb = Na.lerne_online_n_merkmal(env, seed, R, E, n_cfg, a_cfg, gid, ngr, v0=v0)
        sek.append(round(time.perf_counter() - t0, 1))
        err[name] = {"G": eg, "B": eb}
        print(f"# Gruppe {gs}, Start {v0:+.1f}, Zufalls-Seed {seed}: {sek[-1]} s", flush=True)
    zellen = {}
    for m in ("G", "B"):
        zellen[m] = {}
        for name, lo, hi in Ev.fenster_liste(E):
            zellen[m][name] = Ev.fenster_tabelle(err["abstimmen"][m], err["messen"][m], ns, list(C.ALPHAS), boden[m], lo, hi)
    return dict(gruppe=gs, start=v0, pfad_n=C.PFAD_N, episoden=E, laeufe=R, seed_abstimmen=C.SEED_ABSTIMMEN, seed_messen=C.SEED_MESSEN,
                ns=[Ev.n_name(n) for n in ns], alphas=list(C.ALPHAS), gewichte=ngr, boden=boden, start_fehler=start_fehler, sekunden=sek, ergebnis=zellen)


def messe_gang(N, p):
    gang = G.Gang(N, a=C.GANG_START, gamma=C.GANG_GAMMA, ziel=C.GANG_ZIEL, p=p)
    ein = C.EINSTELLUNGEN[(N, p)]
    R, raster = C.GANG_LAEUFE[p], C.GANG_RASTER[p]
    lams = list(C.LAMBDAS)
    out = dict(weg=N, rutschen=p, vstar=gang.Vstar, laeufe=R, raster=raster, cap=C.GANG_CAP, seed=C.GANG_SEED_MESSEN, lambdas=lams,
               einstellungen=[list(e) for e in ein], sekunden={})
    for name, ras in (("fein", raster), ("standard", None)):
        if name == "standard" and p > 0.0:
            continue
        t0 = time.perf_counter()
        r = S.sarsa_lauf(gang, C.GANG_SEED_MESSEN, lams, [e[0] for e in ein], [e[1] for e in ein], R=R, cap=C.GANG_CAP, raster=ras, nur_nach_treffer=(ras is not None),
                         ziel_anteil=C.ZIELANTEIL)
        out["sekunden"][name] = round(time.perf_counter() - t0, 1)
        print(f"# Gang N={N} p={p} Prüfabstand {ras}: {out['sekunden'][name]} s", flush=True)
        out[name] = dict(zerlegung=Ev.zerlegung(r["steps"], r["erster"], r["zens"], C.GANG_CAP, lams),
                         schritte_mittel=[float(x) for x in r["steps"].mean(axis=1)],
                         steps_erste3=r["steps"][:, :3].tolist(), erster_erste3=np.minimum(r["erster"], C.GANG_CAP + 1)[:, :3].tolist())
    return out


def messe_fixpunkt():
    env = P.Pfadwelt(C.PFAD_N)
    out = dict(ns=[Ev.n_name(n) if n is not None else "MC" for n in Fx.NS], pfad_n=C.PFAD_N, tabelle={})
    for gs in (2, 4, 10):
        for m in ("G", "B"):
            out["tabelle"][f"{gs}|{m}"] = dict(boden=Fx.boden(env, gs, m), verhaeltnisse=Fx.verhaeltnisse(env, gs, m))
    return out


def main(argv):
    DATA.mkdir(exist_ok=True)
    neu = "--neu" in argv
    argv = [a for a in argv if a != "--neu"]
    cmd = argv[0] if argv else "alle"
    if cmd == "naeherung":
        gs, v0 = int(argv[1]), float(argv[2])
        schreibe(datei_naeherung(gs, v0), messe_naeherung(gs, v0))
    elif cmd == "gang":
        N, p = int(argv[1]), float(argv[2])
        schreibe(datei_gang(N, p), messe_gang(N, p))
    elif cmd == "fixpunkt":
        schreibe(DATA / "msv_fixpunkt.json", messe_fixpunkt())
    elif cmd == "alle":
        f = DATA / "msv_fixpunkt.json"
        if neu or not f.exists():
            schreibe(f, messe_fixpunkt())
        for p in C.RUTSCHEN:
            for N in C.WEGE:
                f = datei_gang(N, p)
                if neu or not f.exists():
                    schreibe(f, messe_gang(N, p))
        for v0 in C.STARTS:
            for gs in C.GRUPPEN:
                f = datei_naeherung(gs, v0)
                if neu or not f.exists():
                    schreibe(f, messe_naeherung(gs, v0))
        print("fertig", flush=True)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
