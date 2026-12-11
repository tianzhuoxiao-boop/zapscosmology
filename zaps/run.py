"""Driver: init -> explore -> hand-off -> production, in one process.  Each stage writes <out>/<tag>_<stage>.pkl; an existing
stage file is loaded instead of recomputed (resume / swap a later stage).  The explorer also checkpoints itself.

  python -m zaps.run <config.yaml> <tag> [--seed N] [--set explore.k=2 ...] [--only init,explore]

Config = zaps/defaults.yaml merged with the given yaml (nested dicts merge key by key).  `yaml` (the cobaya yaml of the
posterior), `out_dir` and `init.x0` are paths relative to the config file.  Methods are picked by name:
  init.method -> zaps.init.INITS,  explore.stop -> zaps.stops.EXPLORE_STOPS,  production.stop -> zaps.stops.PRODUCTION_STOPS.
MPI (under srun): the pool lives in zaps.cobaya_target; rank 0 runs this driver, workers never return.
Output: <out>/<tag>_draws.npz: positions (n, d) = posterior draws, names = the sampled parameters (column order), status.
"""
import argparse, json, os, pickle, sys, time
import numpy as np
import yaml

from .target import Target
from .init import INITS
from .explore import Explorer
from .handoff import handoff
from .production import run_production

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = ("init", "explore", "handoff", "production")


def merge(a, b):
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return out


def load_config(path, sets=()):
    cfg = merge(yaml.safe_load(open(os.path.join(HERE, "defaults.yaml"))), yaml.safe_load(open(path)) if path else {})
    base = os.path.dirname(os.path.abspath(path)) if path else os.getcwd()
    for kv in sets:
        k, v = kv.split("=", 1); node = cfg; ks = k.split(".")
        for k_ in ks[:-1]:
            node = node.setdefault(k_, {})
        node[ks[-1]] = yaml.safe_load(v)
    if not cfg.get("yaml"):
        raise ValueError("config: `yaml` (the cobaya yaml of the posterior) is required")
    rel = lambda f: f if os.path.isabs(f) else os.path.join(base, f)          # paths in a config are relative to the config file
    cfg["yaml"] = rel(cfg["yaml"]); cfg["out_dir"] = rel(cfg.get("out_dir", "runs"))
    if isinstance(cfg["init"].get("x0"), str):
        cfg["init"]["x0"] = rel(cfg["init"]["x0"])
    check_keys(cfg)
    return cfg


def check_keys(cfg):
    """2026-12-10: a stage option the stage does not know is an error at start-up, not silently ignored (the full-shape example
    configs set `production: n: 240`, which never did anything: production chains are `handoff.n`, default = the worker pool)."""
    from .explore import DEFAULTS as EXD
    from .production import DEFAULTS as PRD
    known = dict(explore=set(EXD), production=set(PRD), handoff={"n", "ensemble"})
    bad = [f"{st}.{k}" for st, ks in known.items() for k in (cfg.get(st) or {}) if k not in ks]
    if bad:
        raise ValueError(f"config: unknown option(s) {', '.join(bad)} (see zaps/defaults.yaml; production chains are handoff.n)")


def run(cfg, tag, seed, only=STAGES, say=None):
    out = cfg["out_dir"]; os.makedirs(out, exist_ok=True); P = os.path.join(out, tag)
    logf = open(P + ".log", "a")
    def say_(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"; print(line, flush=True); logf.write(line + "\n"); logf.flush()
    say = say or say_
    for k, v in (cfg.get("env") or {}).items():
        os.environ.setdefault(k, str(v))
    target = Target(cfg["yaml"], fast_idx=cfg.get("fast_idx", "auto"))
    say(f"TARGET {target.name} d={target.d} fast={len(target.fast_idx)} slow={len(target.slow_idx)} seed={seed}")
    rng = np.random.default_rng(seed); res = {}; summary = {}
    for st in STAGES:
        f = f"{P}_{st}.pkl"
        if os.path.exists(f):
            res[st] = pickle.load(open(f, "rb")); say(f"[{st}] loaded {f}"); continue
        if st not in only:
            continue
        t0, c0 = time.time(), target.calls
        if st == "init":
            c = dict(cfg["init"]); r = INITS[c.pop("method")](target, rng, say=say, **c)
        elif st == "explore":
            ce = dict(cfg["explore"]); ck = P + "_explore_ckpt.pkl"
            if os.path.exists(ck):                                         # a resume keeps the checkpoint's chain count
                ce["nchains"] = int(np.shape(pickle.load(open(ck, "rb"))["x"])[0])
            ex = Explorer(target, res["init"], seed=1000 + seed, say=say, **ce)
            r = ex.run(ckpt=P + "_explore_ckpt.pkl")
        elif st == "handoff":
            r = handoff(res["explore"], target, say=say, **cfg["handoff"])
        else:
            r = run_production(target, res["handoff"], seed=seed, say=say, partial_out=P + "_draws_partial.npz", **cfg["production"])
        res[st] = r; pickle.dump(r, open(f, "wb"), protocol=5)
        summary[st] = dict(wall_s=round(time.time() - t0, 1), calls=int(target.calls - c0), status=r.get("status", "ok") if isinstance(r, dict) else "ok")
        say(f"[{st}] done: {summary[st]}")
    if summary:
        json.dump(summary, open(P + "_summary.json", "a")); open(P + "_summary.json", "a").write("\n")
    if "production" in res:
        r = res["production"]; np.savez(P + "_draws.npz", positions=r["positions"], names=np.array(target.names), status=r["status"])
        say(f"TOTAL true calls {sum(s['calls'] for s in summary.values())} this invocation; production {r['status']}"
            + (" SLOWMIX" if r.get("slowmix") else ""))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("tag")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--set", action="append", default=[], metavar="a.b=v")
    ap.add_argument("--only", default=",".join(STAGES))
    a = ap.parse_args()
    run(load_config(a.config, a.set), a.tag, a.seed, only=a.only.split(","))


if __name__ == "__main__":
    main()
