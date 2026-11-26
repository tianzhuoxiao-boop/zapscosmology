"""Gradient-free LAPS pipeline: init (MAP + start) -> explore -> hand-off -> production.

Thin driver over the stage scripts (bfgs_init.py, sparsefd_mclmc.py, make_rows_inputs.py, run_real.py); same
behaviour as runs_camb/cold_pipe11_camb.sh.  Each stage is a registered function that writes a fixed file contract,
so swapping a method = write one function with @stage(kind, name) and set `method: name` in the config.

File contract (P = out_dir/tag):
  init        -> P_x0.npz     X0 (n, d) start ensemble, mean (d,), cov (d, d) [, mode, init_X, init_Y paid rows]
  explore     -> P.npz, P_rows.npz, P.log (contains "STOP at step"; "CKPT_EXIT" = checkpointed, rerun to resume)
  handoff     -> P_boot.npz (xm, Sigma), P_ens.npz (X), P_train.npz (X, Y, DX, DV, DG)
  production  -> P_s<seed>.npz (+ P.stdout with ESS-STOP / MIX-CHECK / PROD_* flags)
A stage whose outputs already exist is skipped (resume).  Production's surrogate is picked by run_real.py --surrogate
(registry in surrogates.py).

Usage: python pipeline.py configs/<cfg>.yaml <tag> [--seed N] [--only init,explore,...] [--out-dir DIR]
"""
import argparse, json, os, re, shlex, shutil, subprocess, sys, time
import yaml

PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = {"init": {}, "explore": {}, "handoff": {}, "production": {}}
OUTPUTS = {"init": ["{P}_x0.npz"], "explore": ["{P}_rows.npz"], "handoff": ["{P}_boot.npz", "{P}_ens.npz", "{P}_train.npz"],
           "production": ["{P}_s{seed}.npz"]}


def stage(kind, name):
    def reg(f):
        STAGES[kind][name] = f
        return f
    return reg


def flags(d):
    """{"k": v} -> ["--k", "v"]; keys verbatim (sparsefd uses _, run_real uses -); True/False -> 1/0."""
    out = []
    for k, v in d.items():
        out += [f"--{k}", str(int(v) if isinstance(v, bool) else v)]
    return out


class DryRun(Exception):
    pass


def run(cfg, kind, script, args, log, mode="w", env=None, timeout=None):
    """Run a stage script with the stage's launch prefix (e.g. 'srun -n 256 ...'; '' = serial) and env."""
    e = dict(os.environ, **{k: str(v) for k, v in cfg.get("env", {}).items()}, **(env or {}))
    cmd = shlex.split(cfg.get("launch", {}).get(kind, "")) + [PY, "-u", script] + [str(a) for a in args]
    if cfg.get("_dry"):
        print("  " + " ".join(f"{k}={v}" for k, v in {**cfg.get("env", {}), **(env or {})}.items()) + " " + shlex.join(cmd) + f" > {log}")
        raise DryRun
    with open(log, mode) as fh:
        try:
            return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=e, cwd=HERE, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            return -9


# ---------------- init: MAP + Laplace/EL2O start ----------------
@stage("init", "newton")
def init_newton(cfg, P, seed):
    """bfgs_init.py: MAP (init.map picks the optimiser, registry bfgs_init.MAP_METHODS + map_methods.py; default newton on
    synthetic targets, tr_nbfgs on a partial-covmat cobaya target), then the Laplace/EL2O start."""
    c = cfg["init"]
    env = {"BFGS_ENGINE": "newton"}
    if c.get("map"):
        env["MAP_METHOD"] = c["map"]
    run(cfg, "init", "bfgs_init.py", [cfg["target"], seed, f"{P}_init"] + c.get("args", [2, "pooled", 0, 1.5]),
        f"{P}_init.log", env=env)
    if not os.path.exists(f"{P}_init_x0.npz"):
        sys.exit(f"INIT_FAIL (see {P}_init.log)")
    shutil.copy(f"{P}_init_x0.npz", f"{P}_x0.npz")


# ---------------- explore: sparse-FD LAPS with surrogate force ----------------
@stage("explore", "sparse_laps")
def explore_sparse_laps(cfg, P, seed):
    c = dict(cfg["explore"]["flags"]); X = f"{P}_x0.npz"
    if c.get("cosmo_idx") == "auto":                      # slow (cosmology) parameter indices from the cobaya yaml
        ok = lambda s_: re.fullmatch(r"\d+(,\d+)*", s_) is not None
        if not (os.path.exists(f"{P}_slow_idx.txt") and ok(open(f"{P}_slow_idx.txt").read().strip())):
            e = dict(os.environ, **{k: str(v) for k, v in cfg.get("env", {}).items()})
            out = subprocess.run([PY, "slow_idx.py", cfg["yaml"]], capture_output=True, text=True, cwd=HERE, env=e).stdout
            idx = [l_.strip() for l_ in out.splitlines() if ok(l_.strip())]
            if not idx:
                sys.exit(f"SLOW_IDX_FAIL: no index list in slow_idx.py output:\n{out[-500:]}")
            open(f"{P}_slow_idx.txt", "w").write(idx[-1] + "\n")
        c["cosmo_idx"] = open(f"{P}_slow_idx.txt").read().strip()
    if cfg.get("wall_min"):
        c["ckpt_deadline"] = int(cfg["_end"] - 180)
    a = flags({"target": f"bench:{cfg['target']}", "seed": 1000 + seed, "x0_npz": X, "m0_npz": X, "quad_npz": X, **c,
               "out": f"{P}.npz"})
    resume = os.path.exists(f"{P}_ckpt.pkl")
    if resume:
        open(f"{P}.log", "a").write(f"RESUME_SEGMENT {int(time.time())}\n")
    rc = run(cfg, "explore", "sparsefd_mclmc.py", a, f"{P}.log", mode="a" if resume else "w",
             env={"XLA_FLAGS": cfg.get("xla_flags", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")})
    log = open(f"{P}.log").read()
    if "STOP at step" not in log:
        if rc == 3 or "CKPT_EXIT" in log.rsplit("RESUME_SEGMENT", 1)[-1]:   # exit code 3 = checkpoint written
            sys.exit("EXPLORE_CHECKPOINTED (rerun to resume)")
        if not (cfg["explore"].get("allow_unconverged") and "EXPLORE_UNCONVERGED" in log):
            sys.exit(f"EXPLORE_FAIL (see {P}.log)")
        print("FLAG explore budget reached before the stop rule (allow_unconverged)")


# ---------------- hand-off: band states + training rows for production ----------------
@stage("handoff", "band")
def handoff_band(cfg, P, seed):
    run(cfg, "handoff", "make_rows_inputs.py", [f"{P}_rows.npz", P, cfg["target"], cfg["handoff"].get("band", "med")],
        f"{P}_handoff.log", env={"GFL_BOXONLY": "1"})
    if not all(os.path.exists(f.format(P=P, seed=seed)) for f in OUTPUTS["handoff"]):
        sys.exit(f"HANDOFF_FAIL (see {P}_handoff.log)")


# ---------------- production: surrogate trajectories, exact-endpoint MH ----------------
@stage("production", "endpoint_mh")
def production_endpoint_mh(cfg, P, seed):
    c = dict(cfg["production"]["flags"])
    if c.get("net-off") == "auto":                        # MLP residual only if exploration's class selection chose it
        m = re.findall(r"CLASS calls.*-> ([a-zA-Z]+)", open(f"{P}.log").read())
        c["net-off"] = (0 if m[-1] == "MLP" else 1) if m else int(cfg["explore"]["flags"].get("net_off", 1))   # 2026-11-05: no class choice -> follow exploration   # not 2: the additive residual was rejected 15/15 refits on
                                                            # full-CMB at 80 of ~115 s per refit (RESULTS sec. 162)
    if cfg["production"].get("ens_in"):
        shutil.copy(cfg["production"]["ens_in"], f"{P}_ens.npz")
    if cfg.get("wall_min"):                               # graceful stop (final npz written), hard timeout as backstop
        c["deadline"] = int(cfg["_end"] - 240)
    a = flags({**c, "boot-in": f"{P}_boot.npz", "ens-in": f"{P}_ens.npz", "train-npz": f"{P}_train.npz", "seed": seed,
               "out": P})
    tmo = cfg["_end"] - time.time() - 60 if cfg.get("wall_min") else None
    run(cfg, "production", "run_real.py", a, f"{P}.stdout", timeout=tmo)
    out = open(f"{P}.stdout").read()
    st = "SUCCESS" if re.search("ESS-STOP|MIX-CHECK", out) else "PROD_TRUNCATED"
    for f in ("PROD_SLOWMIX", "PROD_UNCONVERGED", "DEADLINE_STOP"):
        if f in out:
            st = f
    st = {"DEADLINE_STOP": "PROD_TRUNCATED"}.get(st, st)
    print(f"STATUS {st}")
    return st


def merge(base, over):
    """Config over defaults: nested dicts merge key by key, anything else replaces."""
    out = dict(base)
    for k, v in over.items():
        out[k] = merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def ntasks(prefix):
    m = re.search(r"(?:-n|--ntasks)[ =](\d+)", prefix or "")
    return int(m.group(1)) if m else None


def resolve_auto(cfg):
    """Fill "auto" flags from the target and launch prefixes: explore nchains = one FD wave, (srun tasks - 1 master) / 2k
    legs per chain (16 serial); production
    chains = srun tasks (32 serial), pool = mpi under srun, target/yaml from the top-level target (cb_* -> cobaya)."""
    if not cfg.get("target") and cfg.get("yaml"):         # cobaya: the bench target is named after the yaml
        cfg["target"] = "cb_" + os.path.splitext(os.path.basename(cfg["yaml"]))[0]
    cfg.setdefault("out_dir", "runs")
    if cfg.get("launch") == "auto":                       # full_fix1 layout on every node of the current allocation
        nn = int(os.environ.get("SLURM_JOB_NUM_NODES", 0))
        srun = f"srun -n {64 * nn} --ntasks-per-node=64 -c 4 --cpu-bind=threads"
        cfg["launch"] = {"init": f"env OMP_NUM_THREADS=4 GFL_MASTER_EVAL=1 {srun}",
                         "explore": f"env OMP_NUM_THREADS=4 GFL_NUIS_GRAD=jax {srun}", "handoff": "",
                         "production": f"env OMP_NUM_THREADS=4 GFL_MASTER_EVAL=1 {srun}"} if nn else \
                        {"init": "", "explore": "", "handoff": "", "production": ""}
    L, ex, pr = cfg["launch"], cfg["explore"]["flags"], cfg["production"]["flags"]
    if ex.get("nchains") == "auto":
        n = ntasks(L.get("explore")); ex["nchains"] = (n - 1) // (2 * int(ex.get("k", 1))) if n else 16
    if pr.get("chains") == "auto":
        pr["chains"] = ntasks(L.get("production")) or 32
    if pr.get("pool") == "auto":
        pr["pool"] = "mpi" if L.get("production") else "serial"
    if pr.get("target") == "auto":
        if cfg.get("yaml"):
            pr["target"] = "cobaya"; pr.setdefault("yaml", cfg["yaml"])
        else:
            pr["target"] = f"bench:{cfg['target']}"
    return cfg


def load_config(path):
    cfg = yaml.safe_load(open(path))
    dflt = os.path.join(os.path.dirname(os.path.abspath(path)), "defaults.yaml")
    if os.path.exists(dflt) and os.path.abspath(dflt) != os.path.abspath(path):
        cfg = merge(yaml.safe_load(open(dflt)), cfg)
    return resolve_auto(cfg)


SCRIPTS = {"explore": "sparsefd_mclmc.py", "production": "run_real.py"}


def preflight(cfg):
    """Fail fast on the login node, before an allocation is spent: every config flag must be an option of its stage
    script (static scan of add_argument), and the files the config names must exist."""
    bad = []
    for kind, script in SCRIPTS.items():
        known = set(re.findall(r"add_argument\(\s*[\"'](--[\w-]+)", open(os.path.join(HERE, script)).read()))
        bad += [f"{kind}.flags.{k} (not an option of {script})" for k in cfg[kind].get("flags", {}) if f"--{k}" not in known]
    for f in [cfg.get("yaml"), cfg["production"].get("flags", {}).get("yaml"), cfg["production"].get("ens_in")]:
        if f and not os.path.exists(os.path.join(HERE, f)):
            bad.append(f"missing file {f}")
    t = cfg.get("target", "")
    if t.startswith("cb_") and not os.path.exists(os.path.join(HERE, "cosmo_yamls", t[3:] + ".yaml")):
        bad.append(f"target {t} needs cosmo_yamls/{t[3:]}.yaml")
    for kind in STAGES:
        if cfg[kind].get("method") not in STAGES[kind]:
            bad.append(f"{kind}.method {cfg[kind].get('method')!r} not in {sorted(STAGES[kind])}")
    if bad:
        sys.exit("CONFIG_FAIL:\n  " + "\n  ".join(bad))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("tag")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--only", default="init,explore,handoff,production")
    ap.add_argument("--out-dir", default=None, help="override the config's out_dir")
    ap.add_argument("--dry-run", action="store_true", help="print each stage's resolved command, run nothing")
    ap.add_argument("--set", action="append", default=[], metavar="a.b.c=v",
                    help="override one config value (YAML-parsed), e.g. --set production.flags.tau-tail=1; repeatable")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for kv in a.set:
        k, v = kv.split("=", 1); node = cfg; ks = k.split(".")
        for k_ in ks[:-1]:
            node = node.setdefault(k_, {})
        node[ks[-1]] = yaml.safe_load(v)
    if a.out_dir:
        cfg["out_dir"] = a.out_dir
    preflight(cfg)
    os.makedirs(os.path.join(HERE, cfg["out_dir"]), exist_ok=True)
    cfg["_end"] = time.time() + 60 * cfg.get("wall_min", 0)
    if a.dry_run:
        cfg["_dry"] = True
        for kind in a.only.split(","):
            print(f"[{kind}] {cfg[kind].get('method')}")
            try:
                STAGES[kind][cfg[kind]["method"]](cfg, os.path.join(cfg["out_dir"], a.tag),
                                                   a.seed if a.seed is not None else cfg.get("seed", 1))
            except DryRun:
                pass
            except (FileNotFoundError, OSError) as e_:   # a stage that reads an earlier stage's output before launching
                print(f"  (needs earlier stage output: {e_.filename})")
        return
    seed = a.seed if a.seed is not None else cfg.get("seed", 1)
    P = os.path.join(cfg["out_dir"], a.tag)
    summ_f = os.path.join(HERE, f"{P}_pipeline.json")   # per-stage wall + status, accumulated over resumed invocations
    summ = json.load(open(summ_f)) if os.path.exists(summ_f) else {}
    for kind in ("init", "explore", "handoff", "production"):
        if kind not in a.only.split(","):
            continue
        if all(os.path.exists(os.path.join(HERE, f.format(P=P, seed=seed))) for f in OUTPUTS[kind]):
            print(f"[{kind}] outputs exist, skipped"); continue
        method = cfg[kind].get("method")
        print(f"[{kind}] {method}  {time.strftime('%H:%M:%S')}", flush=True)
        t0 = time.time(); r = None
        try:
            r = STAGES[kind][method](cfg, P, seed)
        except SystemExit as e:
            r = str(e.code); raise
        finally:
            s_ = summ.setdefault(kind, {"method": method, "wall_s": 0.0})
            s_["wall_s"] = round(s_["wall_s"] + time.time() - t0, 1); s_["status"] = r or "OK"
            json.dump(summ, open(summ_f, "w"), indent=1)


if __name__ == "__main__":
    main()
