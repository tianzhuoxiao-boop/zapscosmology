"""gflcamb driver: init -> explore -> handoff -> production, inside ONE allocation (CAMB start-up paid once per stage, not per job).

  python -m gflcamb.pipeline <config.yaml> <tag> [--only init,explore] [--set a.b=v ...] [--dry-run]

Run the driver itself OUTSIDE srun (inside salloc / sbatch): it launches each MPI stage with srun.  Stages whose outputs exist are
skipped (resume).  Every stage appends its wall time and status to <out_dir>/<tag>_pipeline.json.
  init       native gflcamb (srun step: `python -m gflcamb.pipeline --stage-init ...`): <P>_init.npz, <P>_x0.npz, <P>_slow_idx.txt
  explore / handoff / production   research engines through gflcamb.engines (see there for the file contract)
"""
import argparse, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from gflcamb import config as C, engines as EN                                   # noqa: E402

OUTPUTS = {"init": ["{P}_init.npz", "{P}_x0.npz"], "explore": ["{P}_rows.npz"],
           "handoff": ["{P}_boot.npz", "{P}_ens.npz", "{P}_train.npz"], "production": ["{P}_s{seed}.npz"]}


def stage_init(cfg_path, tag, sets):
    """runs under srun: rank 0 drives, the others serve CAMB evaluations."""
    cfg = C.load(cfg_path, sets); P = os.path.join(cfg["out_dir"], tag); os.makedirs(cfg["out_dir"], exist_ok=True)
    logf = open(P + "_init.log", "a")
    def say(m):
        line = f"[{time.strftime('%H:%M:%S')}] {m}"; print(line, flush=True); logf.write(line + "\n"); logf.flush()
    from gflcamb.target import CosmoTarget
    from gflcamb.init import run_init, save_explorer_start
    T = CosmoTarget(cfg["yaml"], fast_partials=cfg.get("fast_partials", "jax"), say=say)
    EN.ensure_engine_inputs(cfg, T)
    r = run_init(T, cfg["init"], np.random.default_rng(int(cfg["seed"])), say=say)
    np.savez(P + "_init.npz", X0=r["X0"], mean=r["mean"], cov=r["cov"], mode=r["mode"], logp_mode=r["logp_mode"],
             pnames=np.array(T.names), info=np.array(json.dumps(r["info"], default=float)))
    save_explorer_start(r, P + "_x0.npz")
    open(P + "_slow_idx.txt", "w").write(",".join(map(str, T.slow_idx)) + "\n")
    say(f"INIT outputs: {P}_init.npz, {P}_x0.npz, {P}_slow_idx.txt")
    T.close(); logf.close(); sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)                                               # skip interpreter teardown (CAMB/JAX/MPI segfault there, job 61245982)


def remaining_min():
    """minutes left in the current allocation (SLURM_JOB_END_TIME), or None outside one."""
    end = os.environ.get("SLURM_JOB_END_TIME")
    if end:
        return max(1, int((int(end) - time.time()) / 60) - 1)
    jid = os.environ.get("SLURM_JOB_ID")
    if not jid:
        return None
    try:                                                    # squeue %L: [D-]HH:MM:SS, MM:SS or "UNLIMITED"
        s = subprocess.run(["squeue", "-h", "-j", jid, "-o", "%L"], capture_output=True, text=True, timeout=30).stdout.strip()
        days, _, hms = s.rpartition("-"); p = [int(x) for x in hms.split(":")]
        sec = (int(days) * 86400 if days else 0) + (p[-3] * 3600 if len(p) == 3 else 0) + p[-2] * 60 + p[-1]
        return max(1, sec // 60 - 1)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?"); ap.add_argument("tag", nargs="?")
    ap.add_argument("--only", default=None); ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--stage-init", nargs=2, metavar=("CONFIG", "TAG"))
    a = ap.parse_args()
    if a.stage_init:
        return stage_init(a.stage_init[0], a.stage_init[1], a.set)
    a.config = os.path.abspath(a.config)                       # the init stage reloads it from inside srun
    cfg = C.load(a.config, a.set); tag = a.tag; P = os.path.join(cfg["out_dir"], tag); seed = int(cfg["seed"])
    os.makedirs(cfg["out_dir"], exist_ok=True); stages = (a.only.split(",") if a.only else cfg["stages"])
    summ_f = P + "_pipeline.json"; summ = json.load(open(summ_f)) if os.path.exists(summ_f) else {}
    for st in ("init", "explore", "handoff", "production"):
        if st not in stages:
            continue
        if all(os.path.exists(f.format(P=P, seed=seed)) for f in OUTPUTS[st]):
            print(f"[{st}] outputs exist, skipped"); continue
        t0 = time.time(); print(f"[{st}] {time.strftime('%H:%M:%S')}", flush=True)
        if a.dry_run:
            if st == "init":
                print("  " + C.srun_prefix(cfg) + f" {cfg['python']} -u -m gflcamb.pipeline --stage-init {a.config} {tag}")
            else:
                print(EN.dry_run(cfg, tag, st)[-2000:])
            continue
        if st == "init":
            env = dict(os.environ, **{k: str(v) for k, v in cfg["env"].items()})
            env["PYTHONPATH"] = HERE + ":" + env.get("PYTHONPATH", "")
            cmd = C.srun_prefix(cfg).split() + [cfg["python"], "-u", "-m", "gflcamb.pipeline", "--stage-init", a.config, tag] + sum((["--set", s] for s in a.set), [])
            with open(P + "_init.driver.log", "w") as fh:
                rc = subprocess.run(cmd, env=env, cwd=HERE, stdout=fh, stderr=subprocess.STDOUT).returncode
        else:
            rc = EN.run_stage(cfg, tag, st, wall_min=remaining_min())
        ok = rc == 0 and all(os.path.exists(f.format(P=P, seed=seed)) for f in OUTPUTS[st])
        summ[st] = {"wall_s": round(time.time() - t0, 1), "status": "OK" if ok else f"FAIL rc={rc}"}
        json.dump(summ, open(summ_f, "w"), indent=1); print(f"[{st}] {summ[st]}", flush=True)
        if not ok:
            sys.exit(f"STAGE_FAIL {st}")


if __name__ == "__main__":
    main()
