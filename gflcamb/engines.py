"""Adapters to the validated research engines (the scripts in this repo root): exploration (sparsefd_mclmc.py), band hand-off (make_rows_inputs.py)
and endpoint-MH production (run_real.py), all driven through the research pipeline.py, which handles their flags, MPI launch,
deadlines and resume.  Each adapter writes ONE complete research config (research configs/defaults.yaml merged in explicitly) into
the run directory and runs `pipeline.py <cfg> <tag> --only <stage>` in the engine directory.

This is the seam for future development: replace an adapter with a native gflcamb stage that reads and writes the same files
  explore    in : <P>_x0.npz (start draws, mean, cov)          out: <P>_rows.npz (paid rows), <P>.log
  handoff    in : <P>_rows.npz                                  out: <P>_boot.npz, <P>_ens.npz, <P>_train.npz
  production in : <P>_boot.npz, <P>_ens.npz, <P>_train.npz      out: <P>_s<seed>.npz (positions, ESS info)
and the rest of the pipeline is unchanged.
"""
import os, shutil, subprocess, sys, time
import yaml

from . import config as C


def _stem(cfg):
    return os.path.splitext(os.path.basename(cfg["yaml"]))[0]


def research_config(cfg, tag, wall_min=None):
    """gflcamb config -> research pipeline config (dict), validated settings (examples/w0wamnu)."""
    ed = cfg["engine_dir"]; E, Pr = cfg["explore"], cfg["production"]
    base = yaml.safe_load(open(os.path.join(ed, "configs", "defaults.yaml")))
    if E.get("surrogate", "quad+mlp") != "quad+mlp":
        raise ValueError("explore.surrogate: only quad+mlp is allowed (never quadratic-only, LESSONS 25)")
    xf = {"nuis_fd": 1, "cosmo_idx": "auto", "nsteps": int(E["max_steps"]), "net_off": 0,
          "rolling_stop": 1 if E.get("rolling") else 0,
          "equiv_stop": 1 if E.get("stop") == "equiv" else 0, "equiv_dmu": float(E["equiv_dmu"]), "equiv_dlw": float(E["equiv_dlw"])}
    if E.get("chains", "auto") != "auto":
        xf["nchains"] = int(E["chains"])
    pf = {"train": int(Pr["train"]), "transitions": int(Pr["transitions"]), "mlp-width": int(Pr["mlp_width"]), "net-off": 0,
          "ray-fit-steps": int(Pr["fit_steps"]), "coverage-test": int(Pr["coverage_test"]), "ess-target": float(Pr["ess_target"])}
    env = {k: str(v) for k, v in cfg["env"].items()}
    env["PYTHONPATH"] = f"{env.get('PYTHONPATH', '')}:." if env.get("PYTHONPATH") else "."
    rc = C.merge(base, {
        "target": f"cb_{_stem(cfg)}", "yaml": os.path.join("cosmo_yamls", _stem(cfg) + ".yaml"),
        "out_dir": os.path.abspath(cfg["out_dir"]), "seed": int(cfg["seed"]), "env": env,
        "launch": {"init": "", "handoff": "",
                   "explore": C.srun_prefix(cfg, [f"GFL_NUIS_GRAD={cfg.get('fast_partials', 'jax')}"]), "production": C.srun_prefix(cfg, ["GFL_MASTER_EVAL=1"])},
        "explore": {"flags": xf, "allow_unconverged": bool(E.get("allow_unconverged", True))}, "handoff": {"band": cfg["handoff"]["band"]},
        "production": {"ens_in": None, "flags": pf}})
    if wall_min:
        rc["wall_min"] = int(wall_min)
    return rc


def ensure_engine_inputs(cfg, target=None):
    """the research engines look the posterior up as cosmo_yamls/<stem>.yaml (+ its box cache <stem>.params.npz) in the engine dir."""
    ed = cfg["engine_dir"]; y = os.path.join(ed, "cosmo_yamls", _stem(cfg) + ".yaml"); cache = y[:-5] + ".params.npz"
    # 2026-11-16: refresh the engine copy whenever the source yaml changed (it used to be copied only once, so edits after the
    # first run -- e.g. likelihood options -- silently never reached explore/handoff/production).  A changed params block would
    # also invalidate the box cache, so that is refused rather than run with stale bounds.
    if not os.path.exists(y):
        shutil.copy(cfg["yaml"], y)
    elif open(y).read() != open(cfg["yaml"]).read():
        import yaml as _yaml
        old_p, new_p = _yaml.safe_load(open(y)).get("params"), _yaml.safe_load(open(cfg["yaml"])).get("params")
        if old_p != new_p and os.path.exists(cache):
            raise RuntimeError(f"{cfg['yaml']} params changed since {y} was made: the box cache {cache} is stale; "
                               "remove both (and rerun init) or restore the params")
        print(f"[gflcamb] engine yaml {y} refreshed from {cfg['yaml']} (source changed)", flush=True)
        shutil.copy(cfg["yaml"], y)
    if not os.path.exists(cache):
        if target is None:
            raise RuntimeError(f"{cache} missing: run the init stage first (it writes it), or build it serially")
        target.write_box_cache(cache)


def run_stage(cfg, tag, stage, wall_min=None, say=print):
    """run one research stage (explore | handoff | production).  Returns the research pipeline's return code."""
    assert stage in ("explore", "handoff", "production"), stage
    ensure_engine_inputs(cfg)
    rc = research_config(cfg, tag, wall_min); os.makedirs(cfg["out_dir"], exist_ok=True)
    cf = os.path.join(os.path.abspath(cfg["out_dir"]), f"{tag}_research_{stage}.yaml")
    yaml.safe_dump(rc, open(cf, "w"), sort_keys=False)
    cmd = [cfg["python"], "-u", "pipeline.py", cf, tag, "--seed", str(cfg["seed"]), "--only", stage]
    say(f"[{stage}] research engine: {' '.join(cmd)}  (cwd {cfg['engine_dir']})")
    env = dict(os.environ, **rc["env"]); t0 = time.time()
    log = os.path.join(os.path.abspath(cfg["out_dir"]), f"{tag}_{stage}.driver.log")
    with open(log, "w") as fh:
        r = subprocess.run(cmd, cwd=cfg["engine_dir"], env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    say(f"[{stage}] done rc={r} in {time.time() - t0:.0f} s (log {log})")
    return r


def dry_run(cfg, tag, stage):
    """print the exact command the research engine would run (login node, no allocation)."""
    ensure_engine_inputs(cfg)
    rc = research_config(cfg, tag); cf = os.path.join(os.path.abspath(cfg["out_dir"]), f"{tag}_research_{stage}.yaml")
    os.makedirs(cfg["out_dir"], exist_ok=True); yaml.safe_dump(rc, open(cf, "w"), sort_keys=False)
    env = dict(os.environ, **rc["env"])
    return subprocess.run([cfg["python"], "-u", "pipeline.py", cf, tag, "--seed", str(cfg["seed"]), "--only", stage, "--dry-run"],
                          cwd=cfg["engine_dir"], env=env, capture_output=True, text=True).stdout
