"""Config = gflcamb/defaults.yaml merged with a run yaml (nested dicts merge key by key), then `--set a.b=v` overrides."""
import os
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))


def merge(a, b):
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return out


def load(path=None, sets=()):
    cfg = merge(yaml.safe_load(open(os.path.join(HERE, "defaults.yaml"))), yaml.safe_load(open(path)) if path else {})
    for kv in sets:
        k, v = kv.split("=", 1); node = cfg; ks = k.split(".")
        for k_ in ks[:-1]:
            node = node.setdefault(k_, {})
        node[ks[-1]] = yaml.safe_load(v)
    if not cfg.get("yaml"):
        raise ValueError("config: `yaml` (the cobaya yaml of the posterior) is required")
    # ${VAR} in python / env / paths come from the shell; an env entry whose variable is unset is dropped (inherited as is)
    ex = lambda v: os.path.expandvars(v) if isinstance(v, str) else v
    if any("$" in str(ex((cfg.get("env") or {}).get(k, ""))) for k in ("PYTHONPATH", "GFLCAMB_JAXLIKES")):
        raise ValueError("set CAMB_PATH (CAMB 1.6.7 + CosmoRec build, see SETUP.md) and GFLCAMB_JAXLIKES before running")
    cfg["env"] = {k: ex(v) for k, v in (cfg.get("env") or {}).items() if "$" not in str(ex(v))}
    cfg["python"] = ex(cfg.get("python") or "")
    if not cfg["python"] or "$" in cfg["python"]:
        cfg["python"] = "python"
    if not cfg.get("engine_dir"):
        cfg["engine_dir"] = os.path.dirname(HERE)
    for k in ("yaml", "out_dir", "engine_dir"):
        cfg[k] = ex(cfg[k])
    base = os.path.dirname(os.path.abspath(path)) if path else os.getcwd()     # relative paths are relative to the config file
    ab = lambda p: p if (p is None or os.path.isabs(p)) else os.path.normpath(os.path.join(base, p))
    cfg["yaml"], cfg["out_dir"], cfg["engine_dir"] = ab(cfg["yaml"]), ab(cfg["out_dir"]), ab(cfg["engine_dir"])
    if isinstance(cfg["init"].get("x0"), str):
        cfg["init"]["x0"] = ab(cfg["init"]["x0"])
    return cfg


def nodes(cfg):
    n = cfg["launch"]["nodes"]
    return int(os.environ.get("SLURM_NNODES", "1")) if n == "auto" else int(n)


def ranks(cfg):
    return nodes(cfg) * int(cfg["launch"]["ranks_per_node"])


def srun_prefix(cfg, extra_env=()):
    """the MPI launch line of a stage: one master + (ranks - 1) CAMB workers, -c cpus_per_rank, OMP = cpus_per_rank."""
    L = cfg["launch"]; c = int(L["cpus_per_rank"])
    env = " ".join([f"OMP_NUM_THREADS={c}"] + list(extra_env))
    return f"env {env} srun -n {ranks(cfg)} --ntasks-per-node={int(L['ranks_per_node'])} -c {c} --cpu-bind=threads"
