"""2026-10-30: indices (in cobaya's sampled-parameter order) of the EXPENSIVE parameters = those the theory code (CAMB) depends on, read
from cobaya's own dependency graph without evaluating anything.  Every other sampled parameter is a cheap nuisance (CAMB cached).
    python slow_idx.py <yaml>   ->  prints e.g. 0-8 style comma list"""
import sys, copy
import candl_compat  # noqa: F401
from cobaya.yaml import yaml_load_file
from cobaya.model import get_model
info = copy.deepcopy(yaml_load_file(sys.argv[1])); info.pop("sampler", None); info.pop("output", None)
m = get_model(info); sampled = list(m.parameterization.sampled_params())
dep = getattr(m.parameterization, "input_dependencies", {})
slow = set()
for name, comp in m.theory.items():
    if not name.startswith("camb"): continue                  # the Boltzmann code (camb, camb.transfers)
    for p in comp.input_params:
        slow |= ({p} if p in sampled else set(dep.get(p, ())))
idx = sorted(sampled.index(p) for p in slow if p in sampled)
print(",".join(map(str, idx)))
