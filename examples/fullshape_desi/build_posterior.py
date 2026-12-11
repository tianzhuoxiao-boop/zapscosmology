"""DESI DR2 full-shape posterior with the exact theory (CLASS + folpsEFT, no emulator), built by the DESI pipeline.

LCDM; power spectrum + bispectrum + post-reconstruction BAO of six tracer bins (all but the QSO full shape), plus Lya BAO
and a BBN prior.  35 sampled parameters (5 cosmological, 30 bias and stochastic); the parameters that enter linearly are
marginalised analytically by desilike.

Needs (DESI members): a clone of https://github.com/cosmodesi/desi-clustering, its path in DESI_CLUSTERING, and read access to
the DR2 full-shape data on the DESI disk at NERSC.
"""
import os, sys

MODEL, TRACERS, EXTERNALS = "base", "all-noqsofs", ["lya", "bbn"]


def get_posterior():
    repo = os.environ.get("DESI_CLUSTERING")
    if not repo:
        raise RuntimeError("set DESI_CLUSTERING to your clone of https://github.com/cosmodesi/desi-clustering")
    for p in (repo, os.path.join(repo, "cosmo/desilike/job_scripts")):
        if p not in sys.path: sys.path.insert(0, p)
    from unblinding_fs_dr2 import get_likelihoods
    from cosmo.desilike.run import get_posterior as build
    names = get_likelihoods(dataset="fs+baor", externals=EXTERNALS, unblind=True, tracers=TRACERS)[0]
    return build(names, model=MODEL, engine="class", truncate_priors=False, return_emulated=False, emulate=None, emulator=False)
