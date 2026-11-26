"""gflcamb: gradient-free LAPS for cosmology posteriors (cobaya yaml + CAMB) on an MPI pool.

Stages (see README.md):  init (native: trust-region FD Newton + box-aware EL2O)  ->  explore  ->  handoff  ->  production
(the last three through gflcamb.engines adapters to the validated research engines).  Driver: python -m gflcamb.pipeline.
"""
STAGES = ("init", "explore", "handoff", "production")
