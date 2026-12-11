"""One-time serial setup for a cobaya yaml (login node, outside srun):

    python -m zaps.prepare <cobaya.yaml>

builds the cobaya model once (this checks that CAMB and every likelihood load and evaluates the reference point) and writes, next
to the yaml, <stem>.params.npz (sampled-parameter box / proposal / reference) and <stem>.slow_idx.txt (the parameters the
Boltzmann code depends on).  The MPI driver reads these instead of building a cobaya model itself.  Rerun after editing the yaml.
"""
import os, sys, time


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    os.environ["ZAPS_POOL"] = "0"
    yaml = os.path.abspath(sys.argv[1]); t0 = time.time()
    from .desilike_target import is_desilike
    if is_desilike(yaml):
        from .desilike_target import DesilikeModel, write_caches
        R = DesilikeModel(yaml, verbose=True)
    else:
        from .cobaya_target import CobayaModel, write_caches
        R = CobayaModel(yaml, verbose=True)
    lp = R.logpost(R.ref_loc); t1 = time.time(); R.logpost(R.ref_loc + 1e-3 * R.ref_scale); t2 = time.time()
    cache, sfile = write_caches(R, yaml); slow = R.slow_idx()
    print(f"log posterior at the reference point: {lp:.4f}   (model built in {t1 - t0:.0f} s, one evaluation {t2 - t1:.1f} s)")
    print(f"d = {R.d}: {len(slow)} slow (Boltzmann) parameters {[R.pnames[i] for i in slow]}, {R.d - len(slow)} fast (nuisance) parameters")
    print(f"wrote {cache}\nwrote {sfile}")
    if not len(slow):
        print("WARNING: no theory component named camb* / classy* found: every parameter is treated as fast.  Set fast_idx in the run config.")


if __name__ == "__main__":
    main()
