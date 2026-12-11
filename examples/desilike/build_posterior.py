"""Template: return the desilike posterior that ZAPS should sample.

ZAPS calls get_posterior() once in every MPI worker.  Build the posterior exactly as for any desilike sampler, with the exact
theory (no emulator): the Boltzmann code is then the expensive, non-differentiable part, and everything after it is JAX.

Requirements on the returned object:
  - it is callable with a dict {parameter name: value} and returns the log posterior (desilike >= 2.0, JAX);
  - `.params` lists the parameters; the varied, non-derived ones are sampled;
  - analytically marginalised parameters may stay marginalised (they are not sampled; see README for their reconstruction).
"""


def get_posterior():
    # Replace this body with your own analysis, for example:
    #
    #     from desilike.theories import Cosmoprimo
    #     from desilike.likelihoods import ObservablesGaussianLikelihood
    #     from desilike.posterior import Posterior          # or the helper your pipeline provides
    #     cosmo = Cosmoprimo(engine="class")                # exact Boltzmann code, not an emulator
    #     likelihood = ...                                  # observables + theory + covariance
    #     return Posterior(likelihood)
    #
    raise NotImplementedError("edit examples/desilike/build_posterior.py: build and return your desilike posterior")
