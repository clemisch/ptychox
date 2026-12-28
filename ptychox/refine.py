import jax
import jax.numpy as jnp


def get_schedule(scan):
    """
    Tree of bools with the structure of scan, True for refined parameters.

    Use with eqx.partition(scan, schedule).
    """
    schedule = jax.tree_util.tree_map(lambda _: False, scan)

    return schedule


def get_learning_rates(scan, learning_rate):
    """
    Tree of learning rates with the structure of scan, for Adam.

    Adam steps have about the size of the learning rate, so it is scaled with
    the typical magnitude of each parameter: 1 for object and shifts (in
    pixels), the RMS of the illumination for probes and background. Weights are
    close to 1 and vary by a few percent only, so they get a tenth. It is zero for
    fields without a sensible default.
    """
    probe_rms = float(jnp.sqrt(jnp.mean(jnp.sum(jnp.abs(scan.probes)**2, axis=0))))

    learning_rates = jax.tree_util.tree_map(lambda _: 0., scan)
    learning_rates.object = learning_rate
    learning_rates.shift_offsets = learning_rate
    learning_rates.probes = learning_rate * probe_rms
    if scan.weights is not None:
        learning_rates.weights = 0.1 * learning_rate
    if scan.background is not None:
        learning_rates.background = learning_rate * probe_rms

    return learning_rates


@jax.jit
def get_cost(ampls, scan, ampls_std=None):
    """
    Squared amplitude error, normalized by the measured intensity.

    ampls_std: uncertainty of ampls, broadcastable to (N, Y, X). None means a
        constant, as for pure photon noise, where it is 1/2 for all but the
        lowest counts. Use inf to mask pixels, ampls has to be finite there.

    For minibatches: get_cost(ampls[index], scan.select(index))
    """
    if ampls_std is None:
        ampls_std = 1.

    residuals = (scan.get_forward() - ampls) / ampls_std
    norm = jnp.sum(jnp.square(ampls / ampls_std))
    cost = jnp.sum(jnp.square(residuals)) / norm

    return cost
