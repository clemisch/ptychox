"""Near-field maximum likelihood reconstruction of a Siemens star.

The data was recorded in a cone beam behind a focus at P25, PETRA III, and is
part of the cdtools examples, see near_field_ptycho.py there.  Object, probe and
scan positions are refined jointly with minibatch Adam on the amplitude error.

This is a standalone ptychox example.  It reads the CXI file directly with
h5py; cdtools and PyTorch are not required.
"""

from pathlib import Path

import equinox as eqx
import h5py
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
from tqdm import tqdm

import ptychox as px


data_path = Path(
    "/home/clem/git/ptychox/ext/cdtools/"
    "examples/example_data/PETRAIII_P25_Near_Field_Ptycho.cxi"
)

# Reconstruction settings
focus_distance = 3.65e-3  # focus to sample in [m], not stored in the file
n_epochs = 100
batch_size = 10
learning_rate = 0.02
random_seed = 0
plot_every = 5
show_plot = True
output_path = Path("ml_nearfield_result.npz")


def percentile_limits(image):
    lo, hi = np.nanpercentile(np.asarray(image), [1, 99])
    if not np.isfinite(lo) or not np.isfinite(hi):
        return 0.0, 1.0
    if hi <= lo:
        delta = max(abs(float(lo)) * 1e-6, 1e-6)
        return lo - delta, hi + delta
    return float(lo), float(hi)


with h5py.File(data_path, "r") as cxi:
    detector = cxi["entry_1/instrument_1/detector_1"]
    patterns = detector["data"][()].astype(np.float32)
    bad_pixels = detector["mask"][()] != 0
    distance = float(detector["distance"][()])
    detector_basis = detector["basis_vectors"][()].astype(np.float64)
    wavelength = float(cxi["entry_1/instrument_1/source_1/wavelength"][()])

    # CXI stores sample translations; ptychox uses motion of the illumination
    # relative to the sample, hence the minus sign.
    translations = -cxi[
        "entry_1/sample_1/geometry_1/translation"
    ][()].astype(np.float64)

amplitudes = np.sqrt(patterns)
amplitudes[:, bad_pixels] = 0
# Photon noise is constant for amplitudes, bad pixels are masked.
amplitudes_std = jnp.where(bad_pixels, jnp.inf, 0.5)

# Project the translations onto the two detector axes, i.e. the array axes.
detector_pixel_size = np.linalg.norm(detector_basis, axis=0)
positions = translations @ (detector_basis / detector_pixel_size)

# The cone beam is equivalent to a parallel beam with demagnified pixels and
# distance (Fresnel scaling theorem).
magnification = (focus_distance + distance) / focus_distance
pixel_size = detector_pixel_size / magnification
kernel = px.prop.get_kernel_angular_spectrum(
    amplitudes.shape[1:], pixel_size, wavelength, distance / magnification
)

# Start with the mean pattern as probe, propagated back to the sample.
mean_amplitude = np.sqrt(np.mean(np.square(amplitudes), axis=0))
probe = px.prop.from_nearfield(mean_amplitude, kernel)

scan = px.scan.Scan.from_positions(
    positions, 
    probe, 
    wavelength, 
    pixel_size, 
    kernel=kernel, 
    name="siemens"
)

amplitudes = jnp.asarray(amplitudes)
n_frames = len(amplitudes)

print(f"frames: {n_frames}")
print(f"detector/probe shape: {probe.shape}")
print(f"object shape: {scan.object.shape}")
print(f"object pixel size: {np.round(pixel_size * 1e9, 1)} nm (y, x)")

###############################################################################
# RECONSTRUCTION
###############################################################################

schedule = px.refine.get_schedule(scan)
schedule.object = True
schedule.probes = True
schedule.shift_offsets = True

learning_rates = px.refine.get_learning_rates(scan, learning_rate)
learning_rates = eqx.filter(learning_rates, schedule)
active, passive = eqx.partition(scan, schedule)

# Relative learning rate, lowered towards the end to average out minibatch noise.
# The last incomplete batch of an epoch is dropped.
batch_size = min(batch_size, n_frames)
n_batches = n_frames // batch_size
decay = optax.piecewise_constant_schedule(
    1.0,
    {
        int(0.5 * n_epochs) * n_batches: 0.3,
        int(0.8 * n_epochs) * n_batches: 1 / 3,
    },
)
# Treat real and imaginary parts as separate parameters, Adam takes smaller steps
# for complex ones.
optimizer = optax.contrib.split_real_and_imaginary(optax.adam(decay))
opt_state = optimizer.init(active)


@jax.jit
def step(active, passive, opt_state, ampls, ampls_std, index):
    def get_cost(active):
        scan = eqx.combine(active, passive)
        cost = px.refine.get_cost(ampls, scan.select(index), ampls_std)
        return cost

    cost, grads = jax.value_and_grad(get_cost)(active)
    # jax returns the conjugate of the direction of steepest ascent
    grads = jax.tree.map(jnp.conj, grads)
    updates, opt_state = optimizer.update(grads, opt_state, active)
    updates = jax.tree.map(jnp.multiply, updates, learning_rates)
    active = optax.apply_updates(active, updates)

    return active, opt_state, cost


fig, axes = plt.subplots(2, 2, figsize=(9, 8))
images = []
for axis, image, title, cmap in zip(
    axes.ravel(),
    (jnp.abs(scan.object), jnp.angle(scan.object), jnp.abs(probe), jnp.angle(probe)),
    ("|object|", "arg(object)", "|probe|", "arg(probe)"),
    ("gray", "twilight", "gray", "twilight"),
):
    lo, hi = percentile_limits(image)
    images.append(axis.imshow(image, cmap=cmap, vmin=lo, vmax=hi))
    axis.set_title(title)
    axis.set_xticks([])
    axis.set_yticks([])
fig.tight_layout()

rng = np.random.default_rng(random_seed)
residuals = []
progress = tqdm(range(n_epochs), desc="ML")
for epoch in progress:
    order = rng.permutation(n_frames)
    costs = []
    for batch in range(n_batches):
        index = jnp.asarray(order[batch * batch_size:(batch + 1) * batch_size])
        active, opt_state, cost = step(
            active, passive, opt_state, amplitudes[index], amplitudes_std, index
        )
        costs.append(cost)
    residuals.append(float(jnp.sqrt(jnp.mean(jnp.stack(costs)))))
    progress.set_postfix(residual=f"{residuals[-1]:.4f}")

    if (epoch + 1) % plot_every == 0:
        obj = active.object
        probe = active.probes[0]
        for artist, image in zip(
            images,
            (jnp.abs(obj), jnp.angle(obj), jnp.abs(probe), jnp.angle(probe)),
        ):
            artist.set_data(image)
            artist.set_clim(*percentile_limits(image))
        fig.suptitle(f"ML epoch {epoch + 1}, residual {residuals[-1]:.4f}")
        fig.canvas.draw_idle()
        plt.pause(1e-3)

scan = eqx.combine(active, passive)
residual = float(jnp.sqrt(px.refine.get_cost(amplitudes, scan, amplitudes_std)))

print(f"final residual: {residual:.4f}")
np.savez_compressed(
    output_path,
    object=np.asarray(scan.object),
    probe=np.asarray(scan.probes),
    shifts=np.asarray(scan.shifts),
    shift_offsets=np.asarray(scan.shift_offsets),
    pixel_size_m=np.asarray(scan.pixel_size_m),
    residual=residual,
    residuals=np.asarray(residuals),
)
print(f"saved: {output_path}")

if show_plot:
    plt.show()
