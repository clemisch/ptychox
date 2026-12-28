"""Maximum likelihood reconstruction of the cdtools gold-ball data.

A few fixed-probe Difference Map iterations initialize the object. Then object,
probe modes, scan positions, the beam intensity per frame and a static background
are refined jointly with minibatch Adam on the amplitude error, i.e. the (variance-stabilized) Gaussian
approximation of the Poisson likelihood.

This is a standalone ptychox example.  It reads the CXI file directly with
h5py; cdtools and PyTorch are not required.
"""

from dataclasses import replace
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
    "examples/example_data/AuBalls_700ms_30nmStep_3_6SS_filter.cxi"
)

# Reconstruction settings
n_dm_iterations = 10
n_epochs = 60
batch_size = 50
learning_rate = 0.02
n_modes = 3
scan_stride = 1
random_seed = 0
plot_every = 2
show_plot = True
output_path = Path("ml_gold_result.npz")


def percentile_limits(image):
    lo, hi = np.nanpercentile(np.asarray(image), [1, 99])
    if not np.isfinite(lo) or not np.isfinite(hi):
        return 0.0, 1.0
    if hi <= lo:
        delta = max(abs(float(lo)) * 1e-6, 1e-6)
        return lo - delta, hi + delta
    return float(lo), float(hi)


if scan_stride < 1:
    raise ValueError("scan_stride must be at least 1")

with h5py.File(data_path, "r") as cxi:
    detector = cxi["entry_1/instrument_1/detector_1"]
    patterns = detector["data"][()].astype(np.float32)
    n_frames = len(patterns)
    dark = detector["data_dark"][()].mean(axis=0, dtype=np.float32)

    # CXI stores sample translations; ptychox and cdtools use motion of
    # the illumination relative to the sample, hence the minus sign.
    translations = -cxi[
        "entry_1/sample_1/geometry_1/translation"
    ][()].astype(np.float64)

    energy = float(cxi["entry_1/instrument_1/source_1/energy"][()])
    wavelength = 1.9864459e-25 / energy
    distance = float(detector["distance"][()])

    if "basis_vectors" in detector:
        detector_basis = detector["basis_vectors"][()]
        if detector_basis.shape == (2, 3):
            detector_basis = detector_basis.T
    else:
        dx = float(detector["x_pixel_size"][()])
        dy = float(detector["y_pixel_size"][()])
        detector_basis = np.array(
            [[0, -dy, 0], [-dx, 0, 0]], dtype=np.float64
        ).T

# Select every Nth nominal raster coordinate along both scan axes.
selected = np.ones(n_frames, dtype=bool)
for axis in range(2):
    values = np.round(translations[:, axis], decimals=12)
    ranks = np.searchsorted(np.unique(values), values)
    selected &= ranks % scan_stride == 0
patterns = patterns[selected]
translations = translations[selected]

# The dataset has no detector mask.  Treat the mean recorded dark as a
# fixed background estimate and clip negative photon estimates.
intensities = np.maximum(patterns - dark[None] + 1, 0)
amplitudes = np.sqrt(intensities, dtype=np.float32)
probe_shape = amplitudes.shape[-2:]

# Project the translations onto the two detector axes, i.e. the array axes.
detector_pixel_size = np.linalg.norm(detector_basis, axis=0)
positions = translations @ (detector_basis / detector_pixel_size)
pixel_size = px.physics.get_farfield_pixel_size(
    probe_shape, wavelength, distance, detector_pixel_size
)

# cdtools' SHARP-style probe guess, including the 2 micrometre propagation
# and radius-50 support used in gold_ball_ptycho.py.
mean_intensity = np.mean(np.square(amplitudes), axis=0)
probe = px.prop.from_farfield(
    jnp.asarray(np.sqrt(mean_intensity), dtype=jnp.complex64)
)
kernel = px.prop.get_kernel_angular_spectrum(
    probe.shape, float(pixel_size.mean()), wavelength, 2e-6
)
probe = px.prop.to_nearfield(probe, kernel)

yy, xx = np.ogrid[:probe.shape[0], :probe.shape[1]]
radius = np.sqrt(
    (yy - (probe.shape[0] - 1) / 2) ** 2
    + (xx - (probe.shape[1] - 1) / 2) ** 2
)
probe = (probe * jnp.asarray(radius < 50)).astype(jnp.complex64)

# Start with probe * x^i * y^j, orthogonalized and sorted by order i + j.  These
# modes stay localized in both planes, unlike random modes, which scatter over
# the whole detector.
weight = np.abs(np.asarray(probe)) ** 2
y = yy - np.sum(weight * yy) / np.sum(weight)
x = xx - np.sum(weight * xx) / np.sum(weight)
y = y / np.sqrt(np.sum(weight * y ** 2) / np.sum(weight))
x = x / np.sqrt(np.sum(weight * x ** 2) / np.sum(weight))
powers = [(n - i, i) for n in range(n_modes) for i in range(n + 1)][:n_modes]
modes = np.stack([np.asarray(probe) * y ** i * x ** j for i, j in powers])
q, _ = np.linalg.qr(modes.reshape(n_modes, -1).T)
probes = 0.3 * np.linalg.norm(probe) * q.T.reshape(modes.shape)
probes[0] = probe

scan = px.scan.Scan.from_farfield(
    positions, probes, wavelength, distance, detector_pixel_size, name="gold"
)

# Follow the cdtools example's raster-grid-pathology workaround.  As in cdtools,
# this is only an initial guess: the positions are refined below.
rng = np.random.default_rng(random_seed)
jitter = -rng.normal(scale=0.7, size=scan.shifts.shape)
probe_rms = jnp.sqrt(jnp.mean(jnp.abs(probe) ** 2))
scan = replace(
    scan,
    shift_offsets=jnp.asarray(jitter, dtype=jnp.float32),
    weights=jnp.ones(len(jitter), dtype=jnp.float32),
    background=jnp.full(probe_shape, 0.03 * probe_rms, dtype=jnp.float32),
)

amplitudes = jnp.asarray(amplitudes)
n_selected = len(amplitudes)

print(f"frames: {n_selected} of {n_frames}")
print(f"detector/probe shape: {probe_shape}")
print(f"object shape: {scan.object.shape}")
print(f"object pixel size: {pixel_size.mean() * 1e9:.3f} nm")

###############################################################################
# DM INITIALIZATION
###############################################################################

obj = scan.object
shifts = scan.shifts + scan.shift_offsets
psi = px.dm.get_exit_waves(obj, probe, shifts)
for _ in tqdm(range(n_dm_iterations), desc="DM"):
    psi, obj, _ = px.dm.step(
        psi, obj, probe, amplitudes, shifts, update_probe=False
    )
del psi
scan = replace(scan, object=obj)

###############################################################################
# ML
###############################################################################

schedule = px.refine.get_schedule(scan)
schedule.object = True
schedule.probes = True
schedule.shift_offsets = True
schedule.weights = True
schedule.background = True

learning_rates = px.refine.get_learning_rates(scan, learning_rate)
learning_rates = eqx.filter(learning_rates, schedule)
active, passive = eqx.partition(scan, schedule)

# Relative learning rate, lowered towards the end to average out minibatch noise.
# The last incomplete batch of an epoch is dropped.
batch_size = min(batch_size, n_selected)
n_batches = n_selected // batch_size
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
def step(active, passive, opt_state, ampls, index):
    def get_cost(active):
        scan = eqx.combine(active, passive)
        cost = px.refine.get_cost(ampls, scan.select(index))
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
    (jnp.abs(obj), jnp.angle(obj), jnp.abs(probe), jnp.angle(probe)),
    ("|object|", "arg(object)", "|probe| (mode 1)", "arg(probe) (mode 1)"),
    ("gray", "twilight", "gray", "twilight"),
):
    lo, hi = percentile_limits(image)
    artist = axis.imshow(image, cmap=cmap, vmin=lo, vmax=hi)
    images.append(artist)
    axis.set_title(title)
    axis.set_xticks([])
    axis.set_yticks([])
fig.tight_layout()

residuals = []
progress = tqdm(range(n_epochs), desc="ML")
for epoch in progress:
    order = rng.permutation(n_selected)
    costs = []
    for batch in range(n_batches):
        index = jnp.asarray(order[batch * batch_size:(batch + 1) * batch_size])
        active, opt_state, cost = step(
            active, passive, opt_state, amplitudes[index], index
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

# Modes are only defined up to a unitary mixing, make them orthogonal and sort
# them by power.
_, s, vh = np.linalg.svd(
    np.asarray(scan.probes).reshape(n_modes, -1), full_matrices=False
)
probes = (s[:, None] * vh).reshape(scan.probes.shape)
scan = replace(scan, probes=jnp.asarray(probes))

# A common factor of weights and probes is arbitrary, set the RMS weight to one.
weight_rms = jnp.sqrt(jnp.mean(jnp.square(scan.weights)))
scan = replace(
    scan,
    weights=scan.weights / weight_rms,
    probes=scan.probes * weight_rms,
)

# same definition as in dm_gold.py, evaluated in batches to limit memory
error = 0.0
norm = 0.0
for start in range(0, n_selected, batch_size):
    index = jnp.arange(start, min(start + batch_size, n_selected))
    batch_norm = float(jnp.sum(jnp.square(amplitudes[index])))
    cost = px.refine.get_cost(amplitudes[index], scan.select(index))
    error += float(cost) * batch_norm
    norm += batch_norm
residual = np.sqrt(error / norm)

print(f"final residual: {residual:.4f}")
print(f"mode power fractions: {np.round(s ** 2 / np.sum(s ** 2), 3)}")
np.savez_compressed(
    output_path,
    object=np.asarray(scan.object),
    probe=np.asarray(scan.probes),
    shifts=np.asarray(scan.shifts),
    shift_offsets=np.asarray(scan.shift_offsets),
    weights=np.asarray(scan.weights),
    background=np.square(np.asarray(scan.background)),
    pixel_size_m=np.asarray(scan.pixel_size_m),
    dark=dark,
    residual=residual,
    residuals=np.asarray(residuals),
)
print(f"saved: {output_path}")

# Position corrections in pixels.  Shifts have the opposite sign of positions and
# a global offset is arbitrary.
nominal = -np.asarray(scan.shifts)
nominal = nominal - nominal.mean(axis=0)
delta = -np.asarray(scan.shift_offsets)
delta = delta - delta.mean(axis=0)

fig, ax = plt.subplots(1, 1, figsize=(8, 6))
ax.scatter(*nominal.T, marker="x")
ax.scatter(*(nominal + delta).T, marker="+")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(np.square(np.asarray(scan.weights)))
ax.set_xlabel("frame")
ax.set_ylabel("relative beam intensity")
fig.tight_layout()

if show_plot:
    plt.show()
