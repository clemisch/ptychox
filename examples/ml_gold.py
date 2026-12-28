"""Maximum likelihood reconstruction of the cdtools gold-ball data.

A few fixed-probe Difference Map iterations initialize the object. Then object,
probe modes, scan positions and a static background are refined jointly with
minibatch Adam on the amplitude error, i.e. the (variance-stabilized) Gaussian
approximation of the Poisson likelihood.

This is a standalone ptychox example.  It reads the CXI file directly with
h5py; cdtools and PyTorch are not required.
"""

from pathlib import Path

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
intensities = np.maximum(patterns - dark[None], 0)
amplitudes = np.sqrt(intensities, dtype=np.float32)
probe_shape = amplitudes.shape[-2:]

# This reproduces cdtools.initializers.exit_wave_geometry.
detector_extent_basis = detector_basis * np.asarray(
    probe_shape, dtype=np.float64
)
object_basis = (
    np.linalg.pinv(detector_extent_basis).T * wavelength * distance
)
positions = translations @ np.linalg.pinv(object_basis).T

# leaves some room for the position refinement
padding = 10
position_min = positions.min(axis=0) - padding
position_range = positions.max(axis=0) - positions.min(axis=0)
object_shape = (
    np.ceil(position_range).astype(np.int32)
    + np.asarray(probe_shape, dtype=np.int32)
    + 2 * padding
)

# cdtools addresses crops by their upper-left corner.  ptychox addresses
# them as offsets from the centered crop, with opposite sign.
crop_starts = positions - position_min
centered_start = object_shape // 2 - np.asarray(probe_shape) // 2
shifts = centered_start[None] - crop_starts

# Follow the cdtools example's raster-grid-pathology workaround.  As in cdtools,
# this is only an initial guess: the positions are refined below.
rng = np.random.default_rng(random_seed)
shifts = shifts.astype(np.float32)
shifts -= rng.normal(scale=0.7, size=shifts.shape).astype(np.float32)

pixel_sizes = np.linalg.norm(object_basis, axis=0)

# cdtools' SHARP-style probe guess, including the 2 micrometre propagation
# and radius-50 support used in gold_ball_ptycho.py.
mean_intensity = np.mean(np.square(amplitudes), axis=0)
probe = px.prop.from_farfield(
    jnp.asarray(np.sqrt(mean_intensity), dtype=jnp.complex64)
)
kernel = px.prop.get_kernel_angular_spectrum(
    probe.shape, float(pixel_sizes.mean()), wavelength, 2e-6
)
probe = px.prop.to_nearfield(probe, kernel)

yy, xx = np.ogrid[:probe.shape[0], :probe.shape[1]]
radius = np.sqrt(
    (yy - (probe.shape[0] - 1) / 2) ** 2
    + (xx - (probe.shape[1] - 1) / 2) ** 2
)
probe = (probe * jnp.asarray(radius < 50)).astype(jnp.complex64)

object_shape = tuple(int(n) for n in object_shape)
obj = jnp.ones(object_shape, dtype=jnp.complex64)
amplitudes = jnp.asarray(amplitudes)
shifts = jnp.asarray(shifts)
n_selected = len(amplitudes)

print(f"frames: {n_selected} of {n_frames}")
print(f"detector/probe shape: {probe_shape}")
print(f"object shape: {object_shape}")
print(f"object pixel size: {pixel_sizes.mean() * 1e9:.3f} nm")

###############################################################################
# DM INITIALIZATION
###############################################################################

psi = px.dm.get_exit_waves(obj, probe, shifts)
for _ in tqdm(range(n_dm_iterations), desc="DM"):
    psi, obj, _ = px.dm.step(
        psi, obj, probe, amplitudes, shifts, update_probe=False
    )
del psi

###############################################################################
# ML
###############################################################################

# Start the additional modes as x * probe and y * probe.  They stay localized
# in both planes, unlike random modes, which scatter over the whole detector.
weight = np.abs(np.asarray(probe)) ** 2
modes = [probe]
for coord in (yy, xx):
    coord = coord - np.sum(weight * coord) / np.sum(weight)
    coord = coord / np.sqrt(np.sum(weight * coord ** 2) / np.sum(weight))
    modes.append(0.3 * probe * coord)
if not 1 <= n_modes <= len(modes):
    raise ValueError(f"n_modes must be between 1 and {len(modes)}")
probes = jnp.stack(modes[:n_modes])

# Normalize the probe, such that all parameters are of order one and a single
# learning rate works for object, probe and positions (in pixels).
probe_scale = float(jnp.sqrt(jnp.mean(jnp.abs(probe) ** 2)))
probes = probes / probe_scale

params = {
    "obj": jnp.stack([obj.real, obj.imag]),
    "probes": jnp.stack([probes.real, probes.imag]),
    "shifts": shifts,
    # sqrt of background intensity, in units of `probe_scale`
    "background": jnp.full(probe_shape, 0.03, dtype=jnp.float32),
}


@jax.jit
def get_cost(params, index):
    obj = params["obj"][0] + 1j * params["obj"][1]
    probes = probe_scale * (params["probes"][0] + 1j * params["probes"][1])
    background = jnp.square(probe_scale * params["background"])

    def get_cost_shot(amplitude, shift):
        exits = jax.vmap(px.utils.get_exit_wave, (None, 0, None))(
            obj, probes, shift
        )
        fwds = jax.vmap(px.prop.to_farfield)(exits)
        intensity = jnp.sum(fwds.real ** 2 + fwds.imag ** 2, axis=0)
        # small offset keeps the gradient of the sqrt finite
        predicted = jnp.sqrt(intensity + background + 1e-3)
        cost = jnp.sum(jnp.square(predicted - amplitude))
        return cost

    costs = jax.vmap(get_cost_shot)(amplitudes[index], params["shifts"][index])
    cost = jnp.sum(costs) / jnp.sum(jnp.square(amplitudes[index]))

    return cost


# Lower the learning rate towards the end to average out minibatch noise.
# The last incomplete batch of an epoch is dropped.
batch_size = min(batch_size, n_selected)
n_batches = n_selected // batch_size
schedule = optax.piecewise_constant_schedule(
    learning_rate,
    {
        int(0.5 * n_epochs) * n_batches: 0.3,
        int(0.8 * n_epochs) * n_batches: 1 / 3,
    },
)
optimizer = optax.adam(schedule)
opt_state = optimizer.init(params)


@jax.jit
def step(params, opt_state, index):
    cost, grads = jax.value_and_grad(get_cost)(params, index)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)

    return params, opt_state, cost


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
        params, opt_state, cost = step(params, opt_state, index)
        costs.append(cost)
    residuals.append(float(jnp.sqrt(jnp.mean(jnp.stack(costs)))))
    progress.set_postfix(residual=f"{residuals[-1]:.4f}")

    if (epoch + 1) % plot_every == 0:
        obj = params["obj"][0] + 1j * params["obj"][1]
        probe = probe_scale * (params["probes"][0, 0] + 1j * params["probes"][1, 0])
        for artist, image in zip(
            images,
            (jnp.abs(obj), jnp.angle(obj), jnp.abs(probe), jnp.angle(probe)),
        ):
            artist.set_data(image)
            artist.set_clim(*percentile_limits(image))
        fig.suptitle(f"ML epoch {epoch + 1}, residual {residuals[-1]:.4f}")
        fig.canvas.draw_idle()
        plt.pause(1e-3)

obj = np.asarray(params["obj"][0] + 1j * params["obj"][1])
probes = probe_scale * np.asarray(params["probes"][0] + 1j * params["probes"][1])

# Modes are only defined up to a unitary mixing, make them orthogonal and sort
# them by power.
_, s, vh = np.linalg.svd(probes.reshape(n_modes, -1), full_matrices=False)
probes = (s[:, None] * vh).reshape(probes.shape)

# same definition as in dm_gold.py, evaluated in batches to limit memory
error = 0.0
norm = 0.0
for start in range(0, n_selected, batch_size):
    index = jnp.arange(start, min(start + batch_size, n_selected))
    batch_norm = float(jnp.sum(jnp.square(amplitudes[index])))
    error += float(get_cost(params, index)) * batch_norm
    norm += batch_norm
residual = np.sqrt(error / norm)

print(f"final residual: {residual:.4f}")
print(f"mode power fractions: {np.round(s ** 2 / np.sum(s ** 2), 3)}")
np.savez_compressed(
    output_path,
    object=obj,
    probe=probes,
    shifts=np.asarray(params["shifts"]),
    background=np.square(probe_scale * np.asarray(params["background"])),
    object_basis=object_basis,
    dark=dark,
    residual=residual,
    residuals=np.asarray(residuals),
)
print(f"saved: {output_path}")

if show_plot:
    plt.show()




nominal = positions - positions.mean(axis=0)
refined = -np.asarray(params["shifts"])
refined = refined - refined.mean(axis=0)
delta = refined - nominal

fig, ax = plt.subplots(1, 2, figsize=(13, 6))
q = ax[0].quiver(
    nominal[:, 1], nominal[:, 0], delta[:, 1], delta[:, 0],
    np.linalg.norm(delta, axis=1),
    angles="xy", scale_units="xy", scale=1., cmap="viridis",
)
fig.colorbar(q, ax=ax[0], label="|correction| [px]")
ax[0].set_aspect("equal")
ax[0].invert_yaxis()
ax[0].set_title("refined - nominal (arrows 2x)")
ax[1].plot(delta[:, 0], label="y")
ax[1].plot(delta[:, 1], label="x")
ax[1].set_xlabel("frame")
ax[1].set_ylabel("correction [px]")
ax[1].legend()
fig.tight_layout()
