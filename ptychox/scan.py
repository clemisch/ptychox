import numpy as np
import jax
import jax.numpy as jnp

from dataclasses import dataclass, replace
from functools import partial

from . import physics, prop, utils


# keeps the gradient of the sqrt finite, in units of intensity
EPS = 1e-3


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "object",
        "probes",
        "shifts",
        "shift_offsets",
        "weights",
        "background",
        "kernel",
        "pixel_size_m",
        "wavelength_m",
    ],
    meta_fields=["name"],
)
@dataclass
class Scan:
    """
    Model of a ptychographic scan. Measured data is not part of it.

    object: (V, U), complex
    probes: (n_modes, Y, X), complex, mutually incoherent modes
    shifts: (N, 2), nominal shifts of the object in pixels, see utils.get_obj_crop
    shift_offsets: (N, 2), (refinable) corrections, added to shifts
    weights: (N,), real factor on the amplitude of the probe per frame, i.e.
        intensities scale with its square, or None. Only defined up to a factor
        that is shared with probes.
    background: (Y, X), sqrt of a static background intensity, or None
    kernel: (Y, X), near-field propagator from sample to detector, see
        prop.get_kernel_*. None means far-field.
    pixel_size_m: (2,), in the sample plane

    No validation in __post_init__, it also runs for trees derived from a Scan,
    e.g. a schedule of bools.
    """
    object: jax.Array
    probes: jax.Array
    shifts: jax.Array
    shift_offsets: jax.Array
    weights: jax.Array | None
    background: jax.Array | None
    kernel: jax.Array | None
    pixel_size_m: jax.Array
    wavelength_m: float
    name: str = ""


    def __repr__(self):
        propagation = "farfield" if self.kernel is None else "nearfield"
        return f"Scan[{self.name!r}, {propagation}]"


    @classmethod
    def from_farfield(
        cls, 
        positions_m, 
        probes, 
        wavelength_m, 
        distance_m, 
        detector_pixel_size_m,
        padding=10, 
        name="",
    ):
        """
        Far-field scan with a flat object and no background.

        positions_m: (N, 2), motion of the probe relative to the object, along
            the two array axes
        probes: (n_modes, Y, X) or (Y, X)
        detector_pixel_size_m: scalar or one value per array axis
        padding: margin around the scanned area in pixels, leaves room for the
            refinement of positions
        """
        pixel_size_m = physics.get_farfield_pixel_size(
            np.shape(probes)[-2:], 
            wavelength_m, 
            distance_m, 
            detector_pixel_size_m            
        )
        scan = cls._from_pixel_size(
            positions_m, 
            probes, 
            wavelength_m, 
            pixel_size_m, 
            padding, 
            name
        )

        return scan


    @classmethod
    def from_nearfield(
        cls, 
        positions_m, 
        probes, 
        wavelength_m, 
        distance_m, 
        detector_pixel_size_m,
        focus_distance_m=None, 
        padding=10, 
        name="",
    ):
        """
        Near-field scan with a flat object and no background.

        distance_m: from sample to detector
        focus_distance_m: from focus to sample. The cone beam is described by an
            equivalent parallel beam (Fresnel scaling theorem), so probes do not
            contain the spherical phase of the beam. None means parallel beam.

        See from_farfield for the other arguments.
        """
        magnification = 1.
        if focus_distance_m is not None:
            magnification = (focus_distance_m + distance_m) / focus_distance_m

        pixel_size_m = np.broadcast_to(detector_pixel_size_m, 2) / magnification
        if not np.isclose(*pixel_size_m, rtol=1e-4, atol=0.):
            raise NotImplementedError("near-field needs square detector pixels")

        kernel = prop.get_kernel_angular_spectrum(
            np.shape(probes)[-2:],
            float(pixel_size_m[0]),
            wavelength_m,
            distance_m / magnification,
        )
        scan = cls._from_pixel_size(
            positions_m, 
            probes, 
            wavelength_m, 
            pixel_size_m, 
            padding, 
            name
        )
        scan = replace(scan, kernel=kernel)

        return scan


    @classmethod
    def _from_pixel_size(
        cls, 
        positions_m, 
        probes, 
        wavelength_m, 
        pixel_size_m, 
        padding, 
        name
    ):
        """Far-field scan for a given pixel size in the sample plane."""
        positions_m = np.asarray(positions_m, dtype="float64")
        probes = jnp.asarray(probes, dtype="complex64")
        if probes.ndim == 2:
            probes = probes[None]
        if probes.ndim != 3:
            raise ValueError(f"probes must be 2D or 3D, got shape {probes.shape}")
        if positions_m.ndim != 2 or positions_m.shape[1] != 2:
            raise ValueError(f"positions_m must be (N, 2), got {positions_m.shape}")

        p_shape = np.array(probes.shape[1:])
        positions = positions_m / pixel_size_m
        positions = positions - positions.min(axis=0) + padding
        o_shape = np.ceil(np.ptp(positions, axis=0)).astype(int) + p_shape + 2 * padding

        # positions are upper left corners of the crops, shifts are relative to
        # the centered crop with opposite sign
        shifts = o_shape // 2 - p_shape // 2 - positions

        scan = cls(
            object=jnp.ones(tuple(o_shape.tolist()), dtype="complex64"),
            probes=probes,
            shifts=jnp.asarray(shifts, dtype="float32"),
            shift_offsets=jnp.zeros(shifts.shape, dtype="float32"),
            weights=None,
            background=None,
            kernel=None,
            pixel_size_m=jnp.asarray(pixel_size_m, dtype="float32"),
            wavelength_m=wavelength_m,
            name=name,
        )

        return scan


    def select(self, index):
        """Scan with a subset of the frames, e.g. for minibatches."""
        weights = None if self.weights is None else self.weights[index]
        scan = replace(
            self,
            shifts=self.shifts[index],
            shift_offsets=self.shift_offsets[index],
            weights=weights,
        )

        return scan


    @jax.jit
    def get_forward(self):
        """Predicted amplitudes on the detector, (N, Y, X)."""
        is_nearfield = self.kernel is not None

        def get_field(probe, shift):
            # In the far-field, a shifted exit wave only adds a phase. In the
            # near-field it has to be in the frame of the detector.
            exit = utils.get_exit_wave(self.object, probe, shift, reshift=is_nearfield)
            if is_nearfield:
                field = prop.to_nearfield(exit, self.kernel)
            else:
                field = prop.to_farfield(exit)
            return field

        def get_amplitude(shift, weight):
            fields = jax.vmap(get_field, (0, None))(self.probes, shift)
            intensity = jnp.sum(jnp.square(fields.real) + jnp.square(fields.imag), axis=0)
            if weight is not None:
                intensity *= jnp.square(weight)
            if self.background is not None:
                intensity += jnp.square(self.background)
            amplitude = jnp.sqrt(intensity + EPS)
            return amplitude

        ampls = jax.vmap(get_amplitude)(self.shifts + self.shift_offsets, self.weights)

        return ampls
