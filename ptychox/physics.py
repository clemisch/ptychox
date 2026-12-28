import numpy as np

def energy_to_wavelen(energy):
    """ [keV] to [m] """
    h = 4.1357e-15   # [eVs]
    c = 299792458    # [m/s]

    return h * c / (energy * 1e3)


def get_farfield_pixel_size(dim, wavelength_m, distance_m, detector_pixel_size_m):
    """ Pixel size in the sample plane for `dim` detector pixels, in [m] """
    return wavelength_m * distance_m / (np.asarray(dim) * detector_pixel_size_m)
