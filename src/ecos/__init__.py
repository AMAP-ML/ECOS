from ecos.entropy_flux import CALIBRATIONS, FLUX_VARIANTS, calibrate_target

__version__ = "1.0.0"

METHODS = ("opsd", "exopsd", "ecos")

__all__ = ["CALIBRATIONS", "FLUX_VARIANTS", "METHODS", "calibrate_target", "__version__"]
