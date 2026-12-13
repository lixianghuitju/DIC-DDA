"""Placeholder for the LDMIC single-image dataset loader.

The original implementation was not included in the source tree that this
repository was built from.  Replace this file with the real loader to run the
corresponding Cityscapes / nature evaluation modes in ``eval.py``.
"""

_MSG = (
    "StereoImageDataset_one is a placeholder: the original "
    "datasets_city/LDMIC_city_one.py was missing from the provided source. "
    "Please supply the real loader. The KITTI pipeline is unaffected."
)


class StereoImageDataset_one:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(_MSG)
