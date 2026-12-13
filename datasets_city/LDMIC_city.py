"""Placeholder for the LDMIC Cityscapes dataset loader.

The original implementation was not included in the source tree that this
repository was built from.  Replace this file with the real loader to enable
``--data_type 2`` (LDMIC Cityscapes) training/evaluation.
"""

_MSG = (
    "StereoImageDataset is a placeholder: the original datasets_city/LDMIC_city.py "
    "was missing from the provided source. Please supply the real loader to run "
    "LDMIC Cityscapes experiments (--data_type 2). The KITTI pipeline is unaffected."
)


class StereoImageDataset:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(_MSG)
