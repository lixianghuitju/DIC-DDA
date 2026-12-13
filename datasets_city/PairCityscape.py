"""Placeholder for the Cityscapes stereo dataset loader.

The original implementation was not included in the source tree that this
repository was built from.  Replace this file with the real loader to enable
``--data_type 1`` (Cityscapes) training/evaluation.
"""

_MSG = (
    "PairCityscape is a placeholder: the original datasets_city/PairCityscape.py "
    "was missing from the provided source. Please supply the real loader to run "
    "Cityscapes experiments (--data_type 1). The KITTI pipeline is unaffected."
)


class PairCityscape:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(_MSG)
