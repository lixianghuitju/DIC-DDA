"""Placeholder package for Cityscapes / LDMIC dataset loaders.

NOTE
----
The original source tree referenced ``datasets_city`` but the implementation
files were not present in the provided code.  The three modules in this
package exist only so that ``train.py`` / ``eval.py`` can be imported without
errors.  Instantiating any of the dataset classes raises ``NotImplementedError``
with instructions.

If you need the Cityscapes experiments, drop the real ``PairCityscape.py``,
``LDMIC_city.py`` and ``LDMIC_city_one.py`` into this folder, replacing the
placeholders.  The KITTI pipeline (``--data_type 0`` / ``3``) does not use this
package and works out of the box.
"""
