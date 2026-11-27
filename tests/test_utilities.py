import numpy as np
import pytest

from singingmaterials import utilities


def test_process_imaginary_removes_non_positive():
    result = utilities.process_imaginary([-2.0, -1.0, 0.0, 1.0, 2.0])
    np.testing.assert_array_equal(result, [1.0, 2.0])


def test_process_imaginary_dos_keeps_densities_aligned():
    raw_frequencies = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    densities = np.array([10, 20, 30, 40, 50, 60])
    frequencies = utilities.process_imaginary(raw_frequencies)
    cleaned = utilities.process_imaginary_dos(densities, raw_frequencies)
    np.testing.assert_array_equal(frequencies, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(cleaned, [40, 50, 60])


def test_reduced_formula():
    assert utilities.reduced_formula(["Ca", "Ca", "C", "C"] + ["O"] * 6) == "CaCO3"
    assert utilities.reduced_formula(["Mg", "O"]) == "MgO"
    assert utilities.reduced_formula(["Al"] * 2 + ["O"] * 3) == "Al2O3"


def test_thz_to_hz():
    assert utilities.thz_to_hz(None) is None
    assert utilities.thz_to_hz(40) == 40e12
    with pytest.raises(ValueError, match="looks like Hz"):
        utilities.thz_to_hz(4e13, "fmax_phonon")
