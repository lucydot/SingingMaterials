"""Changing a value in settings takes effect in the functions that use it, without passing it in."""

import numpy as np
import pytest

from singingmaterials import frequency_mapping, mp_interface, peak_fitting, settings

from conftest import make_dos_dict


def test_octaves_down(monkeypatch):
    monkeypatch.setattr(settings, "OCTAVES_DOWN", 30)
    assert frequency_mapping.phonon_to_audible_octaves(1e12) == pytest.approx(1e12 / 2**30)
    assert frequency_mapping.phonon_to_note(1e12, mapping="octaves")["audible_frequency"] == pytest.approx(1e12 / 2**30)


def test_peak_fitting_defaults(monkeypatch):
    monkeypatch.setattr(settings, "N_PEAKS", 1)
    monkeypatch.setattr(settings, "SMOOTHING", 0.2)
    fit = peak_fitting.fit_dos_peaks(dos_dict=make_dos_dict())["total"]
    assert len(fit["centres"]) == 1
    assert fit["smoothing"] == 0.2


def test_cache_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings, "CACHE_DIR", "elsewhere")
    d = make_dos_dict()
    mp_interface.save_dos_json(d, tmp_path / "elsewhere" / "mp-test_dos.json")
    monkeypatch.setattr(mp_interface, "dos_data_from_mp_id", lambda mp_id: pytest.fail("should read the cache"))
    cached = mp_interface.get_dos_raw_mp("mp-test")
    np.testing.assert_array_equal(cached["projection"]["total"]["densities"], d["projection"]["total"]["densities"])


def test_pitch_range_and_duration(monkeypatch, patch_mp):
    pytest.importorskip("strauss")
    from singingmaterials.strauss_sonifier import StraussSonifier

    monkeypatch.setattr(settings, "PITCH_RANGE", (110.0, 880.0))
    monkeypatch.setattr(settings, "DURATION", 3.0)
    s = StraussSonifier(mp_id="mp-test")
    assert (s.fmin_pitch, s.fmax_pitch, s.duration) == (110.0, 880.0, 3.0)
    s = StraussSonifier(mp_id="mp-test", fmin_pitch=50.0, duration=1.0)  # arguments override settings
    assert (s.fmin_pitch, s.fmax_pitch, s.duration) == (50.0, 880.0, 1.0)


def test_phonopy_mesh_and_bin_width(monkeypatch, tmp_path):
    phonopy = pytest.importorskip("phonopy")
    from singingmaterials import phonopy_interface

    calls = {}

    class FakePhonon:
        primitive = type("P", (), {"symbols": ["Mg", "O"]})()

        def run_mesh(self, mesh, **kw):
            calls["mesh"] = mesh

        def run_projected_dos(self, freq_pitch):
            calls["freq_pitch"] = freq_pitch
            f = np.linspace(-1, 10, 12)
            self.projected_dos = type("D", (), {"frequency_points": f, "projected_dos": np.ones((2, 12))})()

    monkeypatch.setattr(phonopy_interface.phonopy, "load", lambda path: FakePhonon())
    d = phonopy_interface.get_dos_raw_phonopy("x.yaml")
    assert calls == {"mesh": 100.0, "freq_pitch": pytest.approx(0.0299792458)}
    assert d["metadata"]["formula"] == "MgO"

    monkeypatch.setattr(settings, "MESH", (8, 8, 8))
    phonopy_interface.get_dos_raw_phonopy("x.yaml")
    assert calls["mesh"] == (8, 8, 8)
