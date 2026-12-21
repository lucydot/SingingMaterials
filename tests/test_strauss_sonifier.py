import numpy as np
import pytest

pytest.importorskip("strauss")

from singingmaterials.strauss_sonifier import StraussSonifier

from conftest import THZ


@pytest.fixture
def sonifier(patch_mp):
    return StraussSonifier(mp_id="mp-test", temperatures=[300], duration=1.0)


def test_phonon_range_taken_from_data(sonifier):
    # the data starts at 0.1 THz, raised to settings.MIN_PHONON_FREQUENCY (1 THz)
    assert sonifier.fmin_phonon == pytest.approx(1 * THZ)
    assert sonifier.fmax_phonon == pytest.approx(20 * THZ)
    assert sonifier.to_audible(0.5 * THZ) == pytest.approx(sonifier.fmin_pitch)  # below it: the bottom note


def test_min_phonon_frequency_setting(patch_mp, monkeypatch):
    from singingmaterials import settings

    monkeypatch.setattr(settings, "MIN_PHONON_FREQUENCY", 0.0)
    assert StraussSonifier(mp_id="mp-test", duration=1.0).fmin_phonon == pytest.approx(0.1 * THZ)
    monkeypatch.setattr(settings, "MIN_PHONON_FREQUENCY", 2.0)
    assert StraussSonifier(mp_id="mp-test", duration=1.0).fmin_phonon == pytest.approx(2 * THZ)


def test_user_phonon_range_overrides_data(patch_mp):
    s = StraussSonifier(mp_id="mp-test", duration=1.0, fmin_phonon=1e12, fmax_phonon=3e13)
    assert (s.fmin_phonon, s.fmax_phonon) == (1e12, 3e13)


@pytest.mark.parametrize("mapping", ["linearscaling", "log", "loglog"])
def test_range_mappings_fill_and_stay_inside_the_pitch_range(patch_mp, mapping):
    s = StraussSonifier(mp_id="mp-test", duration=1.0, pitch_mapping=mapping)
    assert isinstance(s.to_audible(s.fmax_phonon), float)
    assert s.to_audible(s.fmin_phonon) == pytest.approx(s.fmin_pitch)
    assert s.to_audible(s.fmax_phonon) == pytest.approx(s.fmax_pitch)
    # outside the phonon range is clipped to it, so the note stays audible
    assert s.to_audible(100 * THZ) == pytest.approx(s.fmax_pitch)


def test_default_mapping_is_loglog(sonifier):
    assert sonifier.pitch_mapping == "loglog"
    # loglog: equal ratios give equal intervals
    a, b, c = sonifier.to_audible(np.array([1, 2, 4]) * THZ)
    assert b / a == pytest.approx(c / b)


def test_octaves_warns_when_notes_leave_the_audible_range(patch_mp):
    # 1-20 THz, 40 octaves down, is 0.9-18 Hz: below the audible range (20 Hz-5 kHz)
    with pytest.warns(UserWarning, match="outside the audible range"):
        s = StraussSonifier(mp_id="mp-test", duration=1.0, pitch_mapping="octaves", octaves_down=40)
    assert s.to_audible(1e12) == pytest.approx(1e12 / 2**40)  # notes are not moved


def test_octaves_inside_the_audible_range_gives_no_warning(patch_mp, recwarn):
    # 1-20 THz, 35 octaves down, is 29-582 Hz
    StraussSonifier(mp_id="mp-test", duration=1.0, pitch_mapping="octaves", octaves_down=35)
    assert not [w for w in recwarn if "audible range" in str(w.message)]


def test_unknown_pitch_mapping_raises(patch_mp):
    with pytest.raises(ValueError, match="pitch_mapping"):
        StraussSonifier(mp_id="mp-test", pitch_mapping="cubic")


def dominant_frequency(soni):
    x = soni.out_channels["0"].values
    x = x[len(x) // 4: len(x) // 2]
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return np.fft.rfftfreq(len(x), 1 / soni.samprate)[np.argmax(spectrum)]


@pytest.mark.parametrize("mapping", ["linearscaling", "loglog"])
def test_synth_plays_the_mapped_frequency(patch_mp, mapping):
    s = StraussSonifier(mp_id="mp-test", duration=2.0, pitch_mapping=mapping)
    soni = s.sonify_site_synth("A_1")
    soni.render()
    expected = s.to_audible(s.get_site_stats("A_1")["band_centre"])
    assert dominant_frequency(soni) == pytest.approx(expected, abs=1.5)  # FFT bins are ~1 Hz wide


@pytest.mark.parametrize("mapping", ["linearscaling", "log", "loglog", "octaves"])
def test_spectrum_resampling_keeps_the_peak_and_the_power(patch_mp, mapping):
    s = StraussSonifier(mp_id="mp-test", duration=1.0, pitch_mapping=mapping, octaves_down=36)
    f = s.dos_dict["projection"]["A_1"]["frequencies"]
    dos = s.dos_dict["projection"]["A_1"]["densities"]  # a Gaussian centred on 5 THz
    spectrum, (lo, hi) = s.resample_spectrum(f, dos)
    f_audio = np.linspace(lo, hi, spectrum.size)
    assert f_audio[np.argmax(spectrum)] == pytest.approx(s.to_audible(5 * THZ), rel=0.01)
    assert np.trapezoid(spectrum, f_audio) == pytest.approx(np.trapezoid(dos, f), rel=0.01)


def test_nearest_sample():
    note, shift = StraussSonifier.nearest_sample(100.0, ["G2", "G#2", "A2", "sustain"])
    assert note == "G2"
    assert shift == pytest.approx(12 * np.log2(100.0 / 97.99886))


def test_get_site_stats_errors(sonifier):
    with pytest.raises(ValueError, match="not found"):
        sonifier.get_site_stats("Zz_9")
    with pytest.raises(ValueError):
        sonifier.get_site_stats("A_1", temperature=1000)


def test_single_site_default_output_path(sonifier, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sonifier.sonify_single_site("A_1", mode="spectral")
    assert [p.name for p in (tmp_path / "audio").glob("*.wav")] == ["phonon_mp-test_A_1_spectral_athermal_1s.wav"]
    assert not list(tmp_path.glob("*.wav"))


@pytest.mark.parametrize("args, name", [
    (("A_1", "synth", 300, True, "volume"), "phonon_mp-test_A_1_synth_lfo-volume_300K_1s.wav"),
    # the LFO only changes the sound in synth mode, and the mapping only in spectral mode
    (("A_1", "spectral", None, True, "pitch"), "phonon_mp-test_A_1_spectral_athermal_1s.wav"),
    (("A_1", "sampler", None, False, "pitch", "log"), "phonon_mp-test_A_1_sampler_athermal_1s.wav"),
    (("A_1", "spectral", None, False, "pitch", "log"), "phonon_mp-test_A_1_spectral_log_athermal_1s.wav"),
    ((["A_1", "B_1"], "synth", 300.0), "phonon_mp-test_A_1+B_1_synth_300K_1s.wav"),
])
def test_default_output_path_names(sonifier, tmp_path, monkeypatch, args, name):
    monkeypatch.chdir(tmp_path)
    assert sonifier.default_output_path(*args).name == name


def test_default_output_path_includes_duration(patch_mp, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    names = {StraussSonifier(mp_id="mp-test", duration=d).default_output_path("A_1").name for d in (5, 7.5, 10)}
    assert names == {f"phonon_mp-test_A_1_spectral_athermal_{d}s.wav" for d in ("5", "7.5", "10")}


@pytest.mark.parametrize("mode", ["spectral", "synth"])
def test_single_site_explicit_output(sonifier, tmp_path, mode):
    out = tmp_path / f"{mode}.wav"
    sonifier.sonify_single_site("B_1", temperature=300, mode=mode, output_path=str(out))
    assert out.stat().st_size > 0


def test_multi_site_synth_with_lfo(sonifier, tmp_path):
    out = tmp_path / "multi.wav"
    sonifier.sonify_multi_site([{"site": "A_1"}, {"site": "B_1"}], mode="synth", use_lfo=True,
                               lfo_target="volume", output_path=str(out))
    assert out.stat().st_size > 0


def test_all_sites_excludes_total(sonifier, tmp_path, monkeypatch):
    sonified = []
    monkeypatch.setattr(sonifier, "sonify_multi_site",
                        lambda site_configs, **kwargs: sonified.extend(c["site"] for c in site_configs))
    sonifier.sonify_all_sites()
    assert sonified == ["A_1", "B_1"]


def test_sampler_missing_samples_raises(sonifier, tmp_path):
    with pytest.raises(FileNotFoundError, match="Samples not found"):
        sonifier.sonify_site_sampler("A_1", sample_path=tmp_path / "missing")


def test_samples_read_from_settings(sonifier, tmp_path, monkeypatch):
    from singingmaterials import settings

    monkeypatch.setattr(settings, "SAMPLES_DIR", str(tmp_path / "from_settings"))
    with pytest.raises(FileNotFoundError, match="from_settings"):
        sonifier.sonify_site_sampler("A_1")


def test_samples_unset_raises(sonifier, monkeypatch):
    from singingmaterials import settings

    monkeypatch.setattr(settings, "SAMPLES_DIR", None)
    with pytest.raises(FileNotFoundError, match="SAMPLES_DIR"):
        sonifier.sonify_site_sampler("A_1")


def test_sonifier_exported_from_package():
    import singingmaterials
    assert singingmaterials.StraussSonifier is StraussSonifier


def test_unknown_mode_raises(sonifier):
    with pytest.raises(AssertionError, match="mode not recognised"):
        sonifier.sonify_single_site("A_1", mode="kazoo")
