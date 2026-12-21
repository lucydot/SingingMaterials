import pytest

from singingmaterials import info_cli


def test_info_prints_total_and_sites(patch_mp, capsys):
    info_cli.main(["mp-test", "--pitch-mapping", "octaves"])
    out = capsys.readouterr().out
    assert "mp-test (athermal), notes 35 octaves down" in out
    for label in ("total", "A_1", "B_1"):
        assert f"\n{label}\n" in out
    # site A_1 is a Gaussian centred on 5 THz: 5e12 / 2**35 = 145.5 Hz, nearest note D3
    assert "Band centre    5.000 THz ->   145.5 Hz D3" in out
    assert "  Integrated  " in out


def test_info_by_element_at_temperature(patch_mp, capsys):
    info_cli.main(["mp-test", "--by", "element", "--temp", "300", "--pitch-mapping", "octaves", "--octaves-down", "34"])
    out = capsys.readouterr().out
    assert "mp-test (300 K), notes 34 octaves down" in out
    assert "\nA\n" in out and "\nB\n" in out
    assert "A_1" not in out


def test_info_peaks(patch_mp, capsys):
    info_cli.main(["mp-test", "--peaks"])
    assert "Peak 1: Center =" in capsys.readouterr().out


def test_info_rejects_zero_kelvin(patch_mp):
    with pytest.raises(SystemExit):
        info_cli.main(["mp-test", "--temp", "0"])


def test_info_default_mapping_matches_the_strauss_sonifier(patch_mp, capsys):
    from singingmaterials import dos_stats, frequency_mapping

    info_cli.main(["mp-test"])
    out = capsys.readouterr().out
    assert "notes by loglog mapping of 1.00-20.00 THz onto 98-587 Hz" in out
    d = dos_stats.dos_stats_analysis(mp_id="mp-test")
    f = d["projection"]["A_1"]["stats"]["athermal"]["band_centre"]
    expected = frequency_mapping.to_audible(f, "loglog", dos_stats.frequency_range(d))
    assert f"{expected:7.1f} Hz" in out


def test_info_fixed_phonon_range(patch_mp, capsys):
    info_cli.main(["mp-test", "--fmin-phonon", "2", "--fmax-phonon", "40"])
    assert "loglog mapping of 2.00-40.00 THz onto 98-587 Hz" in capsys.readouterr().out


def test_info_phonon_range_in_hz_is_an_error(patch_mp, capsys):
    with pytest.raises(SystemExit):
        info_cli.main(["mp-test", "--fmax-phonon", "4e13"])
    assert "looks like Hz" in capsys.readouterr().err
