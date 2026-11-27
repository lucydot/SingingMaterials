import argparse
import base64
import json
import re
from urllib.parse import unquote

import numpy as np
import pytest

from singingmaterials import frequency_mapping, mp_interface, strudel_sonifier

from conftest import THZ, make_dos_dict


@pytest.fixture
def fake_mp(monkeypatch):
    """Read the synthetic two-site DOS instead of the Materials Project."""

    def get_dos_raw_mp(mp_id):
        d = make_dos_dict(mp_id)
        d["metadata"]["formula"] = "AB2"
        return d

    monkeypatch.setattr(mp_interface, "get_dos_raw_mp", get_dos_raw_mp)


@pytest.fixture
def no_browser(monkeypatch):
    opened = []
    monkeypatch.setattr(strudel_sonifier.webbrowser, "open", opened.append)
    return opened


def test_names():
    assert strudel_sonifier.temp_tag(None) == "athermal"
    assert strudel_sonifier.temp_tag(300) == "300K"
    assert strudel_sonifier.export_name("mp-3953", "CaCO3", 300) == "CaCO3_mp3953_300K"
    assert strudel_sonifier.export_name("mp-66", "C", None) == "C_mp66_athermal"


def test_settings_for_material_keeps_only_its_labels():
    assert strudel_sonifier.settings_for_material({"Ca": 6, "Mg": 3}, ["total", "Ca", "O"]) == {"Ca": 6}
    assert strudel_sonifier.settings_for_material(9, ["total"]) == 9


def test_octaves_down_comes_from_settings(monkeypatch):
    fits = {"total": {"centres": np.array([1 * THZ]), "fwhms": np.array([0.1 * THZ]), "dos": np.array([1.0])}}
    assert strudel_sonifier.peaks_to_json(fits)["total"]["freq"] == [29]  # 35 octaves down
    monkeypatch.setattr(strudel_sonifier.settings, "OCTAVES_DOWN", 34)
    assert strudel_sonifier.peaks_to_json(fits)["total"]["freq"] == [58]


def test_peaks_to_json_scales_and_rounds():
    fits = {
        "total": {
            "centres": np.array([1 * THZ, 2 * THZ]),
            "fwhms": np.array([0.5 * THZ, 0.25 * THZ]),
            "dos": np.array([0.2, 0.8]),
        }
    }
    out = strudel_sonifier.peaks_to_json(fits, octaves_down=35)["total"]
    assert out["freq"] == [round(1e12 / 2**35), round(2e12 / 2**35)] == [29, 58]
    assert out["width"] == [round(0.5e12 / 2**35), round(0.25e12 / 2**35)]
    assert out["D"] == [0.25, 1.0]
    assert all(isinstance(x, int) for x in out["freq"] + out["width"])


def test_strudel_block_quotes_labels_that_are_not_names(tmp_path):
    path = tmp_path / "peaks.json"
    path.write_text(json.dumps({"total": {"freq": [1], "width": [2], "D": [1.0]},
                                "Fe2+": {"freq": [3], "width": [4], "D": [0.5]}}))
    block = strudel_sonifier.strudel_block([{"mp_id": "mp-1", "formula": "Fe", "files": {None: path}}])
    assert block.startswith("const Fe_mp1_athermal = {")
    assert "  total: {" in block
    assert "  'Fe2+': {" in block
    assert "    freq: [3]," in block
    assert '"' not in block  # Strudel would read double-quoted strings as mini-notation


def test_strudel_url_round_trips():
    code = "const x = { é: 1 }\n"
    url = strudel_sonifier.strudel_url(code)
    assert url.startswith("https://strudel.cc/#")
    assert base64.b64decode(unquote(url.split("#", 1)[1])).decode("utf-8") == code


def test_parse_temp():
    assert strudel_sonifier.parse_temp("athermal") is None
    assert strudel_sonifier.parse_temp("300") == 300
    with pytest.raises(argparse.ArgumentTypeError):
        strudel_sonifier.parse_temp("0")


def test_parse_setting():
    assert strudel_sonifier.parse_setting(None, int) is None
    assert strudel_sonifier.parse_setting(["6"], int) == 6
    assert strudel_sonifier.parse_setting(["Ca=6", "C=4"], int) == {"Ca": 6, "C": 4}
    with pytest.raises(SystemExit):
        strudel_sonifier.parse_setting(["Ca=x"], int)


def test_fit_material_writes_one_file_per_temperature(tmp_path, fake_mp):
    m = strudel_sonifier.fit_material("mp-test", [None, 300], n_peaks=2, smoothing=0.3, min_frequency=0.0,
                             out_dir=tmp_path)
    assert m["formula"] == "AB2"
    assert sorted(p.name for p in (tmp_path / "data").iterdir()) == [
        "AB2_mptest_300K.json", "AB2_mptest_athermal.json"]
    peaks = json.loads(m["files"][None].read_text())
    assert sorted(peaks) == ["A", "B", "total"]  # total and each element
    for v in peaks.values():
        assert len(v["freq"]) == len(v["width"]) == len(v["D"])
        assert max(v["D"]) == 1.0
    assert not (tmp_path / "plots").exists()


def test_main_writes_strudel_file_and_opens_link(tmp_path, fake_mp, no_browser):
    strudel_sonifier.main(["mp-test", "--n-peaks", "2", "--out-dir", str(tmp_path), "--png"])
    text = (tmp_path / "strudel.js").read_text()
    url = re.search(r"https://strudel\.cc/#\S+", text).group(0)
    assert no_browser == [url]
    assert "const AB2_mptest_athermal = {" in text
    assert (tmp_path / "plots" / "AB2_mptest_athermal.png").is_file()


def test_sonify_js_is_packaged():
    js = strudel_sonifier.sonify_js_path().read_text()
    for method in ("arp", "chord", "pluck", "spectrum"):
        assert f"function {method}(p)" in js


def test_export_name_drops_characters_not_allowed_in_js():
    assert strudel_sonifier.export_name("mp-149-2018.01", "Si", None) == "Si_mp149201801_athermal"


def test_load_dos_needs_exactly_one_source():
    with pytest.raises(ValueError):
        strudel_sonifier.load_dos()
    with pytest.raises(ValueError):
        strudel_sonifier.load_dos("mp-1", dos_dict={"metadata": {"formula": "X"}})
    with pytest.raises(ValueError, match="formula"):
        strudel_sonifier.load_dos(dos_dict={"metadata": {}})


def test_fit_material_from_dos_dict(tmp_path):
    d = make_dos_dict("mp-test")
    d["metadata"]["formula"] = "AB2"
    m = strudel_sonifier.fit_material(dos_dict=d, n_peaks=2, out_dir=tmp_path)
    assert m["files"][None] == tmp_path / "data" / "AB2_mptest_athermal.json"
    assert m["files"][None].is_file()


def test_main_reads_phonopy_files(tmp_path, monkeypatch, no_browser):
    pytest.importorskip("phonopy")
    from singingmaterials import phonopy_interface

    yaml = tmp_path / "phonopy_params.yaml"
    yaml.write_text("")
    d = make_dos_dict(None)
    d["metadata"]["formula"] = "AB2"
    monkeypatch.setattr(phonopy_interface, "get_dos_raw_phonopy", lambda path: d if path == str(yaml) else None)
    strudel_sonifier.main([str(yaml), "--n-peaks", "2", "--out-dir", str(tmp_path)])
    assert (tmp_path / "data" / "AB2_phonopy_params_athermal.json").is_file()
    assert "const AB2_phonopy_params_athermal = {" in (tmp_path / "strudel.js").read_text()


def test_output_folders_can_be_changed(tmp_path, fake_mp, monkeypatch):
    monkeypatch.setattr(strudel_sonifier.settings, "DATA_DIR", "peaks")
    m = strudel_sonifier.fit_material("mp-test", n_peaks=2, out_dir=tmp_path)
    assert m["files"][None].parent == tmp_path / "peaks"


def test_warns_when_peaks_play_outside_the_audible_range(tmp_path, fake_mp):
    # the synthetic peaks are at 5 and 12 THz: 40 octaves down is 4.5-11 Hz
    with pytest.warns(UserWarning, match="outside the audible range"):
        strudel_sonifier.fit_material("mp-test", n_peaks=2, octaves_down=40, out_dir=tmp_path)
