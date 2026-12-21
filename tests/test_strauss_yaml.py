from pathlib import Path
import pytest

pytest.importorskip("strauss")

from singingmaterials import strauss_yaml


def test_expand_sweeps_is_cartesian_product():
    cases = list(strauss_yaml.expand_sweeps({"temp": [100, 300], "mode": ["synth", "sampler"]}))
    assert len(cases) == 4
    assert {"temp": 300, "mode": "sampler"} in cases


def test_expand_sweeps_empty():
    assert list(strauss_yaml.expand_sweeps({})) == [{}]


def test_merge_later_dicts_take_precedence():
    assert strauss_yaml.merge({"a": 1, "b": 1}, None, {"b": 2}) == {"a": 1, "b": 2}


def test_run_job_rejects_invalid_sites():
    with pytest.raises(ValueError):
        strauss_yaml.run_job(sonifier=None, cfg={"mode": "synth", "sites": 3}, output="out.wav")


class FakeSonifier:
    """Records how run_spec drives the sonifier, writing an empty file for each job."""

    def __init__(self, **kwargs):
        FakeSonifier.init_kwargs = kwargs
        FakeSonifier.outputs = []
        FakeSonifier.named = []

    dos_dict = {"projection": {"total": {}, "C_1": {}, "C_2": {}}}

    def default_output_path(self, sites, mode, temperature=None, use_lfo=False, lfo_target="pitch", mapping=None):
        FakeSonifier.named.append((sites, mode, temperature, use_lfo, lfo_target, mapping))
        return Path("audio") / f"{mode}.wav"

    def _record(self, output_path, **kwargs):
        FakeSonifier.outputs.append(output_path)
        open(output_path, "w").close()

    def sonify_all_sites(self, **kwargs):
        self._record(**kwargs)

    def sonify_single_site(self, site_name, **kwargs):
        self._record(**kwargs)


def run(tmp_path, monkeypatch, spec_text):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(strauss_yaml, "StraussSonifier", FakeSonifier)
    (tmp_path / "spec.yml").write_text(spec_text)
    strauss_yaml.run_spec("spec.yml")


@pytest.mark.parametrize("spec_text", [
    "mp_id: mp-66\nglobals:\n  duration: 5.0\njobs:\n  - name: one\n    mode: synth\n    sites: all\n",
    "globals:\n  mp_id: mp-66\n  duration: 5.0\njobs:\n  - name: one\n    mode: synth\n    sites: all\n",
])
def test_mp_id_at_top_level_or_in_globals(tmp_path, monkeypatch, spec_text):
    run(tmp_path, monkeypatch, spec_text)
    assert FakeSonifier.init_kwargs["mp_id"] == "mp-66"
    assert FakeSonifier.init_kwargs["duration"] == 5.0


def test_globals_mp_id_takes_precedence(tmp_path, monkeypatch):
    run(tmp_path, monkeypatch, "mp_id: mp-1\nglobals:\n  mp_id: mp-2\njobs:\n  - name: one\n    mode: synth\n    sites: all\n")
    assert FakeSonifier.init_kwargs["mp_id"] == "mp-2"


def test_job_output_and_generated_names(tmp_path, monkeypatch):
    run(tmp_path, monkeypatch,
        "mp_id: mp-66\njobs:\n"
        "  - name: one\n    mode: sampler\n    sites: all\n    output: custom.wav\n"
        "  - name: two\n    mode: synth\n    sites: C_1\n")
    # an output in the spec is used as written; generated names go in settings.AUDIO_DIR
    assert FakeSonifier.outputs == ["custom.wav", "audio/synth.wav"]
    assert FakeSonifier.named == [("C_1", "synth", None, False, "pitch", None)]


def test_generated_name_for_all_sites_lists_them(tmp_path, monkeypatch):
    run(tmp_path, monkeypatch,
        "mp_id: mp-66\njobs:\n  - name: one\n    mode: synth\n    sites: all\n    lfo: true\n    temp: 300\n")
    assert FakeSonifier.named == [(["C_1", "C_2"], "synth", 300, True, "pitch", None)]


def test_phonon_range_in_spec_is_in_thz(tmp_path, monkeypatch):
    run(tmp_path, monkeypatch,
        "globals:\n  mp_id: mp-66\n  fmin_phonon: 0.01\n  fmax_phonon: 40\njobs:\n  - name: one\n    mode: synth\n    sites: all\n")
    assert FakeSonifier.init_kwargs["fmin_phonon"] == pytest.approx(1e10)
    assert FakeSonifier.init_kwargs["fmax_phonon"] == pytest.approx(4e13)


def test_phonon_range_in_hz_in_spec_is_an_error(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="looks like Hz"):
        run(tmp_path, monkeypatch,
            "globals:\n  mp_id: mp-66\n  fmax_phonon: 4e13\njobs:\n  - name: one\n    mode: synth\n    sites: all\n")
