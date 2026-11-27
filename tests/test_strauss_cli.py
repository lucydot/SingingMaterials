import pytest

pytest.importorskip("strauss")

from singingmaterials import strauss_cli


@pytest.mark.parametrize("argv", [[], ["mp-3953"]])
def test_missing_arguments_exit_with_error_before_fetching(argv, monkeypatch, capsys):
    monkeypatch.setattr(strauss_cli, "StraussSonifier", lambda **kw: pytest.fail("should not fetch data"))
    with pytest.raises(SystemExit) as e:
        strauss_cli.main(argv)
    assert e.value.code == 2
    assert "phonon-strauss" in capsys.readouterr().err


def test_info_prints_sites(monkeypatch):
    calls = []

    class FakeSonifier:
        def __init__(self, **kw):
            calls.append(kw)

        def print_available_sites(self, temperature):
            calls.append(("info", temperature))

    monkeypatch.setattr(strauss_cli, "StraussSonifier", FakeSonifier)
    strauss_cli.main(["mp-3953", "--info", "--temp", "300"])
    assert calls[0]["mp_id"] == "mp-3953"
    assert calls[1] == ("info", 300.0)


def test_samples_option_sets_the_setting(monkeypatch):
    from singingmaterials import settings

    monkeypatch.setattr(settings, "SAMPLES_DIR", None)

    class FakeSonifier:
        def __init__(self, **kw):
            pass

        def print_available_sites(self, temperature):
            pass

    monkeypatch.setattr(strauss_cli, "StraussSonifier", FakeSonifier)
    strauss_cli.main(["mp-3953", "--info", "--samples", "/samples"])
    assert settings.SAMPLES_DIR == "/samples"


def test_phonon_range_options_are_in_thz(monkeypatch):
    calls = {}

    class FakeSonifier:
        def __init__(self, **kw):
            calls.update(kw)

        def print_available_sites(self, temperature):
            pass

    monkeypatch.setattr(strauss_cli, "StraussSonifier", FakeSonifier)
    strauss_cli.main(["mp-3953", "--info", "--fmin-phonon", "0.5", "--fmax-phonon", "40"])
    assert (calls["fmin_phonon"], calls["fmax_phonon"]) == (0.5e12, 40e12)
