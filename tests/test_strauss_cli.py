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


def test_samples_option_sets_the_setting(monkeypatch):
    from singingmaterials import settings

    monkeypatch.setattr(settings, "SAMPLES_DIR", None)

    class FakeSonifier:
        def __init__(self, **kw):
            pass

        def sonify_all_sites(self, **kw):
            pass

    monkeypatch.setattr(strauss_cli, "StraussSonifier", FakeSonifier)
    strauss_cli.main(["mp-3953", "--all-sites", "--samples", "/samples"])
    assert settings.SAMPLES_DIR == "/samples"


def test_phonon_range_options_are_in_thz(monkeypatch):
    calls = {}

    class FakeSonifier:
        def __init__(self, **kw):
            calls.update(kw)

        def sonify_all_sites(self, **kw):
            pass

    monkeypatch.setattr(strauss_cli, "StraussSonifier", FakeSonifier)
    strauss_cli.main(["mp-3953", "--all-sites", "--fmin-phonon", "0.5", "--fmax-phonon", "40"])
    assert (calls["fmin_phonon"], calls["fmax_phonon"]) == (0.5e12, 40e12)
