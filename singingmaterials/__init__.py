__version__ = "0.2.0"

# Conversion factor THz -> Hz.
_THZ_TO_HZ = 1.0e12


def __getattr__(name):
    # imported on demand, so that the data and statistics modules can be used without Strauss installed.
    if name == "StraussSonifier":
        from singingmaterials.strauss_sonifier import StraussSonifier

        return StraussSonifier
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
