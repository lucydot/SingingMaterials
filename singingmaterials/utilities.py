import math

import numpy as np

def process_imaginary(phonon_frequencies):
    # remove any imaginary modes
    phonon_frequencies = list(phonon_frequencies)
    phonon_cleaned_frequencies = [frequency for frequency in phonon_frequencies if frequency > 0]
    if len(phonon_frequencies) != len(phonon_cleaned_frequencies):
        print("There are {} imaginary frequencies which have not been processed".format(len(phonon_frequencies)-len(phonon_cleaned_frequencies)))
    return np.array(phonon_cleaned_frequencies)

def process_imaginary_dos(dos,phonon_frequencies) :
    # remove dos which correspond to imaginary modes
    phonon_frequencies = list(phonon_frequencies)
    dos_cleaned_frequencies = [dos[i] for i in range(len(phonon_frequencies)) if phonon_frequencies[i] > 0]

    return np.array(dos_cleaned_frequencies)


def reduced_formula(symbols):
    """Reduced formula from a list of element symbols, in order of first appearance,
    e.g. ['Ca', 'Ca', 'C', 'C', 'O', 'O', 'O', 'O', 'O', 'O'] -> 'CaCO3'."""
    counts = {}
    for symbol in symbols:
        counts[symbol] = counts.get(symbol, 0) + 1
    divisor = math.gcd(*counts.values())
    return "".join(f"{el}{n // divisor if n // divisor > 1 else ''}" for el, n in counts.items())


def thz_to_hz(value, name="frequency"):
    """A phonon frequency given in THz (on the command line or in a spec file), in Hz. None stays None.
    Phonon frequencies are below ~100 THz, so a value above 10000 was almost certainly given in Hz: that is an
    error, rather than a silently wrong range."""
    if value is None:
        return None
    value = float(value)
    if value > 1e4:
        raise ValueError(f"{name} = {value:g} looks like Hz; give it in THz (e.g. {value / 1e12:g})")
    return value * 1e12
