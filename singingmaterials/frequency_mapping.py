import math

import numpy as np

# standard practice is to use sharps only.
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def phonon_to_audible_linlin(
    f_phonon, fmin_phonon, fmax_phonon, fmin_audio, fmax_audio
):
    """
    Linear mapping from phonon_frequency to audio_frequency.
    Preserves relative linear position within the phonon range, so fmin_phonon -> fmin_audio
    and fmax_phonon -> fmax_audio.
    Equal increments in phonon frequency map to equal increments in audio frequency.
    The (significant) trade-off for the mapping simplicity is that perceived pitch intervals are distorted: features at the
    top of the audio range sound compressed and features at the bottom sound stretched,
    since human pitch perception is approximately logarithmic in frequency.
    Frequencies can be in any units (e.g. THz), as long as they are consistent.
    """
    if f_phonon <= 0:
        raise ValueError("Phonon frequency must be positive")

    x = (f_phonon - fmin_phonon) / (fmax_phonon - fmin_phonon)
    return fmin_audio + x * (fmax_audio - fmin_audio)


def phonon_to_audible_linlog(
    f_phonon, fmin_phonon, fmax_phonon, fmin_audio, fmax_audio
):
    """
    Linear mapping from phonon_frequency to log(audio_frequency).
    Preserves relative linear position within the phonon range, so fmin_phonon -> fmin_audio
    and fmax_phonon -> fmax_audio.
    Equal increments in phonon frequency map to equal pitch
    intervals (equal ratios in audible frequency), regardless of where they sit
    in the spectrum.
    Low-frequency features are spread out and high-frequency
    features are compressed in pitch, relative to a log-log mapping.
    Frequencies can be in any units (e.g. THz), as long as they are consistent.
    """
    if f_phonon <= 0:
        raise ValueError("Phonon frequency must be positive")

    x = (f_phonon - fmin_phonon) / (fmax_phonon - fmin_phonon)
    return fmin_audio * (fmax_audio / fmin_audio) ** x


def phonon_to_audible_loglog(
    f_phonon, fmin_phonon, fmax_phonon, fmin_audio, fmax_audio
):
    """
    Linear mapping from log(phonon_frequency) to log(audio_frequency).
    Preserves relative log position within the phonon range, so fmin_phonon -> fmin_audio
    and fmax_phonon -> fmax_audio.
    Equal ratios in phonon frequency map to equal pitch intervals, so the relative spacing of spectral features is preserved.
    Octaves are stretched or compressed by the ratio
    log(fmax_audio/fmin_audio) / log(fmax_phonon/fmin_phonon).
    Frequencies can be in any units (e.g. THz), as long as they are consistent.
    """

    if f_phonon <= 0:
        raise ValueError("Phonon frequencies must be positive")

    # normalised position in log-frequency space
    x = math.log(f_phonon / fmin_phonon) / math.log(fmax_phonon / fmin_phonon)

    # logarithmic interpolation in audio space
    return fmin_audio * (fmax_audio / fmin_audio) ** x


def phonon_to_audible_scaled(f_phonon, f_ref_phonon, f_ref_audio):
    """
    Scale phonon frequencies by a constant factor, so f_ref_phonon -> f_ref_audio.
    Every frequency is multiplied by f_ref_audio / f_ref_phonon, so all frequency ratios (musical
    intervals) are preserved exactly, both between peaks of one material and between materials
    mapped with the same reference. Unlike the range-based mappings there is no fixed phonon range:
    a material with stiffer bonds or lighter atoms sounds higher.
    f_phonon and f_ref_phonon must be in the same units; the result is in the units of f_ref_audio.
    f_phonon can be a number or an array.
    """
    if f_ref_phonon <= 0 or f_ref_audio <= 0:
        raise ValueError("Reference frequencies must be positive")
    f_phonon = np.asarray(f_phonon, dtype=float)
    if np.any(f_phonon <= 0):
        raise ValueError("Phonon frequencies must be positive")

    scaled = f_phonon * (f_ref_audio / f_ref_phonon)
    return float(scaled) if scaled.ndim == 0 else scaled


DEFAULT_OCTAVES_DOWN = 33  # puts 1 THz at 116.4 Hz; ~0.4-43 THz lands in 50 Hz-5 kHz


def phonon_to_audible_octaves(f_phonon, octaves_down=DEFAULT_OCTAVES_DOWN):
    """
    Transpose phonon frequencies down a whole number of octaves, i.e. divide by 2**octaves_down.
    This is phonon_to_audible_scaled with a power-of-two factor, so ratios are preserved and each
    note is the true vibration frequency of the material, transposed into hearing range.
    The result is in the same units as f_phonon, so pass Hz to get Hz
    (e.g. 1e12 Hz -> 116.4 Hz with the default 33 octaves down).
    f_phonon can be a number or an array.
    """
    return phonon_to_audible_scaled(f_phonon, 2.0**octaves_down, 1.0)


def frequency_to_note(freq):
    """
    Convert frequency (Hz) to nearest musical note and octave.
    """
    if freq <= 0:
        return None

    n = round(12 * math.log2(freq / 440.0))
    note_index = (n + 9) % 12
    octave = 4 + (n + 9) // 12

    return NOTE_NAMES[note_index], octave


def note_to_frequency(note, octave):
    note_index = NOTE_NAMES.index(note)
    n = note_index - 9 + 12 * (octave - 4)
    return 440.0 * 2 ** (n / 12)


def phonon_to_note(
    f_phonon,
    fmin_phonon=None,
    fmax_phonon=None,
    fmin_audio=None,
    fmax_audio=None,
    mapping="linearscaling",
    octaves_down=DEFAULT_OCTAVES_DOWN,
):
    """
    Map a phonon frequency to an audible frequency and the nearest note.
    mapping is one of:
      "linearscaling", "log", "loglog": map the range fmin_phonon-fmax_phonon onto fmin_audio-fmax_audio
                                         (all four range arguments are needed);
      "octaves": transpose down octaves_down octaves (f_phonon in Hz; the range arguments are ignored).
    """
    range_mappings = ("linearscaling", "log", "loglog")
    if mapping in range_mappings and None in (
        fmin_phonon,
        fmax_phonon,
        fmin_audio,
        fmax_audio,
    ):
        raise ValueError(
            f"mapping '{mapping}' needs fmin_phonon, fmax_phonon, fmin_audio and fmax_audio"
        )

    if mapping == "octaves":
        f_audio = phonon_to_audible_octaves(f_phonon, octaves_down)
    elif mapping == "loglog":
        f_audio = phonon_to_audible_loglog(
            f_phonon, fmin_phonon, fmax_phonon, fmin_audio, fmax_audio
        )
    elif mapping == "log":
        f_audio = phonon_to_audible_linlog(
            f_phonon, fmin_phonon, fmax_phonon, fmin_audio, fmax_audio
        )
    elif mapping == "linearscaling":
        f_audio = phonon_to_audible_linlin(
            f_phonon, fmin_phonon, fmax_phonon, fmin_audio, fmax_audio
        )
    else:
        raise ValueError(
            f"mapping '{mapping}' not recognised; use 'linearscaling', 'log', 'loglog' or 'octaves'"
        )

    note, octave = frequency_to_note(f_audio)
    note_octave = note + str(octave)

    return {
        "phonon_frequency": f_phonon,
        "mapping type": mapping,
        "audible_frequency": f_audio,
        "note": note,
        "octave": octave,
        "note-octave": note_octave,
    }
