"""Mapping phonon frequencies to audible frequencies: the one place in the package where pitch is decided.

Four mappings are available (settings.MAPPING is the default):

  "linearscaling", "log", "loglog": squeeze the material's phonon range (fmin_phonon-fmax_phonon) into the
      pitch range (settings.PITCH_RANGE), so every note is inside it.
  "octaves": divide by 2**octaves_down (settings.OCTAVES_DOWN). All frequency ratios are kept exactly, so
      notes can fall outside the audible range (settings.AUDIBLE_RANGE): check_octaves warns when they do.

to_audible maps phonon frequencies with any of them, and to_phonon is its inverse.
"""

import math
import warnings

import numpy as np

from singingmaterials import settings

# standard practice is to use sharps only.
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

RANGE_MAPPINGS = ("linearscaling", "log", "loglog")
MAPPINGS = RANGE_MAPPINGS + ("octaves",)


def _positive(f, what="Phonon frequencies"):
    f = np.asarray(f, dtype=float)
    if np.any(f <= 0):
        raise ValueError(f"{what} must be positive")
    return f


def _scalar_or_array(x):
    return float(x) if np.ndim(x) == 0 else x


def phonon_to_audible_linlin(f_phonon, fmin_phonon, fmax_phonon, fmin_audio, fmax_audio):
    """
    Linear mapping from phonon_frequency to audio_frequency.
    Preserves relative linear position within the phonon range, so fmin_phonon -> fmin_audio
    and fmax_phonon -> fmax_audio.
    Equal increments in phonon frequency map to equal increments in audio frequency.
    The (significant) trade-off for the mapping simplicity is that perceived pitch intervals are distorted: features at the
    top of the audio range sound compressed and features at the bottom sound stretched,
    since human pitch perception is approximately logarithmic in frequency.
    Frequencies can be in any units (e.g. THz), as long as they are consistent. f_phonon can be a number or an array.
    """
    f = _positive(f_phonon)
    x = (f - fmin_phonon) / (fmax_phonon - fmin_phonon)
    return _scalar_or_array(fmin_audio + x * (fmax_audio - fmin_audio))


def phonon_to_audible_linlog(f_phonon, fmin_phonon, fmax_phonon, fmin_audio, fmax_audio):
    """
    Linear mapping from phonon_frequency to log(audio_frequency).
    Preserves relative linear position within the phonon range, so fmin_phonon -> fmin_audio
    and fmax_phonon -> fmax_audio.
    Equal increments in phonon frequency map to equal pitch
    intervals (equal ratios in audible frequency), regardless of where they sit
    in the spectrum.
    Compared with a log-log mapping, low-frequency features are compressed
    and high-frequency features spread out in pitch.
    Frequencies can be in any units (e.g. THz), as long as they are consistent. f_phonon can be a number or an array.
    """
    f = _positive(f_phonon)
    x = (f - fmin_phonon) / (fmax_phonon - fmin_phonon)
    return _scalar_or_array(fmin_audio * (fmax_audio / fmin_audio) ** x)


def phonon_to_audible_loglog(f_phonon, fmin_phonon, fmax_phonon, fmin_audio, fmax_audio):
    """
    Linear mapping from log(phonon_frequency) to log(audio_frequency).
    Preserves relative log position within the phonon range, so fmin_phonon -> fmin_audio
    and fmax_phonon -> fmax_audio.
    Equal ratios in phonon frequency map to equal pitch intervals, so the relative spacing of spectral features is preserved.
    Octaves are stretched or compressed by the ratio
    log(fmax_audio/fmin_audio) / log(fmax_phonon/fmin_phonon).
    Frequencies can be in any units (e.g. THz), as long as they are consistent. f_phonon can be a number or an array.
    """
    f = _positive(f_phonon)
    # normalised position in log-frequency space
    x = np.log(f / fmin_phonon) / math.log(fmax_phonon / fmin_phonon)
    # logarithmic interpolation in audio space
    return _scalar_or_array(fmin_audio * (fmax_audio / fmin_audio) ** x)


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
    f = _positive(f_phonon)
    return _scalar_or_array(f * (f_ref_audio / f_ref_phonon))


def phonon_to_audible_octaves(f_phonon, octaves_down=None):
    """
    Transpose phonon frequencies down a whole number of octaves, i.e. divide by 2**octaves_down.
    This is phonon_to_audible_scaled with a power-of-two factor, so ratios are preserved and each
    note is the true vibration frequency of the material, transposed into hearing range.
    The result is in the same units as f_phonon, so pass Hz to get Hz
    (e.g. 1e12 Hz -> 29.1 Hz with the default 35 octaves down).
    octaves_down defaults to settings.OCTAVES_DOWN. f_phonon can be a number or an array.
    """
    if octaves_down is None:
        octaves_down = settings.OCTAVES_DOWN
    return phonon_to_audible_scaled(f_phonon, 2.0**octaves_down, 1.0)


def _resolve(mapping, phonon_range, pitch_range, octaves_down):
    """fill in the defaults from settings, and check the arguments."""
    mapping = settings.MAPPING if mapping is None else mapping
    if mapping not in MAPPINGS:
        raise ValueError(f"mapping '{mapping}' not recognised; use one of {', '.join(MAPPINGS)}")
    pitch_range = settings.PITCH_RANGE if pitch_range is None else pitch_range
    octaves_down = settings.OCTAVES_DOWN if octaves_down is None else octaves_down
    if mapping in RANGE_MAPPINGS:
        if phonon_range is None or None in phonon_range:
            raise ValueError(f"mapping '{mapping}' needs the phonon range (fmin_phonon, fmax_phonon)")
        if not 0 < phonon_range[0] < phonon_range[1]:
            raise ValueError(f"the phonon range must be positive and increasing, not {phonon_range}")
    if not 0 < pitch_range[0] < pitch_range[1]:
        raise ValueError(f"the pitch range must be positive and increasing, not {pitch_range}")
    return mapping, phonon_range, pitch_range, octaves_down


def to_audible(f_phonon, mapping=None, phonon_range=None, pitch_range=None, octaves_down=None):
    """Map phonon frequencies (Hz) to audible frequencies (Hz).

    mapping: one of MAPPINGS (default settings.MAPPING).
    phonon_range: (fmin_phonon, fmax_phonon) in Hz, needed by the range mappings: usually the lowest and highest
        frequency of the material, so that the material fills the audible range.
    pitch_range: (fmin, fmax) in Hz (default settings.PITCH_RANGE); the range mappings put
        phonon_range onto it. Not used by "octaves".
    octaves_down: for "octaves" (default settings.OCTAVES_DOWN).
    f_phonon can be a number or an array."""
    mapping, phonon_range, pitch_range, octaves_down = _resolve(mapping, phonon_range, pitch_range, octaves_down)
    if mapping == "octaves":
        return phonon_to_audible_octaves(f_phonon, octaves_down)
    function = {
        "linearscaling": phonon_to_audible_linlin,
        "log": phonon_to_audible_linlog,
        "loglog": phonon_to_audible_loglog,
    }[mapping]
    return function(f_phonon, *phonon_range, *pitch_range)


def to_phonon(f_audio, mapping=None, phonon_range=None, pitch_range=None, octaves_down=None):
    """The inverse of to_audible: the phonon frequency (Hz) that maps to each audible frequency (Hz).
    Takes the same arguments as to_audible. f_audio can be a number or an array."""
    mapping, phonon_range, pitch_range, octaves_down = _resolve(mapping, phonon_range, pitch_range, octaves_down)
    f = _positive(f_audio, "Audible frequencies")
    if mapping == "octaves":
        return _scalar_or_array(f * 2.0**octaves_down)
    (pmin, pmax), (amin, amax) = phonon_range, pitch_range
    if mapping == "linearscaling":
        x = (f - amin) / (amax - amin)
    else:
        x = np.log(f / amin) / math.log(amax / amin)
    if mapping == "loglog":
        return _scalar_or_array(pmin * (pmax / pmin) ** x)
    return _scalar_or_array(pmin + x * (pmax - pmin))


def audible_window(mapping=None, phonon_range=None, pitch_range=None, octaves_down=None):
    """The audible frequencies (low, high) in Hz that the phonon range plays over: the pitch range for the
    range mappings, and the transposed phonon range for "octaves"."""
    mapping, phonon_range, pitch_range, octaves_down = _resolve(mapping, phonon_range, pitch_range, octaves_down)
    if mapping == "octaves":
        return tuple(phonon_to_audible_octaves(np.asarray(phonon_range, dtype=float), octaves_down))
    return tuple(pitch_range)


def octaves_that_fit(phonon_range, audible_range=None):
    """The values of octaves_down (lowest, highest) that put the whole phonon range (Hz) inside the audible range,
    or None if the phonon range spans more octaves than the audible range does."""
    amin, amax = settings.AUDIBLE_RANGE if audible_range is None else audible_range
    pmin, pmax = phonon_range
    lowest = math.ceil(math.log2(pmax / amax))  # fewer octaves down and the top note is too high
    highest = math.floor(math.log2(pmin / amin))  # more octaves down and the bottom note is too low
    return (lowest, highest) if lowest <= highest else None


def check_octaves(phonon_range, octaves_down=None, audible_range=None):
    """Warn (and return the message) if the "octaves" mapping puts any of the phonon range (Hz) outside the
    audible range. The notes are not moved, as that would change the ratios this mapping keeps.
    Returns None when every note is inside."""
    octaves_down = settings.OCTAVES_DOWN if octaves_down is None else octaves_down
    amin, amax = settings.AUDIBLE_RANGE if audible_range is None else audible_range
    low, high = phonon_to_audible_octaves(np.asarray(phonon_range, dtype=float), octaves_down)
    if amin <= low and high <= amax:
        return None
    message = (f"{octaves_down} octaves down plays {phonon_range[0] / 1e12:.2f}-{phonon_range[1] / 1e12:.2f} THz at "
               f"{low:.1f}-{high:.1f} Hz, outside the audible range {amin:.1f}-{amax:.1f} Hz. ")
    fit = octaves_that_fit(phonon_range, (amin, amax))
    if fit is None:
        message += ("This material spans more octaves than the audible range, so no number of octaves fits; "
                    "use a range mapping (linearscaling, log or loglog) to keep every note inside it.")
    elif fit[0] == fit[1]:
        message += f"Use {fit[0]} octaves down to fit."
    else:
        message += f"Use {fit[0]} to {fit[1]} octaves down to fit."
    warnings.warn(message, stacklevel=2)
    return message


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


def note_name_to_frequency(note_octave):
    """e.g. 'G2' -> 97.999 Hz, 'C#4' -> 277.18 Hz."""
    note, octave = note_octave[:-1], int(note_octave[-1])
    if note_octave[-2:-1] == "-":  # negative octaves, e.g. C-1
        note, octave = note_octave[:-2], int(note_octave[-2:])
    return note_to_frequency(note, octave)


def phonon_to_note(
    f_phonon,
    fmin_phonon=None,
    fmax_phonon=None,
    fmin_audio=None,
    fmax_audio=None,
    mapping=None,
    octaves_down=None,
):
    """
    Map a phonon frequency to an audible frequency and the nearest note.
    mapping is one of MAPPINGS (default settings.MAPPING):
      "linearscaling", "log", "loglog": map the range fmin_phonon-fmax_phonon onto fmin_audio-fmax_audio
          (the phonon range is needed; fmin_audio-fmax_audio defaults to settings.PITCH_RANGE);
      "octaves": transpose down octaves_down octaves (default settings.OCTAVES_DOWN; f_phonon in Hz;
          the range arguments are ignored).
    """
    mapping = settings.MAPPING if mapping is None else mapping
    pitch_range = None
    if fmin_audio is not None or fmax_audio is not None:
        default = settings.PITCH_RANGE
        pitch_range = (default[0] if fmin_audio is None else fmin_audio,
                         default[1] if fmax_audio is None else fmax_audio)
    f_audio = to_audible(f_phonon, mapping, (fmin_phonon, fmax_phonon), pitch_range, octaves_down)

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
