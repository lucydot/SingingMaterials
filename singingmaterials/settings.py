"""Settings that you may want to change, in one place.

Change a setting before calling the package, e.g.

    from singingmaterials import settings
    settings.PITCH_RANGE = (110.0, 880.0)
    settings.AUDIO_DIR = "my_sounds"

Every function reads these when it runs, so a change applies from then on. An argument passed to a function
(or an option given on the command line) overrides the setting for that call.
Paths are relative to the working directory, unless absolute.
"""

# ---- where files are written ----
CACHE_DIR = "data"  # data fetched from the Materials Project (<mp_id>_dos.json, <mp_id>_bs.json)
DATA_DIR = "data"  # peaks exported by phonon-strudel (inside --out-dir)
PLOT_DIR = "plots"  # peak fit plots from phonon-strudel --png (inside --out-dir)
STRUDEL_FILE = "strudel.js"  # Strudel code and link from phonon-strudel (inside --out-dir), overwritten each run
AUDIO_DIR = "audio"  # .wav files from the Strauss sonifications, when no output path is given

# ---- pitch: mapping phonon frequencies to audible frequencies ----
MAPPING = "loglog"  # "linearscaling", "log", "loglog" or "octaves"; see frequency_mapping.py
PITCH_RANGE = (98.0, 587.33)  # Hz (G2 to D5); the range mappings spread each material over this
AUDIBLE_RANGE = (20.0, 5000.0)  # Hz; a warning is given for notes outside this (e.g. with the octaves mapping)
OCTAVES_DOWN = 35  # "octaves" mapping: divide by 2**35, so 1 THz plays at 29.1 Hz
MIN_PHONON_FREQUENCY = 1.0  # THz; the range mappings start here (lower frequencies play the bottom note), so the
                            # near-zero acoustic modes don't take up the bottom of the pitch range

# ---- peak fitting ----
N_PEAKS = 9  # Gaussian peaks per DOS
SMOOTHING = 0.3  # THz; smoothing used to find the candidate peaks

# ---- Strauss sonifications ----
DURATION = 10.0  # seconds
BASE_NOTE = "G2"  # the note Strauss builds its score on
AUDIO_SYSTEM = "stereo"  # Strauss audio setup, e.g. "mono", "stereo", "5.1"
SAMPLES_DIR = None  # folder of .wav samples for the sampler mode (e.g. choir samples), each named <anything>_<note>.wav, e.g. 01_G2.wav

# ---- phonopy (phonondb) files: how the DOS is calculated from the force constants ----
MESH = 100.0  # q-point mesh: a length in Angstrom (the grid scales with the cell), or three integers, e.g. (24, 24, 24)
DOS_BIN_WIDTH = 2.99792458e10 / 1e12  # THz; 1 cm^-1 (about 0.03 THz)
