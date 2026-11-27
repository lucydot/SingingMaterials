# Package architecture

![SingingMaterials architecture](architecture.png)

How to read the diagram:

- The dashed box is the `singingmaterials` package. Outside it, on the left, are the data sources (the Materials Project, read through its API, and phonondb yaml files); on the right, where the sound goes.
- Green boxes are the pipeline, from reading the data to making sound. Pale boxes are the command-line entry points (top row) and the shared support modules (bottom row): `settings.py` is read by every module, and `utilities.py` and `visualisation.py` are used where needed.
- Arrows show data flowing from one module to the next, except the arrows from the command-line modules, which point to the modules they run.
- The labels on arrows crossing the dashed box give what is passed: the Materials Project API, phonopy yaml files, `.wav` audio, and JavaScript for [Strudel](https://strudel.cc/) and the [Singing Materials website](https://www.singingmaterials.xyz/).

There are two ways to make sound from the phonon density of states (DOS):

- **Strauss** (top row): `strauss_sonifier.py` sonifies the DOS with [Strauss](https://www.audiouniverse.org/research/strauss), and `strauss_mixer.py` mixes the `.wav` files with `ffmpeg`.
- **Strudel** (bottom row): `peak_fitting.py` fits the DOS with Gaussian peaks, and `strudel_sonifier.py` writes them as Strudel code; the functions in `sonify.js` play them.

Both get their pitches from `frequency_mapping.py`, the one place where phonon frequencies are mapped to audible frequencies.
