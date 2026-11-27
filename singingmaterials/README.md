# Package structure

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

## Modules

`mp_interface.py` : interface to the Materials Project database holding density of states data.

`phonopy_interface.py` : reads in data from a phonopy yml file, and generates density of states data for a given mesh. The phonopy files are distributed as part of [phonondb](https://github.com/atztogo/phonondb/blob/main/mdr/phonondb/README.md). This module requires phonopy to be installed.

`dos_stats.py` : this reads in density of states data via one of the interfaces and post-processes it ready for analysis or sonification.

`peak_fitting.py` : fits the density of states (total, or projected by element or site) with a set of Gaussian peaks, and saves the peaks to a CSV file.

`visualisation.py` : functions for plotting the density of states data, the band structure and the peak fits. because seeing things is still useful.

`info_cli.py` : command-line summary of the DOS statistics and peaks of a material (`phonon-info`).

`strudel_sonifier.py` : fits the DOS peaks and writes them as Strudel code and a strudel.cc link (`phonon-strudel`).

`sonify.js` : Strudel functions that play the exported peaks.

`settings.py` : default values you may want to change: output folders, audible range, peak fitting, and the Strauss and phonopy settings.

`utilities.py` : small utility functions.

`frequency_mapping.py` : functions for mapping from phonon frequencies to audible frequencies.

`strauss_sonifier.py`: takes the post-processed density of states data and sonifies it using Strauss. Three sonification strategies are implemented: spectral (using the Strauss spectraliser), synth (using the Strauss synth) and sampler (using the Strauss sampler and recorded samples, such as a choir). This module requires Strauss to be installed.

`strauss_mixer.py` : takes the `.wav` files created by `strauss_sonifier.py` and mixes them together with `ffmpeg`.

`strauss_cli.py` : command-line-interface for the `strauss_sonifier` module. Allows the user to create `.wav` files for the spectral, synth or sampler sonifications, but does not allow user to mix these together.

`strauss_yaml.py` : reads in a `.yml` spec file (see `strauss_spec_example.yml`) and uses it to create and mix sonifications.

`strauss_spec_example.yml` : example yml file which specifies how to create the sonifications and mix them together.
