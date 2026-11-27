"""Turn fitted phonon DOS peaks into Strudel (https://strudel.cc) code.

Workflow:

1. Read the phonon DOS from the Materials Project API, or from a phonopy (phonondb) file
2. Fit the phonon DOS with Gaussian peaks (peak_fitting), for the total DOS and each element
3. Write the peaks as a JSON file to <out-dir>/data/<formula>_<id>_<temp>.json
4. Embed the peak data in Strudel code, and open a strudel.cc link that has it in the editor

Example usage:

    phonon-strudel mp-66 mp-3953 --temps athermal 300 600
    phonon-strudel mp-3953 --n-peaks Ca=6 C=4 O=6 --smoothing Ca=0.1
    phonon-strudel phonopy_params.yaml          # a phonopy file (needs SingingMaterials[phonopy])

Each argument is a Materials Project ID, or the path to a phonopy yaml file. Materials Project data needs
MP_API_KEY in a .env file (in the working directory or a parent) or as an environment variable.
From Python, fit_material also takes a dos_dict (e.g. from mp_interface or dos_stats).

Options:
    --temps          "athermal" and/or whole-number temperatures in K (default: athermal)
    --n-peaks        one number for total and every element, or LABEL=N pairs, e.g. total=9 Ca=6 (default 9)
    --smoothing      THz; one number, or LABEL=X pairs (default 0.3)
    --min-frequency  THz; leave the lowest frequencies out of the fit (default 0)
    --octaves-down   N; play the true phonon frequencies N octaves lower, i.e. divide by 2**N
                     (default 35, which puts 1 THz at 29.1 Hz)
    --png            also save a plot of each fit to <out-dir>/plots/<same name>.png
    --out-dir        folder for data/, plots/ and strudel.js (default: the working directory)

The Strudel code and a strudel.cc link that opens it are also written to <out-dir>/strudel.js (overwritten
each run). Peak data is embedded in the code and link, so no hosted files are needed to play it.
The sonification methods that play the peaks (arp, chord, pluck, spectrum) are in sonify.js, which ships
with the package: see sonify_js_path().
"""

import argparse
import base64
import json
import re
import webbrowser
from pathlib import Path
from urllib.parse import quote

import matplotlib.pyplot as plt
import numpy as np

from singingmaterials import frequency_mapping, mp_interface, peak_fitting, settings, visualisation


def sonify_js_path():
    """Path to sonify.js, the Strudel functions (arp, chord, pluck, spectrum) that play the exported peaks."""
    return Path(__file__).with_name("sonify.js")


def temp_tag(temp):
    """'athermal' or e.g. '300K'."""
    return "athermal" if temp is None else f"{temp}K"


def export_name(mp_id, formula, temp):
    """data file stem and the JS const, e.g. CaCO3_mp3953_300K. mp_id can be any identifier (e.g. a file
    name); characters that are not allowed in a JS name are dropped."""
    return f"{formula}_{re.sub(r'[^A-Za-z0-9_]', '', str(mp_id))}_{temp_tag(temp)}"


def load_dos(mp_id=None, dos_dict=None, phonopy_filename=None):
    """the raw DOS dict and an identifier for it, from exactly one of the three sources."""
    if sum(x is not None for x in (mp_id, dos_dict, phonopy_filename)) != 1:
        raise ValueError("give exactly one of mp_id, dos_dict or phonopy_filename")
    if dos_dict is not None:
        meta = dos_dict.get("metadata", {})
        if "formula" not in meta:
            raise ValueError("dos_dict['metadata'] needs a 'formula' to name the export")
        return dos_dict, meta.get("mp_id") or "dos"
    if phonopy_filename is not None:
        from singingmaterials import phonopy_interface  # optional dependency

        return phonopy_interface.get_dos_raw_phonopy(phonopy_filename), Path(phonopy_filename).stem
    return mp_interface.get_dos_raw_mp(mp_id), mp_id  # cached as data/<mp_id>_dos.json


def settings_for_material(setting, labels):
    """keep only the specified LABEL=value pairs."""
    if isinstance(setting, dict):
        return {k: v for k, v in setting.items() if k in labels}
    else:
        return setting


def peaks_to_json(fits, octaves_down=None):
    """one entry per label (element or 'total'), each holding lists ordered by frequency.
    DOS ratios are relative to the tallest peak of that label, so each label's D goes up to 1.
    Hz are rounded to whole numbers and D to 3 decimal places, to keep the Strudel link short."""
    out = {}
    for label, f in fits.items():
        # same scaling for centres and widths, so a peak keeps its shape in pitch
        freq = frequency_mapping.phonon_to_audible_octaves(f["centres"], octaves_down)
        width = frequency_mapping.phonon_to_audible_octaves(f["fwhms"], octaves_down)
        D = np.asarray(f["dos"]) / np.max(f["dos"])
        out[label] = {
            "freq": [round(x) for x in freq],  # Hz, audible pitch of each peak
            "width": [round(x) for x in width],  # Hz, audible FWHM
            "D": [round(float(x), 3) for x in D],  # DOS / this label's tallest peak (0-1)
        }
    return out


def save_plot(fits, path):
    """save peak_fitting fits as a png, titled with the file name (e.g. CaCO3_mp3953_300K)."""
    fig = visualisation.plot_peak_fits(fits)[0].figure
    fig.suptitle(path.stem)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"wrote {path}")


def fit_material(
    mp_id=None,
    temps=(None,),
    n_peaks=None,
    smoothing=None,
    min_frequency=0.0,
    octaves_down=None,
    png=False,
    out_dir=".",
    *,
    dos_dict=None,
    phonopy_filename=None,
):
    """fit the total DOS and each element's DOS, and write one JSON file per temperature to
    out_dir/settings.DATA_DIR. The DOS comes from exactly one of mp_id, dos_dict or phonopy_filename.
    n_peaks, smoothing and octaves_down default to the values in settings."""
    data_dir = Path(out_dir) / settings.DATA_DIR
    plot_dir = Path(out_dir) / settings.PLOT_DIR
    data_dir.mkdir(parents=True, exist_ok=True)
    if png:
        plot_dir.mkdir(parents=True, exist_ok=True)

    dos_dict, mp_id = load_dos(mp_id, dos_dict, phonopy_filename)
    formula = dos_dict["metadata"]["formula"]
    # fit the total DOS first, then each element
    proj_labels = {
        proj: list(peak_fitting.projections(dos_dict, proj)) for proj in ("total", "element")
    }
    labels = [lab for labs in proj_labels.values() for lab in labs]
    n_peaks_m = settings_for_material(n_peaks, labels)
    smoothing_m = settings_for_material(smoothing, labels)

    files = {}
    for temp in temps:
        fits = {}
        for proj, labs in proj_labels.items():
            fits.update(
                peak_fitting.fit_dos_peaks(
                    dos_dict=dos_dict,
                    projection=proj,
                    temperature=temp,
                    n_peaks=settings_for_material(n_peaks_m, labs),
                    smoothing=settings_for_material(smoothing_m, labs),
                    min_frequency=min_frequency,
                )
            )
        # warn if any peak plays outside the audible range (settings.AUDIBLE_RANGE)
        centres = np.concatenate([np.asarray(f["centres"]) for f in fits.values()])
        if centres.size:
            frequency_mapping.check_octaves((centres.min(), centres.max()), octaves_down)
        # the JSON holds only the peaks, {label: {freq, width, D}}
        peaks = peaks_to_json(fits, octaves_down)
        path = data_dir / f"{export_name(mp_id, formula, temp)}.json"
        path.write_text(json.dumps(peaks, indent=1, ensure_ascii=False))
        counts = ", ".join(f"{k}:{len(v['freq'])}" for k, v in peaks.items())
        print(f"wrote {path}  (peaks {counts})")
        files[temp] = path
        if png:
            save_plot(fits, plot_dir / path.with_suffix(".png").name)

    return {
        "mp_id": mp_id,
        "formula": formula,
        "files": files,
    }


def strudel_block(materials):
    """the Strudel code: one const per material and temperature, holding the peaks of each label."""
    lines = []
    for m in materials:
        for temp, path in m["files"].items():
            peaks = {  # only what the Strudel code uses, to keep the link short
                lab: {k: v[k] for k in ("freq", "width", "D")}
                for lab, v in json.loads(Path(path).read_text()).items()
            }
            # one line per list, so freq, width and D are easy to read in the editor
            lines.append(f"const {export_name(m['mp_id'], m['formula'], temp)} = {{")
            for lab, v in peaks.items():
                # Strudel turns "double-quoted" strings into mini-notation patterns, so the key must
                # be a bare name (C, Ca, O1) or 'single-quoted'
                key = lab if lab.isidentifier() else "'" + lab.replace("'", "\\'") + "'"
                lines.append(f"  {key}: {{")
                lines += [
                    f"    {k}: {json.dumps(vals, separators=(',', ':'))}," for k, vals in v.items()
                ]
                lines.append("  },")
            lines.append("}")

    return "\n".join(lines)


def strudel_url(code):
    """a strudel.cc link that opens with embedded strudel strings in the editor.
    This is doing what strudel.cc does when you click on Share.
    See code2hash function in https://codeberg.org/uzu/strudel/raw/branch/main/packages/core/util.mjs"""
    encoded = base64.b64encode(code.encode("utf-8")).decode("ascii")
    return "https://strudel.cc/#" + quote(encoded, safe="")


def parse_temp(value):
    if value.lower() in ("athermal", "none"):
        return None
    t = int(value)
    if t <= 0:
        raise argparse.ArgumentTypeError("temperatures must be above 0 K (use 'athermal' instead)")
    return t


def parse_setting(values, cast):
    """['6'] -> 6;  ['Ca=6', 'C=4'] -> {'Ca': 6, 'C': 4};  None -> None"""
    if values is None:
        return None
    if len(values) == 1 and "=" not in values[0]:
        return cast(values[0])
    try:
        return {k: cast(v) for k, v in (item.split("=", 1) for item in values)}
    except ValueError:
        raise SystemExit(f"expected one number or LABEL=value pairs, got {' '.join(values)}")


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="phonon-strudel",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("sources", nargs="+", metavar="MP_ID_OR_FILE",
                   help="Materials Project IDs and/or phonopy yaml files")
    p.add_argument("--temps", nargs="+", type=parse_temp, default=[None], metavar="T")
    p.add_argument("--n-peaks", nargs="+", metavar="N")
    p.add_argument("--smoothing", nargs="+", metavar="THZ")
    p.add_argument("--min-frequency", type=float, default=0.0, metavar="THZ")
    p.add_argument("--octaves-down", type=int, default=None, metavar="N")
    p.add_argument("--png", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("."), metavar="DIR")
    args = p.parse_args(argv)

    temps = list(dict.fromkeys(args.temps))  # drop repeats, keep order
    n_peaks = parse_setting(args.n_peaks, int)  # None: settings.N_PEAKS
    smoothing = parse_setting(args.smoothing, float)  # None: settings.SMOOTHING

    materials = []
    for source in args.sources:
        # an existing file is read with phonopy, anything else is a Materials Project ID
        is_file = Path(source).is_file()
        materials.append(
            fit_material(
                None if is_file else source,
                temps,
                n_peaks,
                smoothing,
                args.min_frequency,
                args.octaves_down,
                args.png,
                args.out_dir,
                phonopy_filename=source if is_file else None,
            )
        )

    block = strudel_block(materials)

    # backup in case the browser doesn't open: overwritten on every run
    url = strudel_url(block + "\n")
    strudel_file = args.out_dir / settings.STRUDEL_FILE
    strudel_file.write_text(
        f"// link that opens strudel.cc with the code below already in the editor:\n// {url}\n\n"
        f"// or paste this into the top of the strudel.cc editor:\n{block}\n"
    )

    webbrowser.open(url)
    print(f"\nopened in Strudel (code and link also saved to {strudel_file})")


if __name__ == "__main__":
    main()
