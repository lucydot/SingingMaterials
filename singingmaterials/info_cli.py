"""Print the phonon DOS statistics of a material, without making any sound.

For the total DOS and each site (or element): the band centre, the 25% and 75% quantiles, the IQR, the
Shannon entropy and the integrated DOS (which sets each site's volume when phonon-strauss mixes sites).
Frequencies are in THz, and the band centre and quantiles are also shown as the note they
play at with the pitch mapping (--pitch-mapping, default settings.MAPPING), as phonon-strauss plays them.
Use --pitch-mapping octaves to see the notes phonon-strudel plays.

Example usage:

    phonon-info mp-3953
    phonon-info mp-3953 --temp 300 --by element --peaks

Needs MP_API_KEY in a .env file (in the working directory or a parent) or as an environment variable,
unless the DOS is already cached in the working directory.
"""

import argparse

from singingmaterials import _THZ_TO_HZ as _THZ
from singingmaterials import frequency_mapping, settings
from singingmaterials.utilities import thz_to_hz


def _note(f_hz, mapping_args):
    f_audio = frequency_mapping.to_audible(f_hz, **mapping_args)
    note, octave = frequency_mapping.frequency_to_note(f_audio)
    return f"{f_audio:7.1f} Hz {note + str(octave):<4}"


def format_stats(label, stats, mapping_args):
    """One block of text for one projection's stats (as made by dos_stats.calculate_stats).
    mapping_args are keyword arguments for frequency_mapping.to_audible."""
    lines = [f"{label}"]
    for name, key in (("Band centre", "band_centre"), ("Q25", "quantile_25"), ("Q75", "quantile_75")):
        f = stats[key]
        lines.append(f"  {name:<12} {f / _THZ:7.3f} THz -> {_note(f, mapping_args)}")
    lines.append(f"  {'IQR':<12} {stats['IQR'] / _THZ:7.3f} THz")
    lines.append(f"  {'Entropy':<12} {stats['shannon_entropy']:7.3f}")
    lines.append(f"  {'Integrated':<12} {stats['integrated_dos']:7.3f}")
    return "\n".join(lines)


def stats_for(entry, temp):
    """The athermal stats, or the thermal stats at temp (K)."""
    if temp is None:
        return entry["stats"]["athermal"]
    return entry["stats"]["thermal"][str(temp)]


def print_info(dos_dict, temp=None, by="site", mapping=None, octaves_down=None, phonon_range=None):
    """Print the stats of the total DOS and each site or element of a dos_dict from dos_stats_analysis.
    The notes use the pitch mapping (default settings.MAPPING) over phonon_range: (fmin, fmax) in Hz, where
    either can be None to take it from the material (as StraussSonifier does)."""
    from singingmaterials.dos_stats import frequency_range

    mapping = settings.MAPPING if mapping is None else mapping
    octaves_down = settings.OCTAVES_DOWN if octaves_down is None else octaves_down
    data_range = frequency_range(dos_dict)
    fmin, fmax = phonon_range if phonon_range is not None else (None, None)
    phonon_range = (data_range[0] if fmin is None else fmin, data_range[1] if fmax is None else fmax)
    mapping_args = {"mapping": mapping, "phonon_range": phonon_range, "octaves_down": octaves_down}
    tag = "athermal" if temp is None else f"{temp} K"
    if mapping == "octaves":
        how = f"notes {octaves_down} octaves down"
        frequency_mapping.check_octaves(phonon_range, octaves_down)
    else:
        lo, hi = settings.PITCH_RANGE
        how = (f"notes by {mapping} mapping of {phonon_range[0] / _THZ:.2f}-{phonon_range[1] / _THZ:.2f} THz "
               f"onto {lo:.0f}-{hi:.0f} Hz")
    print(f"{dos_dict['metadata'].get('mp_id', '')} ({tag}), {how}")
    entries = {"total": dos_dict["projection"]["total"]}
    group = dos_dict["projection"] if by == "site" else dos_dict["element"]
    entries.update({k: v for k, v in group.items() if k != "total"})
    for label, entry in entries.items():
        print()
        print(format_stats(label, stats_for(entry, temp), mapping_args))


def print_peaks(dos_dict, temp=None, by="site"):
    """Fit and print the peaks of the total DOS and each site or element, with the default fit settings."""
    from singingmaterials import peak_fitting

    for projection in ("total", by):
        for fit in peak_fitting.fit_dos_peaks(dos_dict=dos_dict, projection=projection, temperature=temp).values():
            print()
            peak_fitting.print_peak_fit(fit)


def parse_temp(value):
    t = int(value)
    if t <= 0:
        raise argparse.ArgumentTypeError("temperature must be above 0 K (leave --temp out for athermal)")
    return t


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="phonon-info", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("mp_id", help="Materials Project ID, e.g. mp-3953")
    p.add_argument("--temp", type=parse_temp, default=None, metavar="K",
                   help="weight the DOS by Bose-Einstein occupation at this temperature (default: athermal)")
    p.add_argument("--by", choices=["site", "element"], default="site", help="project by site or element")
    p.add_argument("--pitch-mapping", choices=frequency_mapping.MAPPINGS, default=None,
                   help=f"how the notes are worked out (default {settings.MAPPING})")
    p.add_argument("--octaves-down", type=int, default=None, metavar="N",
                   help=f"octaves to transpose down, for --pitch-mapping octaves (default {settings.OCTAVES_DOWN})")
    p.add_argument("--fmin-phonon", type=float, default=None, metavar="THZ",
                   help="lowest phonon frequency of the pitch mapping (THz); fix it to compare materials")
    p.add_argument("--fmax-phonon", type=float, default=None, metavar="THZ",
                   help="highest phonon frequency of the pitch mapping (THz); fix it to compare materials")
    p.add_argument("--peaks", action="store_true", help="also fit and print the DOS peaks")
    args = p.parse_args(argv)
    try:
        phonon_range = (thz_to_hz(args.fmin_phonon, "--fmin-phonon"), thz_to_hz(args.fmax_phonon, "--fmax-phonon"))
    except ValueError as e:
        p.error(str(e))

    from singingmaterials.dos_stats import dos_stats_analysis

    dos_dict = dos_stats_analysis(mp_id=args.mp_id, temp=args.temp)
    print_info(dos_dict, args.temp, args.by, args.pitch_mapping, args.octaves_down, phonon_range)
    if args.peaks:
        print_peaks(dos_dict, args.temp, args.by)


if __name__ == "__main__":
    main()
