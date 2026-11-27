
import argparse
from pathlib import Path

from singingmaterials import frequency_mapping, settings
from singingmaterials.utilities import thz_to_hz
from singingmaterials.strauss_sonifier import StraussSonifier

def example_usage():
    """Run three example sonifications of calcite (mp-3953) at 300 K."""
    sonifier = StraussSonifier(mp_id="mp-3953", temperatures=[300], duration=8.0)
    audio_dir = Path(settings.AUDIO_DIR)
    audio_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Example 1: Show site info")
    print("=" * 60)
    sonifier.print_available_sites(temperature=300)

    print("\n" + "=" * 60)
    print("Example 2: Single site with vibrato")
    print("=" * 60)
    sonifier.sonify_single_site(site_name="O_6", temperature=300, output_path=str(audio_dir / "example_O_6_vibrato.wav"),
                                use_lfo=True, lfo_target="pitch", mode="synth")

    print("\n" + "=" * 60)
    print("Example 3: All sites")
    print("=" * 60)
    sonifier.sonify_all_sites(temperature=300, output_path=str(audio_dir / "example_all_sites.wav"))

    print("\n" + "=" * 60)
    print("Complete!")
    print(f"  - {audio_dir / 'example_O_6_vibrato.wav'}")
    print(f"  - {audio_dir / 'example_all_sites.wav'}")
    print("=" * 60)


def main(argv=None):
    print("="*60)
    print("Phonon DOS Sonification with STRAUSS")
    print("="*60)
    
    parser = argparse.ArgumentParser(prog="phonon-strauss", description="Sonify phonon DOS with Strauss")
    parser.add_argument('mp_id', nargs='?', help='Materials Project ID')
    parser.add_argument('--temp', type=float, default=None, help='Temperature (K)')
    parser.add_argument('--duration', type=float, default=None, help=f'Duration (s) (default {settings.DURATION})')
    parser.add_argument('--fmin-phonon', type=float, default=None, metavar='THZ',
                        help='Lowest phonon frequency of the pitch mapping (THz); fix it to compare materials')
    parser.add_argument('--fmax-phonon', type=float, default=None, metavar='THZ',
                        help='Highest phonon frequency of the pitch mapping (THz); fix it to compare materials')
    parser.add_argument('--samples', default=None, metavar='DIR',
                        help='Folder of .wav samples, for --mode sampler (sets settings.SAMPLES_DIR)')
    parser.add_argument('--pitch-mapping', choices=frequency_mapping.MAPPINGS, default=None,
                        help=f'How phonon frequencies become pitches (default {settings.MAPPING})')
    parser.add_argument('--octaves-down', type=int, default=None,
                        help=f'Octaves to transpose down, for --pitch-mapping octaves (default {settings.OCTAVES_DOWN})')
    parser.add_argument('--all-sites', action='store_true', help='Sonify all sites')
    parser.add_argument('--sites', nargs='+', help='Site names (e.g. O_6 Ca_1)')
    parser.add_argument('--site', type=str, help='Single site to sonify')
    parser.add_argument('--lfo', action='store_true', help='Enable LFO modulation from DOS quantiles')
    parser.add_argument('--lfo-target', choices=['pitch', 'volume'], default='pitch',
                       help='LFO target: pitch=vibrato, volume=tremolo')
    parser.add_argument('--info', action='store_true', help='Show available sites')
    parser.add_argument('--output', type=str, default=None, help=f'Output file (default: a name made from the options, in {settings.AUDIO_DIR}/)')
    parser.add_argument('--mode',
                    default='spectral',
                    const='spectral',
                    nargs='?',
                    choices=['spectral', 'synth', 'sampler'],
                    help='specify sonification mode')
    parser.add_argument('--mapping', type=str, default=None, help='Mapping to apply to DOS spectra')
    parser.add_argument('--examples', action='store_true', help='Run examples')
    
    args = parser.parse_args(argv)
    if args.mp_id and not args.examples and not (args.info or args.all_sites or args.site or args.sites):
        parser.error("specify --info, --all-sites, --site or --sites, e.g.\n"
                     "  phonon-strauss mp-3953 --info --temp 300\n"
                     "  phonon-strauss mp-3953 --temp 50 --all-sites\n"
                     "  phonon-strauss mp-3953 --site O_6 --lfo\n"
                     "  phonon-strauss mp-3953 --temp 300 --sites O_6 Ca_1")
    if not args.mp_id and not args.examples:
        parser.error("provide an mp_id, or use --examples")
    if args.samples is not None:
        settings.SAMPLES_DIR = args.samples
    try:
        fmin_phonon = thz_to_hz(args.fmin_phonon, "--fmin-phonon")
        fmax_phonon = thz_to_hz(args.fmax_phonon, "--fmax-phonon")
    except ValueError as e:
        parser.error(str(e))

    if args.mapping is not None and args.mode != "spectral":
        parser.error("--mapping can only be used when --mode is 'spectral'")

    if args.sites and len(args.sites) == 1:
        args.site = args.sites[0]
        args.sites = None
    
    try:
        if args.examples:
            example_usage()
        
        elif args.mp_id:
            temps = [args.temp] if type(args.temp) is float else None
            
            sonifier = StraussSonifier(
                mp_id=args.mp_id,
                temperatures=temps,
                duration=args.duration,
                fmin_phonon=fmin_phonon,
                fmax_phonon=fmax_phonon,
                pitch_mapping=args.pitch_mapping,
                octaves_down=args.octaves_down,
            )
            
            if args.info:
                sonifier.print_available_sites(temperature=args.temp)
            
            elif args.all_sites:
                sonifier.sonify_all_sites(
                    temperature=args.temp,
                    output_path=args.output,
                    use_lfo=args.lfo,
                    lfo_target=args.lfo_target,
                    mapping=args.mapping,
                    mode=args.mode
                )                
            
            elif args.site:
                sonifier.sonify_single_site(
                    site_name=args.site,
                    temperature=args.temp,
                    output_path=args.output,
                    use_lfo=args.lfo,
                    lfo_target=args.lfo_target,
                    mapping=args.mapping,
                    mode=args.mode
                ) 

            elif args.sites:
                site_configs = []
                for site_spec in args.sites:
                    site_configs.append({'site': site_spec})
                
                sonifier.sonify_multi_site(
                    site_configs=site_configs,
                    temperature=args.temp,
                    output_path=args.output,
                    use_lfo=args.lfo,
                    lfo_target=args.lfo_target,
                    mapping=args.mapping,
                    mode=args.mode
                )

    
    except ImportError as e:
        raise SystemExit(f"{e}\nInstall Strauss with: pip install \"SingingMaterials[strauss]\"") from e


if __name__ == "__main__":
    main()
