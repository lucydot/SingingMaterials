"""
Phonon DOS Sonification using STRAUSS.

This script sonifies phonon DOS data from Materials Project.

Modes:
- Spectraliser → Phonon density of states transformed to sound via ifft.
- Synth →  All mappings below applied to create synthesised sound.
- Sampler → Pitch shift and volume mapping applied to recorded samples (e.g. a choir).

Mappings:
- Phonon band centre → pitch_shift
- Projected DOS → volume 
- DOS inter quartile range → LFO modulation rate and depth

Features:
- Single site sonification 
- Multi-site chord sonification
- Temperature-dependent DOS weighting
- Spectraliser feature extraction

Requires: singingmaterials package and MP_API_KEY in .env
"""

import numpy as np
from pathlib import Path

try:
    from strauss.sonification import Sonification
    from strauss.sources import Events, Objects
    from strauss.score import Score
    from strauss.generator import Synthesizer, Sampler, Spectralizer
except ImportError as e:
    raise ImportError('Sonification needs Strauss, which is an optional dependency. '
                      'Install it with: pip install "SingingMaterials[strauss]"') from e

from typing import Dict, List, Optional, Union

from singingmaterials import settings
from singingmaterials.dos_stats import dos_stats_analysis, frequency_range
from singingmaterials import frequency_mapping

# limits for passing a pitch shift (semitones) to Strauss unchanged: the same range for the data and the parameter
SEMITONE_LIMITS = (-96.0, 96.0)


class StraussSonifier:
    """
    Sonifies phonon DOS data from Materials Project using STRAUSS
    """
    
    def __init__(self, 
                 mp_id: str = None,
                 phonopy_filename: str = None,
                 temperatures: Optional[List[float]] = None,
                 duration: Optional[float] = None,
                 fmin_pitch: Optional[float] = None,
                 fmax_pitch: Optional[float] = None,
                 fmin_phonon: Optional[float] = None,
                 fmax_phonon: Optional[float] = None,
                 pitch_mapping: Optional[str] = None,
                 octaves_down: Optional[int] = None):
        """Initialize the phonon DOS sonifier.

        Args:
            mp_id: Materials Project ID
            temperatures: List of temperatures (K) for analysis
            phonopy_filename: phonopy yaml file, instead of mp_id
            duration: Duration of sonification in seconds (default settings.DURATION)
            fmin_pitch: Lowest pitch (Hz) of the range mappings (default settings.PITCH_RANGE[0])
            fmax_pitch: Highest pitch (Hz) of the range mappings (default settings.PITCH_RANGE[1])
            fmin_phonon: Minimum phonon frequency (Hz) for mapping
                         If None, auto-calculated from data
            fmax_phonon: Maximum phonon frequency (Hz) for mapping
                         If None, auto-calculated from data
            pitch_mapping: how phonon frequencies become audible frequencies: "linearscaling", "log", "loglog"
                         or "octaves" (default settings.MAPPING); see frequency_mapping.py
            octaves_down: for the "octaves" mapping (default settings.OCTAVES_DOWN)

        Note: If you want to ensure consistent frequency mappings across sonifications,
        then fmin_phonon and fmax_phonon must be specified (for the range mappings).
        """
        self.mp_id = mp_id
        self.phonopy_filename = phonopy_filename
        self.duration = settings.DURATION if duration is None else duration
        self.fmin_pitch = settings.PITCH_RANGE[0] if fmin_pitch is None else fmin_pitch
        self.fmax_pitch = settings.PITCH_RANGE[1] if fmax_pitch is None else fmax_pitch
        self.pitch_mapping = settings.MAPPING if pitch_mapping is None else pitch_mapping
        self.octaves_down = settings.OCTAVES_DOWN if octaves_down is None else octaves_down
        if self.pitch_mapping not in frequency_mapping.MAPPINGS:
            raise ValueError(f"pitch_mapping must be one of {', '.join(frequency_mapping.MAPPINGS)}, "
                             f"not {self.pitch_mapping!r}")
        
        # Get DOS data
        print(f"Finding phonon DOS data for {self.mp_id or self.phonopy_filename}...")
        self.dos_dict = dos_stats_analysis(mp_id=self.mp_id, phonopy_filename=self.phonopy_filename, temp=temperatures)
        
        # Extract frequency range across all sites
        data_fmin, data_fmax = frequency_range(self.dos_dict)
        all_fmin, all_fmax = [data_fmin], [data_fmax]

        if fmin_phonon is None:
            self.fmin_phonon = min(all_fmin)
        else:
            self.fmin_phonon = float(fmin_phonon)
            print(f"Phonon frequency minimum  (user specified): {self.fmin_phonon:.2e} Hz")
        print(f"Phonon frequency minimum  (data extracted, at least settings.MIN_PHONON_FREQUENCY): {min(all_fmin):.2e} Hz")
        
        if fmax_phonon is None:
            self.fmax_phonon = max(all_fmax)
        else:
            self.fmax_phonon = float(fmax_phonon)
            print(f"Phonon frequency maximum  (user specified): {self.fmax_phonon:.2e} Hz")
        print(f"Phonon frequency maximum  (data extracted): {max(all_fmax):.2e} Hz")

        if min(all_fmin) < self.fmin_phonon or max(all_fmax) > self.fmax_phonon:
            print("warning: all frequencies outside of the user specified range will be ignored.")

        print(f"Pitch range: {self.fmin_pitch:.1f}-{self.fmax_pitch:.1f} Hz")
        if self.pitch_mapping == "octaves":
            print(f"Pitch mapping: octaves ({self.octaves_down} octaves down)")
            frequency_mapping.check_octaves((self.fmin_phonon, self.fmax_phonon), self.octaves_down)
        else:
            print(f"Pitch mapping: {self.pitch_mapping}")
        
    def _default_output_path(self, description):
        """settings.AUDIO_DIR/phonon_<mp_id or phonopy file name>_<description>.wav, creating the folder."""
        source = self.mp_id or Path(self.phonopy_filename).stem
        audio_dir = Path(settings.AUDIO_DIR)
        audio_dir.mkdir(parents=True, exist_ok=True)
        return audio_dir / f"phonon_{source}_{description}.wav"

    @property
    def mapping_args(self):
        """this sonifier's pitch mapping, as keyword arguments for the frequency_mapping functions."""
        return {"mapping": self.pitch_mapping, "phonon_range": (self.fmin_phonon, self.fmax_phonon),
                "pitch_range": (self.fmin_pitch, self.fmax_pitch), "octaves_down": self.octaves_down}

    def to_audible(self, phonon_freq_hz):
        """The audible frequency (Hz) that a phonon frequency (Hz) plays at. With a range mapping, frequencies
        outside the phonon range are first clipped to it, so every note stays inside the pitch range."""
        f = np.asarray(phonon_freq_hz, dtype=float)
        if self.pitch_mapping in frequency_mapping.RANGE_MAPPINGS:
            f = np.clip(f, self.fmin_phonon, self.fmax_phonon)
        result = frequency_mapping.to_audible(f, **self.mapping_args)
        return float(result) if np.ndim(result) == 0 else result

    def print_available_sites(self, temperature: Optional[float] = None):
        """Print information about available sites at an optionally specified temperature"""
        print(f"\nAvailable sites for {self.mp_id or self.phonopy_filename}:")
        print("="*80)
        
        for site in self.dos_dict['projection'].keys():
            site_data = self.dos_dict['projection'][site]
            
            if temperature is not None and 'thermal' in site_data['stats']:
                if str(temperature) in site_data['stats']['thermal']:
                    stats = site_data['stats']['thermal'][str(temperature)]
                    label = f"{int(temperature)}K"
                else:
                    stats = site_data['stats']['athermal']
                    label = "athermal"
            else:
                stats = site_data['stats']['athermal']
                label = "athermal"
            
            print(f"\n{site:>15} ({label})")
            for name, key in (("Band centre:", "band_centre"), ("Q25:", "quantile_25"), ("Q75:", "quantile_75")):
                f_audio = self.to_audible(stats[key])  # the pitch that synth and sampler play
                note, octave = frequency_mapping.frequency_to_note(f_audio)
                print(f"  {name:<13} {stats[key]:.2e} Hz → {f_audio:.1f} Hz ({note}{octave})")
            print(f"  IQR:          {stats['IQR']:.2e} Hz")
            print(f"  Integrated:   {stats['integrated_dos']:.2e}")
        
        print("\n" + "="*80)

    def get_site_stats(self,
                      site_name: str,
                      temperature: Optional[float] = None) -> Dict:

        # Get site data
        if site_name not in self.dos_dict['projection']:
            available = list(self.dos_dict['projection'].keys())
            raise ValueError(f"Site '{site_name}' not found. Available: {available}")
        
        site_data = self.dos_dict['projection'][site_name]
        
        # Get stats
        if temperature is not None:
            if 'thermal' not in site_data['stats']:
                raise ValueError("No thermal data")
            if str(temperature) not in site_data['stats']['thermal']:
                raise ValueError(f"Temperature {temperature}K not found")
            stats = site_data['stats']['thermal'][str(temperature)]
            
        else:
            stats = site_data['stats']['athermal']

        return stats
        
    @staticmethod
    def nearest_sample(target_hz, sample_notes):
        """The sample note (e.g. 'G#3') nearest in pitch to target_hz, and the shift in semitones from it."""
        notes = [n for n in sample_notes if n[-1].isdigit()]
        best = min(notes, key=lambda n: abs(np.log2(target_hz / frequency_mapping.note_name_to_frequency(n))))
        return best, float(12 * np.log2(target_hz / frequency_mapping.note_name_to_frequency(best)))

    def resample_spectrum(self, frequencies, densities, n_points=4096):
        """The DOS on an evenly spaced grid of audible frequencies, for the Strauss spectraliser.
        Returns (spectrum, (lowest, highest) audible frequency in Hz). Each point is the DOS at the phonon frequency
        that maps to it, times d(phonon frequency)/d(audible frequency) so that the total power is kept."""
        f_lo, f_hi = frequency_mapping.audible_window(**self.mapping_args)
        if self.pitch_mapping == "octaves":
            # no phonon range limit for octaves: cover all of the data, transposed
            f_lo, f_hi = frequency_mapping.phonon_to_audible_octaves(
                np.array([frequencies[frequencies > 0].min(), frequencies.max()]), self.octaves_down)
        f_audio = np.linspace(f_lo, f_hi, n_points)
        f_phonon = frequency_mapping.to_phonon(f_audio, **self.mapping_args)
        spectrum = np.interp(f_phonon, frequencies, densities, left=0.0, right=0.0)
        spectrum *= np.gradient(f_phonon, f_audio)
        return spectrum, (float(f_lo), float(f_hi))

    def spectraliser(self,
                     site_name: str = "total",
                     temperature: Optional[float] = None,
                     mapping: Optional[Union[str, callable]] = None) -> Sonification:
        """
        Sonify the projected or full density of states using an inverse fast fourier transform.
        
        Args:
            site_name: Site to sonify (e.g., 'Fe_2', 'O_6'); defaults to "total" (full) density of states.
            temperature: Temperature in K (defaults to None for athermal)
            mapping: Mapping to extract spectral features (defaults to None). Pre-defined functions can be specified, 
            or a lambda function can be passed as an argument (not supported by CLI).
        """
    
        score =  Score([[settings.BASE_NOTE]], self.duration)
        
        #set up spectralizer generator
        generator = Spectralizer()
        
        stats = self.get_site_stats(site_name, temperature)
        amplitudes = np.asarray(stats['densities'], dtype=float)

        if mapping is None:
            pass
    
        elif mapping == "amplify_large_densities":
            amplitudes = np.array([x**2 if x>(0.5*max(amplitudes)) else x for x in amplitudes]) # anything in the upper 50% of dos is squared
    
        elif callable(mapping)==True:
            amplitudes = amplitudes * [mapping(x) for x in range(len(amplitudes))]  # apply a lambda mapping 

        else:
            print("Mapping not recognised. Skipping.")
            
        # Strauss spreads the spectrum evenly (in Hz) between min_freq and max_freq, so resample the DOS onto an
        # evenly spaced grid of audible frequencies: each point takes the DOS at the phonon frequency that maps
        # there, so any pitch mapping can be used. Frequencies outside the phonon range are left out.
        f = np.asarray(self.dos_dict['projection'][site_name]['frequencies'], dtype=float)
        spectrum, (f_lo, f_hi) = self.resample_spectrum(f, amplitudes)
        if not np.any(spectrum > 0):
            raise ValueError(f"{site_name} has no density of states inside the phonon range "
                             f"{self.fmin_phonon:.2e}-{self.fmax_phonon:.2e} Hz")

        generator.modify_preset({'min_freq': f_lo,
                                 'max_freq': f_hi,
                                 'interpolation_type': "preserve_power",
                                 'equal_loudness_normalisation': True })

        # set up spectrum and choose some envelope parameters for fade-in and fade-out
        data = {'spectrum':[spectrum], 'pitch':[0],
                'volume_envelope/D':[0.9],
                'volume_envelope/S':[0.],
                'volume_envelope/A':[0.1]}

        # scale the spectrum values from 0 (smallest) to 1 (largest)
        mlims = {'spectrum': ('0%', '100%')}
        
        # set up source
        sources = Events(data.keys())
        sources.fromdict(data)
        sources.apply_mapping_functions(map_lims=mlims)
        
        # render and play sonification!
        soni = Sonification(score, sources, generator, settings.AUDIO_SYSTEM)

        return soni

    def sonify_site_sampler(self,
                            site_name: str,
                            sample_path: Optional[Union[str, Path]] = None,
                            temperature: Optional[float] = None) -> Sonification:
        """
        Sonify a single site with recorded samples (e.g. a choir), from settings.SAMPLES_DIR.
        
        Args:
            site_name: Site to sonify (e.g., 'Fe_2', 'O_6')
            sample_path: Directory of .wav samples named <folder>_<note>.wav (defaults to settings.SAMPLES_DIR)
            temperature: Temperature in K (None for athermal)
        """
        sample_path = sample_path or settings.SAMPLES_DIR
        if sample_path is None or not Path(sample_path).is_dir():
            raise FileNotFoundError(
                f"Samples not found{f' at {sample_path}' if sample_path else ''}. The Solitary Choir samples are not "
                "distributed with this package; download them and set settings.SAMPLES_DIR to the folder "
                "of .wav files (--samples on the command line, or samples in a yaml spec), "
                "or pass sample_path.")

        if temperature is not None:
            temp_label = f"{int(temperature)}K"

        else:
            temp_label = "athermal"
        
        stats = self.get_site_stats(site_name, temperature)
        
        band_centre_hz = stats['band_centre']
        
        print(f"\nSonifying: {site_name} ({temp_label})")
        print(f"  Band centre: {band_centre_hz:.2e} Hz")

        # Calculate volume using integrated dos
        if temperature is not None:
            all_integrated = [self.dos_dict['projection'][s]['stats']['thermal'][str(temperature)]['integrated_dos'] 
                            for s in self.dos_dict['projection'].keys()]
        else:
            all_integrated = [self.dos_dict['projection'][s]['stats']['athermal']['integrated_dos'] 
                            for s in self.dos_dict['projection'].keys()]
        rel_amplitude = stats['integrated_dos'] / max(all_integrated)
        volume = 0.1 + 0.8 * rel_amplitude
        print(f"  Volume: {volume:.2f} (from integrated dos)")

        # Create generator
        generator = Sampler(str(sample_path) + "/")

        generator.modify_preset({'note_length':self.duration,
                                 'volume_envelope': {'use':'off',
                            # A,D,R values in seconds, S sustain fraction from 0-1 that note
                            # will 'decay' to (after time A+D)
                            'A':0.1,    # ✏️ Time to fade in note to maximum volume, using 100 ms
                            'D':0.0,    # ✏️ Time to fall from maximum volume to sustained level (s), irrelevant while S is 1 
                            'S':1.,      # ✏️ fraction of maximum volume to sustain note at while held, 1 implies 100% 
                            'R':.2}}) # ✏️ Time to fade out once note is released, using 200 ms

        # play the sample nearest the target pitch, shifted by the remaining fraction of a semitone, so the
        # voice is barely stretched
        target_hz = self.to_audible(band_centre_hz)
        sample_note, shift = self.nearest_sample(target_hz, generator.samples.keys())
        print(f"  Pitch: {target_hz:.1f} Hz (sample {sample_note} {shift:+.2f} semitones)")

        # Create Score
        score = Score([[sample_note]], self.duration)

        # Set data and limits; pitch_shift is passed through unchanged (identical data and parameter limits)
        data = {'pitch': 0.,
                'pitch_shift': shift,
                'time': [0],
                'volume': volume}

        mlims = {'time': [0,self.duration+0.3],
                 'pitch_shift': SEMITONE_LIMITS,
                 'volume':[0,1]}

        # set up source
        sources = Objects(data.keys())
        sources.fromdict(data)
        sources.apply_mapping_functions(map_lims=mlims, param_lims={'pitch_shift': SEMITONE_LIMITS})

        soni = Sonification(score, sources, generator, settings.AUDIO_SYSTEM)
        
        return soni
        
    def sonify_site_synth(self,
                   site_name: str,
                   temperature: Optional[float] = None,
                   use_lfo: bool = False,
                   lfo_target: str = 'pitch') -> Sonification:
        """
        Sonify a single site using a synthesiser.
        
        Args:
            site_name: Site to sonify (e.g., 'Fe_2', 'O_6')
            temperature: Temperature in K (None for athermal)
            use_lfo: Add LFO modulation (vibrato/tremolo from IQR)
            lfo_target: 'pitch' (vibrato) or 'volume' (tremolo)
        """
        if temperature is not None:
            temp_label = f"{int(temperature)}K"

        else:
            temp_label = "athermal"
        
        stats = self.get_site_stats(site_name, temperature)
        
        band_centre_hz = stats['band_centre']
        iqr_hz = stats['IQR']
        
        print(f"\nSonifying: {site_name} ({temp_label})")
        print(f"  Band centre: {band_centre_hz:.2e} Hz")
        print(f"  IQR: {iqr_hz:.2e} Hz")
        
        # Create Score
        score = Score([[settings.BASE_NOTE]], self.duration)
        
        # Create Generator - use complete default
        generator = Synthesizer()
        
        # TODO: per-element timbres, e.g. a look-up table from element to synth preset mods
        generator.load_preset('pitch_mapper')
        
        # Add LFO if requested
        if use_lfo:
            # the IQR as a fraction of the material's frequency range (0-1): a wider spread of frequencies gives
            # a faster, deeper wobble
            iqr_fraction = min(iqr_hz / (self.fmax_phonon - self.fmin_phonon), 1.0)

            # LFO rate from IQR (1-5 Hz)
            lfo_freq = 1.0 + 4.0 * iqr_fraction

            # LFO depth from IQR
            depth_factor = iqr_fraction
            
            if lfo_target == 'pitch':
                lfo_amount = min(depth_factor * 12.0, 3.0)  # Max ±3 semitones
                preset_mods = {
                    'pitch_lfo': {
                        'use': True,
                        'freq': lfo_freq,
                        'amount': lfo_amount,
                        'wave': 'sine'
                    }
                }
                print(f"  Vibrato: {lfo_freq:.2f} Hz, ±{lfo_amount:.2f} semitones (from IQR)")
            else:
                lfo_amount = min(depth_factor * 3.0, 0.8)  # Max 60%
                preset_mods = {
                    'volume_lfo': {
                        'use': True,
                        'freq': lfo_freq,
                        'amount': lfo_amount,
                        'wave': 'sine'
                    }
                }
                print(f"  Tremolo: {lfo_freq:.2f} Hz, ±{lfo_amount:.2%} (from IQR)")
            
            generator.modify_preset(preset_mods)
        
        # Calculate parameters
        # TODO: might want to update this so it is temperature dependent.
        
        if temperature is not None:
            all_integrated = [self.dos_dict['projection'][s]['stats']['thermal'][str(temperature)]['integrated_dos'] 
                            for s in self.dos_dict['projection'].keys()]
        else:
            all_integrated = [self.dos_dict['projection'][s]['stats']['athermal']['integrated_dos'] 
                            for s in self.dos_dict['projection'].keys()]
        rel_amplitude = stats['integrated_dos'] / max(all_integrated)
        volume = 0.1 + 0.8 * rel_amplitude
        print(f"  Volume: {volume:.2f} (from integrated dos)")

        # the score is the base note, shifted up (or down) to the mapped pitch; pitch_shift is passed through
        # unchanged (identical data and parameter limits)
        target_hz = self.to_audible(band_centre_hz)
        shift = 12 * np.log2(target_hz / frequency_mapping.note_name_to_frequency(settings.BASE_NOTE))
        print(f"  Pitch: {target_hz:.1f} Hz ({shift:+.2f} semitones from {settings.BASE_NOTE})")

        mlims = {
            'pitch_shift': SEMITONE_LIMITS,
            'volume': [0,1.0]
        }

        plims={
            'pitch_shift': SEMITONE_LIMITS,
            'volume': [0,1]
        }

        # Create data dict
        datadict = {
            'pitch': 0.,
            'pitch_shift': np.array([shift, shift]),
            'volume': np.array([volume, volume]),
            'time_evo': np.array([0.0, self.duration])
        }
        
        sources = Objects(datadict.keys())
        sources.fromdict(datadict)
        sources.apply_mapping_functions(map_lims=mlims, param_lims=plims)
        
        # Create Sonification
        soni = Sonification(score, sources, generator, settings.AUDIO_SYSTEM)
        
        return soni


    def sonify_single_site(self,
                          site_name: str,
                          temperature: Optional[float] = None,
                          use_lfo: bool = False,
                          lfo_target: str = 'pitch',
                          output_path: str = None,
                          mapping: str = None,
                          mode: str = 'spectral') -> Sonification:
        """
        Sonify single site
        
        Args:
            site_name: Site name as a string
            temperature: Temperature in K
            output_path: Where to save
        """
        print(f"\n{'='*60}")
        print(f"Single site sonification: {self.mp_id or self.phonopy_filename}")
        print(f"Site: {site_name}")
        print(f"Duration: {self.duration}s")
        print(f"Temp: {temperature or 'athermal'}")
        print(f"Mode: {mode}")
        print(f"{'='*60}\n")

        if mode == 'spectral':
            soni = self.spectraliser(
                site_name,
                temperature=temperature,
                mapping=mapping
            )
            
        elif mode == 'synth':
            soni = self.sonify_site_synth(
                site_name,
                temperature=temperature,
                use_lfo=use_lfo,
                lfo_target=lfo_target
            )

        elif mode == 'sampler':
            soni = self.sonify_site_sampler(
                site_name,
                temperature=temperature
            )
        else: 
            raise AssertionError ("mode not recognised")
                    
        soni.render()

        # Save
        if output_path is None:
            temp_str = f"{int(temperature)}K" if temperature else "athermal"
            lfo_str = lfo_target if use_lfo else None
            mapping_str = mapping if mapping else None
            output_path = self._default_output_path(f"{temp_str}_{mode}_{lfo_str or mapping_str or ''}_{site_name}")
        soni.save(str(output_path))
        print(f"{'='*60}\n")

        return soni
    
    def sonify_multi_site(self,
                          site_configs: List[Dict],
                          temperature: Optional[float] = None,
                          use_lfo: bool = False,
                          lfo_target: str = 'pitch',
                          output_path: str = None,
                          mapping: str = None,
                          mode: str = 'spectral') -> Sonification:
        """
        Sonify multiple sites 
        
        Args:
            site_configs: List of dicts with 'site' key
            temperature: Temperature in K
            output_path: Where to save
        """
        print(f"\n{'='*60}")
        print(f"Multi-site sonification: {self.mp_id or self.phonopy_filename}")
        print(f"Duration: {self.duration}s")
        print(f"Sites: {len(site_configs)}")
        print(f"Temp: {temperature or 'athermal'}")
        print(f"Mode: {mode}")
        print(f"{'='*60}\n")

        soni_list = []
        site_name_list = []
        for config in site_configs:
            site = config['site']
            site_name_list.append(site)
            if mode == 'synth':
                soni_list.append(self.sonify_site_synth(site, 
                                                        temperature= temperature,
                                                        use_lfo = use_lfo,
                                                        lfo_target = lfo_target))
            elif mode == 'sampler':
                soni_list.append(self.sonify_site_sampler(site, 
                                                         temperature= temperature))
            elif mode == 'spectral':
                soni_list.append(self.spectraliser(site, 
                                                   temperature= temperature,
                                                   mapping=mapping))
            else:
                print('mode is not recognised')
                
        for i in range(1,len(soni_list)):
            soni_list[i-1].render()
            soni_list[i].out_channels = soni_list[i-1].out_channels

        joint_soni = soni_list[-1]
        joint_soni.render()

        # Save
        if output_path is None:
            temp_str = f"{int(temperature)}K" if temperature else "athermal"
            site_name_str = " ".join(site_name_list)
            lfo_str = lfo_target if use_lfo else None
            mapping_str = mapping if mapping else None
            output_path = self._default_output_path(f"{temp_str}_{mode}_{lfo_str or mapping_str or ''}_{site_name_str}")

        joint_soni.save(str(output_path))
        print(f"{'='*60}\n")
        
        return joint_soni
    
    def sonify_all_sites(self,
                          temperature: Optional[float] = None,
                          use_lfo: bool = False,
                          lfo_target: str = 'pitch',
                          output_path: str = None,
                          mapping: str = None,
                          mode: str = 'spectral') -> Sonification:
        """
        Convenience: sonify all sites (not the total dos)
        """
        sites = list(self.dos_dict['projection'].keys())
        sites.remove('total')
        
        site_configs = []
        for site in sites:
            site_configs.append({'site': site})
        
        return self.sonify_multi_site(
            site_configs=site_configs,
            temperature=temperature,
            output_path=output_path,
            use_lfo = use_lfo,
            lfo_target = lfo_target,
            mapping = mapping,
            mode = mode
        )

