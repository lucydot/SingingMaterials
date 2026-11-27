import yaml
import itertools
import re
from pathlib import Path
from singingmaterials import settings
from singingmaterials.utilities import thz_to_hz
from singingmaterials.strauss_sonifier import StraussSonifier
from singingmaterials.strauss_mixer import start_mixing

KEY_MAP = {    # TO FIX: THIS IS USED FOR NAMING FILES BUT IS INCONSISTENT WITH CLI
  "mode": "m",
  "sites": "s",
  "temp": "T",
  "mapping": "map",
  "lfo": "lfo",
  "lfo_target": "lfo_tar",
  "duration": "dur",
  "mp_id" : "mp",
  "phonopy_filename" : "pf"
}

def run_spec(path: str):
    with open(path) as f:
        spec = yaml.safe_load(f)

    globals_cfg = spec.get("globals", {})
    sweeps = spec.get("sweeps", {})
    jobs = spec["jobs"]

    sweep_cases = list(expand_sweeps(sweeps)) or [{}]

    outputs = {}  
    job_order = [] 

    temp = globals_cfg.get("temp")
    duration = globals_cfg.get("duration")  # None: settings.DURATION
    # in THz, like the command line
    fmin_phonon = thz_to_hz(globals_cfg.get("fmin_phonon"), "fmin_phonon")
    fmax_phonon = thz_to_hz(globals_cfg.get("fmax_phonon"), "fmax_phonon")
    pitch_mapping = globals_cfg.get("pitch_mapping")  # None: settings.MAPPING
    if globals_cfg.get("samples") is not None:
        settings.SAMPLES_DIR = globals_cfg["samples"]
    octaves_down = globals_cfg.get("octaves_down")  # None: settings.OCTAVES_DOWN
    # data source can be given under globals or, as in older specs, at the top level
    mp_id = globals_cfg.get("mp_id", spec.get("mp_id"))
    phonopy_filename = globals_cfg.get("phonopy_filename", spec.get("phonopy_filename"))

    sonifier = StraussSonifier(
                mp_id=mp_id,
                phonopy_filename = phonopy_filename,
                duration=duration,
                temperatures=[temp] if temp is not None else None,
                fmin_phonon = fmin_phonon,
                fmax_phonon = fmax_phonon,
                pitch_mapping = pitch_mapping,
                octaves_down = octaves_down,
                )

    sonifier.print_available_sites(temperature=temp)

    for sweep in sweep_cases:
        for job in jobs:
            cfg = merge(globals_cfg, sweep, job, spec)

            # an output given in the spec is used as written; otherwise a name is made in settings.AUDIO_DIR
            output = cfg.get("output") or str(Path(settings.AUDIO_DIR) / build_filename(cfg))
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            overwrite = cfg.get("overwrite", False)
            output_path = Path(output)

            if output_path.exists() and not overwrite:
                print(f"Skipping existing: {output}")
            else:
                run_job(sonifier, cfg, output)
                
            job_name = job["name"]
            outputs[job_name] = output
            job_order.append(job_name)
             
    if "mix" in spec:
        start_mixing(outputs,job_order,spec)

def run_job(sonifier, cfg, output):
    mode = cfg["mode"]
    sites = cfg.get("sites")
    temp = cfg.get("temp")

    if sites == "all":
        return sonifier.sonify_all_sites(
            temperature=temp,
            output_path=output,
            mapping=cfg.get("mapping"),
            use_lfo=cfg.get("lfo", False),
            lfo_target=cfg.get("lfo_target", "pitch"),
            mode=mode
        )

    elif type(sites) is str:
        return sonifier.sonify_single_site(
            site_name=cfg["sites"],
            temperature=temp,
            output_path=output,
            mapping=cfg.get("mapping"),
            use_lfo=cfg.get("lfo", False),
            lfo_target=cfg.get("lfo_target", "pitch"),
            mode=mode
        )

    elif type(sites) is list:
        site_configs = [{"site": s} for s in cfg["sites"]]
        return sonifier.sonify_multi_site(
            site_configs=site_configs,
            temperature=temp,
            output_path=output,
            mapping=cfg.get("mapping"),
            use_lfo=cfg.get("lfo", False),
            lfo_target=cfg.get("lfo_target", "pitch"),
            mode=mode
        )

    else:
        raise ValueError("Job must specify single site, a lit of sites, or `all`")

def expand_sweeps(sweeps: dict):
    keys = sweeps.keys()
    values = sweeps.values()
    for combo in itertools.product(*values):
        yield dict(zip(keys, combo))

def merge(*dicts):
    out = {}
    for d in dicts:
        if d:
            out.update(d)
    return out
    
def sanitise(val):
    if val is None:
        return "none"
    return re.sub(r"[^a-zA-Z0-9._-]+", "", str(val))

def build_filename(cfg):
    parts = []

    for key in KEY_MAP:
        if key in cfg:
            v = cfg[key]
            if key == "temp" and v is not None:
                v = f"{v}K"
            parts.append(f"{key}-{sanitise(v)}")

    return "_".join(parts) + ".wav"

def main():
    import argparse
    parser = argparse.ArgumentParser(prog="phonon-strauss-yaml", description="Create and mix phonon DOS sonifications from a yaml spec")
    parser.add_argument('spec', help='Path to yaml spec file (see strauss_spec_example.yml)')
    args = parser.parse_args()
    run_spec(args.spec)

if __name__ == "__main__":
    main()
