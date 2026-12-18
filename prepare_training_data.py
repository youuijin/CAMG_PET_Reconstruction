#!/usr/bin/env python3
"""Fetch BrainWeb anatomical phantoms and prepare the report's 128x128 PET splits."""
import argparse
import json
import shutil
import struct
import time
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
SUBJECTS = "04 05 06 18 20 38 41 42 43 44 45 46 47 48 49 50 51 52 53 54".split()
RAW_BYTES = 362 * 434 * 362 * 2
SPLIT_COUNTS = {"train": 574, "validation": 123, "test": 123}


def valid_raw(path):
    if not path.is_file() or path.stat().st_size < 18:
        return False
    with path.open("rb") as source:
        if source.read(2) != b"\x1f\x8b":
            return False
        source.seek(-4, 2)
        return struct.unpack("<I", source.read(4))[0] == RAW_BYTES


def download(raw_dir):
    raw_dir.mkdir(parents=True, exist_ok=True)
    for subject in SUBJECTS:
        file = raw_dir / f"subject_{subject}.bin.gz"
        if valid_raw(file):
            continue
        url = (
            "https://brainweb.bic.mni.mcgill.ca/cgi/brainweb1"
            f"?do_download_alias=subject{subject}_crisp&format_value=raw_short"
            "&zip_value=gnuzip&download_for_real=%5BStart+download%21%5D"
        )
        partial = file.with_suffix(".gz.part")
        print(f"Downloading {file.name}", flush=True)
        try:
            with urlopen(Request(url, headers={"User-Agent": "PET-CAMG-reproduction/1.0"}),
                         timeout=90) as source, partial.open("wb") as sink:
                shutil.copyfileobj(source, sink)
            if not valid_raw(partial):
                raise ValueError(f"BrainWeb returned an invalid compressed phantom for subject {subject}.")
            partial.replace(file)
        finally:
            partial.unlink(missing_ok=True)


def simulate(raw_dir, nifti_dir):
    try:
        import brainweb
        import nibabel as nib
        import numpy as np
    except ImportError as exc:
        raise SystemExit("Install requirements-training.txt to simulate FDG volumes.") from exc

    nifti_dir.mkdir(parents=True, exist_ok=True)
    affine = np.diag([2., 2., 2., 1.])
    for subject in SUBJECTS:
        paths = {key: nifti_dir / f"subject_{subject}_{key}.nii.gz" for key in ("PET", "uMap")}
        if all(p.is_file() for p in paths.values()):
            continue
        print(f"Simulating FDG PET for subject {subject}", flush=True)
        brainweb.seed(1337 + int(subject))
        with brainweb.get_mmr_fromfile(
            str(raw_dir / f"subject_{subject}.bin.gz"), petNoise=0, PetClass=brainweb.FDG,
        ) as volume:
            for key, path in paths.items():
                data = np.transpose(np.asarray(volume[key], dtype=np.float32), (2, 1, 0))
                nib.save(nib.Nifti1Image(data, affine), path)


def check_prepared(path):
    manifest = json.loads((path / "manifest.json").read_text())
    entries = manifest["slices"]
    counts = dict(Counter(row["split"] for row in entries))
    if counts != SPLIT_COUNTS or manifest["image_size"] != 128:
        raise ValueError(f"Unexpected dataset split or resolution: {counts}, {manifest['image_size']}")
    missing = [row["file"] for row in entries if not (path / row["file"]).is_file()]
    if missing:
        raise FileNotFoundError(f"Prepared dataset is missing {len(missing)} slices, e.g. {missing[0]}.")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/brainweb_original")
    parser.add_argument("--nifti-dir", type=Path, help="Reuse an existing directory of paired PET/uMap NIfTIs.")
    parser.add_argument("--from-prepared", type=Path, help="Copy existing prepared 128x128 PET splits.")
    parser.add_argument("--out", type=Path, default=ROOT / "data/prepared")
    parser.add_argument("--download-only", action="store_true", help="Fetch raw BrainWeb phantoms only.")
    args = parser.parse_args()
    if args.download_only and (args.from_prepared or args.nifti_dir):
        parser.error("--download-only cannot be combined with --from-prepared or --nifti-dir.")
    if args.from_prepared and args.nifti_dir:
        parser.error("Choose one reusable data source.")
    if (args.out / "manifest.json").exists() and not args.download_only:
        check_prepared(args.out)
        print(f"Prepared data already available at {args.out}")
        return

    timing = {}
    started = time.perf_counter()
    if args.from_prepared:
        manifest = check_prepared(args.from_prepared)
        for row in manifest["slices"]:
            relative = row["file"]
            target = args.out / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.from_prepared / relative, target)
            row.pop("pet_file", None)
            row.pop("umap_file", None)
        manifest["source"] = "reused prepared BrainWeb PET"
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    else:
        if not args.nifti_dir:
            download(args.raw_dir)
            timing["download_or_cache_seconds"] = time.perf_counter() - started
        if args.download_only:
            print(f"Raw BrainWeb phantoms ready at {args.raw_dir}; {timing}")
            return
        nifti_dir = args.nifti_dir or ROOT / "data/brainweb_simulated"
        if not args.nifti_dir:
            tick = time.perf_counter()
            simulate(args.raw_dir, nifti_dir)
            timing["simulation_or_cache_seconds"] = time.perf_counter() - tick
        from camg.brainweb_data import prepare

        tick = time.perf_counter()
        prepare({"data_dir": nifti_dir.resolve(), "dataset_output_dir": args.out.resolve(),
                 "seed": 2027, "image_size": 128, "prepared_axial_range": [40, 80],
                 "pet_scale": 128., "min_foreground_pixels": 100}, ROOT)
        timing["prepare_seconds"] = time.perf_counter() - tick

    check_prepared(args.out)
    timing["total_seconds"] = time.perf_counter() - started
    timing["slices"] = SPLIT_COUNTS
    (args.out / "setup_timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    print(f"Prepared data at {args.out}: {SPLIT_COUNTS}; {timing}")


if __name__ == "__main__":
    main()
