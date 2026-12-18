"""Local subject-safe preprocessing of BrainWeb-derived PET and attenuation volumes.

Input data come from the external brainweb package; split/crop/normalization code is local.
See docs/CODE_PROVENANCE.md.
"""
import json
from pathlib import Path
import nibabel as nib
import numpy as np
import torch
from skimage.transform import resize
from torch.utils.data import Dataset


def prepare(cfg, root):
    image_size = int(cfg.get('image_size', 64))
    assert image_size > 0 and image_size % 4 == 0
    prepared_range = cfg.get('prepared_axial_range')
    if prepared_range is not None:
        assert len(prepared_range) == 2 and prepared_range[0] <= prepared_range[1]
    source = root / cfg['data_dir']
    files = sorted(source.glob('subject_*_PET.nii.gz'))
    subjects = [p.name.removesuffix('_PET.nii.gz') for p in files]
    assert len(subjects) == 20, f'Expected 20 PET subjects, found {len(subjects)}'
    assert all((source/f'{s}_uMap.nii.gz').exists() for s in subjects)
    rng = np.random.default_rng(cfg['seed'])
    subjects = list(rng.permutation(subjects))
    splits = {'train': subjects[:14], 'validation': subjects[14:17], 'test': subjects[17:]}
    assert len(set().union(*map(set, splits.values()))) == 20
    out = root/cfg.get('dataset_output_dir', 'results/flow_matching/dataset')
    out.mkdir(parents=True, exist_ok=True)
    manifest = {'seed': cfg['seed'], 'pet_scale': cfg['pet_scale'], 'image_size': image_size,
                'prepared_axial_range': prepared_range, 'splits': splits,
                'source': str(source), 'slices': []}
    for split, names in splits.items():
        (out/split).mkdir(exist_ok=True)
        for subject in names:
            pet_file = source/f'{subject}_PET.nii.gz'
            mu_file = source/f'{subject}_uMap.nii.gz'
            pnii, unii = nib.load(pet_file), nib.load(mu_file)
            assert pnii.shape == unii.shape and np.allclose(pnii.affine, unii.affine)
            pet = np.asarray(pnii.dataobj, dtype=np.float32)
            umap = np.asarray(unii.dataobj, dtype=np.float32)
            # One crop per subject, from union of PET and uMap foreground across all axial slices.
            mask = (pet > .01*pet.max()) | (umap > .05*umap.max())
            coords = np.argwhere(mask.any(axis=2))
            rmin,cmin = coords.min(axis=0); rmax,cmax = coords.max(axis=0)
            side = min(int(np.ceil(max(rmax-rmin+1,cmax-cmin+1)*1.2)), *pet.shape[:2])
            r0 = int(np.clip((rmin+rmax)//2-side//2,0,pet.shape[0]-side))
            c0 = int(np.clip((cmin+cmax)//2-side//2,0,pet.shape[1]-side))
            for z in range(pet.shape[2]):
                if prepared_range is not None and not (prepared_range[0] <= z <= prepared_range[1]):
                    continue
                raw = pet[r0:r0+side,c0:c0+side,z]
                if raw.max() <= 0 or np.count_nonzero(raw) < cfg['min_foreground_pixels']:
                    continue
                pet_resized = resize(raw,(image_size,image_size),order=1,preserve_range=True,anti_aliasing=True).astype(np.float32)
                umap_resized = resize(umap[r0:r0+side,c0:c0+side,z],(image_size,image_size),order=1,preserve_range=True,anti_aliasing=True).astype(np.float32)
                assert np.isfinite(pet_resized).all() and pet_resized.min() >= 0
                name = f'{subject}_slice_{z:03d}.npz'
                np.savez_compressed(out/split/name, pet=pet_resized/cfg['pet_scale'], umap=umap_resized)
                manifest['slices'].append({'subject':subject,'split':split,'slice_index':z,
                   'crop':[r0,c0,side], 'file':f'{split}/{name}',
                   'pet_file':str(pet_file),'umap_file':str(mu_file)})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    return manifest


class BrainWebPET(Dataset):
    def __init__(self, root, split, axial_range=None):
        self.root = Path(root)
        manifest = json.loads((self.root/'manifest.json').read_text())
        self.files = [self.root/e['file'] for e in manifest['slices']
                      if e['split']==split and (axial_range is None or axial_range[0] <= e['slice_index'] <= axial_range[1])]
        assert self.files
    def __len__(self): return len(self.files)
    def __getitem__(self, index):
        with np.load(self.files[index]) as a:
            pet = a['pet'].copy()
        return torch.from_numpy(2*pet[None]-1)


def to_activity(model_image, pet_scale=128.0):
    return ((model_image+1)/2*pet_scale).clamp_min(0)
