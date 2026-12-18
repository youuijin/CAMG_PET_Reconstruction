"""Unconditional FM training adapted from the original 128x128 report recipe."""
import copy
import json
import math
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from .brainweb_data import BrainWebPET
from .unet import TimeUNet
from .euler import sample


def path_sample(x1):
    x0 = torch.randn_like(x1)
    t = torch.rand(x1.shape[0], device=x1.device, dtype=x1.dtype)
    t_image = t[:, None, None, None]
    return (1 - t_image) * x0 + t_image * x1, t, x1 - x0


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def make_grad_scaler(device, enabled):
    # PyTorch versions before the unified API expose the CUDA scaler separately.
    unified_scaler = getattr(getattr(torch, "amp", None), "GradScaler", None)
    if unified_scaler is not None:
        return unified_scaler(device.type, enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def _compatible_resume_config(saved, current):
    """Allow extending only the planned step count, never the training setup."""
    keys=set(saved)|set(current)
    return all(saved.get(k)==current.get(k) for k in keys if k!='target_steps') and (
        current['target_steps']>=saved['target_steps'])


def _dataset(cfg, root):
    dataset_root = root / cfg['dataset_output_dir']
    manifest_path = dataset_root / 'manifest.json'
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} is missing. Run prepare_training_data.py first.")
    manifest = json.loads(manifest_path.read_text())
    assert manifest['image_size'] == cfg['image_size'] == 128
    assert manifest['seed'] == cfg['seed'] and manifest['pet_scale'] == cfg['pet_scale']
    assert manifest['prepared_axial_range'] == cfg['axial_range'] == [40, 80]
    train = BrainWebPET(dataset_root, 'train', cfg['axial_range'])
    val = BrainWebPET(dataset_root, 'validation', cfg['axial_range'])
    test = BrainWebPET(dataset_root, 'test', cfg['axial_range'])
    assert (len(train), len(val), len(test)) == (574, 123, 123)
    split_sets = [set(manifest['splits'][s]) for s in ('train', 'validation', 'test')]
    assert all(not (split_sets[i] & split_sets[j]) for i in range(3) for j in range(i+1, 3))
    return dataset_root, train, val, manifest


@torch.no_grad()
def full_validation(model, truth, noise, timesteps, device, batch_size=8):
    model.eval()
    by_t = {}
    for tval in timesteps:
        velocity_sq = clean_sq = 0.0
        elements = 0
        for start in range(0, len(truth), batch_size):
            x1 = truth[start:start+batch_size].to(device)
            x0 = noise[start:start+batch_size].to(device)
            t = torch.full((len(x1),), float(tval), device=device)
            xt = (1-tval)*x0 + tval*x1
            velocity = model(xt, t)
            clean = xt + (1-tval)*velocity
            velocity_sq += (velocity-(x1-x0)).square().sum().item()
            clean_sq += (clean-x1).square().sum().item()
            elements += x1.numel()
        vmse = velocity_sq/elements
        cmse = clean_sq/elements
        by_t[str(tval)] = {'velocity_mse':vmse,'clean_mse':cmse,
                           'clean_psnr_db_range_2':10*math.log10(4/max(cmse,1e-12))}
    return {'by_t':by_t,
            'mean_velocity_mse':float(np.mean([x['velocity_mse'] for x in by_t.values()]))}


@torch.no_grad()
def save_snapshot(model, train_example, val_example, noise, cfg, path, step):
    model.eval()
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.7), constrained_layout=True)
    record = {'step':step,'t':0.5,'samples':{}}
    for row, (split, x1) in enumerate((('train',train_example),('validation',val_example))):
        x0 = noise[row:row+1]
        t = torch.full((1,),0.5,device=x1.device)
        xt = .5*x0 + .5*x1
        clean = model.estimate_clean(xt,t)
        generated = sample(model,x0,20)
        mse = F.mse_loss(clean,x1).item()
        record['samples'][split] = {'clean_mse_normalized':mse,
            'clean_psnr_db_range_2':10*math.log10(4/max(mse,1e-12))}
        for col,(title,tensor) in enumerate(zip(
            ('Gaussian x0','Path input xt','Clean estimate','GT PET','Unconditional sample'),
            (x0,xt,clean,x1,generated))):
            image = tensor[0,0].float().cpu().numpy()
            if col == 0:
                axes[row,col].imshow(np.rot90(image,k=-1),cmap='coolwarm',vmin=-3,vmax=3)
            else:
                activity=np.maximum((image+1)*cfg['pet_scale']/2,0)
                axes[row,col].imshow(np.rot90(activity,k=-1),cmap='magma',
                    norm=matplotlib.colors.PowerNorm(gamma=.55,vmin=0,vmax=cfg['pet_scale']))
            axes[row,col].axis('off')
            if row == 0: axes[row,col].set_title(title)
        axes[row,0].set_ylabel(split)
    fig.suptitle(f'128×128 EMA step {step} · fixed examples · t=0.5')
    fig.savefig(path,dpi=150,bbox_inches='tight')
    plt.close(fig)
    return record


def run(cfg, root, steps=None, resume=False, smoke=False):
    setup_started = time.perf_counter()
    root=Path(root)
    cfg=copy.deepcopy(cfg)
    assert cfg['image_size'] == 128
    device = torch.device(cfg['device'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Choose --device cpu for a small smoke run.')
    torch.set_num_threads(cfg.get('threads', 4))
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(cfg['seed'])
    dataset_root,train,val,manifest=_dataset(cfg,root)
    out=root/cfg['output_dir']
    out.mkdir(parents=True,exist_ok=True)
    _atomic_json(out/'config.json',cfg)
    train_tensor=torch.stack([train[i] for i in range(len(train))])
    val_tensor=torch.stack([val[i] for i in range(len(val))])
    assert train_tensor.shape==(574,1,128,128) and val_tensor.shape==(123,1,128,128)
    assert torch.isfinite(train_tensor).all() and torch.isfinite(val_tensor).all()
    assert train_tensor.min()>=-1 and val_tensor.min()>=-1
    if cfg.get('validation_limit') is not None:
        val_tensor = val_tensor[:cfg['validation_limit']]
    val_generator=torch.Generator().manual_seed(cfg['validation_noise_seed'])
    val_noise=torch.randn(val_tensor.shape,generator=val_generator)
    train_example=train_tensor[len(train)//2:len(train)//2+1].to(device)
    val_midpoint = len(val_tensor) // 2
    val_example=val_tensor[val_midpoint:val_midpoint+1].to(device)
    snapshot_generator=torch.Generator(device=device).manual_seed(cfg['snapshot_noise_seed'])
    snapshot_noise=torch.randn((2,1,128,128),device=device,generator=snapshot_generator)
    model=TimeUNet(cfg['base_channels']).to(device)
    ema=copy.deepcopy(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'])
    amp = device.type == 'cuda'
    amp_dtype = (torch.bfloat16 if amp and torch.cuda.is_bf16_supported()
                 else torch.float16 if amp else torch.bfloat16)
    scaler = make_grad_scaler(device, enabled=amp and amp_dtype == torch.float16)
    data_generator=torch.Generator().manual_seed(cfg['seed']+13)
    step0=0;best=float('inf');best_step=0;history=[];snapshots=[]
    latest=out/'latest.pt'
    if resume:
        assert latest.exists(), f'Resume checkpoint missing: {latest}'
        state=torch.load(latest,map_location=device,weights_only=False)
        assert _compatible_resume_config(state['config'],cfg)
        model.load_state_dict(state['model']);ema.load_state_dict(state['ema'])
        optimizer.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
        step0=state['step'];best=state['best_validation'];best_step=state['best_step']
        history=state['validation_history'];snapshots=state['snapshot_history']
        torch.set_rng_state(state['torch_rng'].cpu())
        if amp:
            torch.cuda.set_rng_state(state['cuda_rng'].cpu())
        data_generator.set_state(state['data_rng'].cpu())
    else:
        assert not latest.exists() and not (out/'best.pt').exists(), 'Output contains checkpoints; use --resume.'
    def save_checkpoint(path,step):
        torch.save({'model':model.state_dict(),'ema':ema.state_dict(),
            'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),
            'step':step,'best_validation':best,'best_step':best_step,
            'validation_history':history,'snapshot_history':snapshots,'config':cfg,
            'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state() if amp else None,
            'data_rng':data_generator.get_state()},path)
    target=int(steps or cfg['target_steps'])
    assert target>step0
    import csv
    timing_path = out / "training_steps.csv"
    if not timing_path.exists() or not resume:
        timing_path.write_text("step,batch_seconds,optimizer_seconds,train_loss\n")
    synchronize(device)
    started = time.perf_counter()
    for step in range(step0+1,target+1):
        synchronize(device)
        tick=time.perf_counter()
        indices=torch.randint(len(train_tensor),(cfg['batch_size'],),generator=data_generator)
        x1=train_tensor[indices].to(device)
        synchronize(device)
        prepared = time.perf_counter()
        xt,t,target_velocity=path_sample(x1)
        model.train();optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
            loss=F.mse_loss(model(xt,t),target_velocity)
        assert torch.isfinite(loss),f'Nonfinite loss at step {step}'
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip'])
        scaler.step(optimizer);scaler.update()
        with torch.no_grad():
            decay=min(cfg['ema_decay'],(1+step)/(10+step))
            for p,q in zip(model.parameters(),ema.parameters()):q.lerp_(p,1-decay)
        synchronize(device)
        done = time.perf_counter()
        with timing_path.open("a", newline="") as stream:
            csv.writer(stream).writerow([step, prepared - tick, done - prepared, float(loss.detach())])
        if step%cfg['progress_every']==0 or step==target:
            progress={'step':step,'target_steps':target,'train_velocity_mse':float(loss),
                'best_validation_mse':best,'best_step':best_step,
                'elapsed_seconds':time.perf_counter()-started,
                'step_seconds':done-tick,'device':str(device),
                'peak_gpu_memory_bytes':(torch.cuda.max_memory_allocated() if amp else 0)}
            _atomic_json(out/'progress.json',progress)
            with (out/'progress.log').open('a') as stream:
                stream.write(f"step={step}/{target} loss={float(loss):.6f} best_val={best:.6f} elapsed_s={progress['elapsed_seconds']:.1f}\n")
            print(f"step={step}/{target} loss={float(loss):.6f} elapsed_s={progress['elapsed_seconds']:.1f}",flush=True)
        if step%cfg['validation_every']==0 or step==target:
            metrics=full_validation(ema,val_tensor,val_noise,cfg['validation_timesteps'],device)
            history.append({'step':step,**metrics})
            _atomic_json(out/'validation_history.json',history)
            if metrics['mean_velocity_mse']<best:
                best=metrics['mean_velocity_mse'];best_step=step
                save_checkpoint(out/'best.pt',step)
            with (out/'progress.log').open('a') as stream:
                stream.write(f"step={step} full_val_mse={metrics['mean_velocity_mse']:.6f} best_step={best_step}\n")
        if step%cfg['snapshot_every']==0 or step==target:
            record=save_snapshot(ema,train_example,val_example,snapshot_noise,cfg,
                out/f'snapshot_step_{step:05d}.png',step)
            snapshots.append(record);_atomic_json(out/'snapshot_metrics.json',snapshots)
        if step%cfg['checkpoint_every']==0 or step==target:
            save_checkpoint(latest,step)
    report={'status':'completed','device':str(device),'visible_devices':str(torch.cuda.device_count()),
        'gpu_name':torch.cuda.get_device_name(device) if amp else None,'parameters':sum(p.numel() for p in model.parameters()),
        'target_steps':target,'best_step':best_step,'best_validation_mse':best,
        'setup_seconds':started-setup_started,'elapsed_seconds':time.perf_counter()-started,
        'peak_gpu_memory_bytes':(torch.cuda.max_memory_allocated() if amp else 0),
        'train_slices':len(train),'validation_slices':len(val_tensor),
        'test_slices':sum(e['split']=='test' for e in manifest['slices']),
        'dataset_root':str(dataset_root),
        'environment':{'python':platform.python_version(),'torch':torch.__version__}}
    _atomic_json(out/'report.json',report)
    return report
