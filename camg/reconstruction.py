"""PET projector, MLEM, and RMS-normalized guidance for the report."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.transform import iradon
from torch import nn
from torch.nn import functional as F

from .unet import TimeUNet

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
SHAPE = (192, 60)
IMAGE_SHAPE = (128, 128)
COUNTS = {"full": 500_000, "20pct": 100_000, "5pct": 25_000}
SEEDS = (101, 202, 303)
STEPS = 30
ITERATIONS = (5, 10, 20, 50, 100, 200)
STRENGTHS = (.003, .01, .03, .06, .1)
SCHEDULES = ("constant", "early")
METRICS = ("psnr", "ssim", "nmse", "roi_mean_bias_percent", "sinogram_residual_rmse")


class ConditionalTimeUNet(nn.Module):
    """The saved conditional weights use an FBP channel and a log-count channel."""

    def __init__(self, base):
        super().__init__()
        self.net = TimeUNet(base)
        self.net.stem = nn.Conv2d(3, base, 3, padding=1)

    def forward(self, x, t, condition):
        return self.net(torch.cat((x, condition), dim=1), t)


@dataclass(frozen=True)
class Measurement:
    gt: np.ndarray
    counts: np.ndarray
    expected: np.ndarray
    scale: float
    pixel_cm: float
    background: float = 0.

    @classmethod
    def read(cls, path):
        with np.load(path, allow_pickle=False) as data:
            expected_key = "expected" if "expected" in data else "true_expectation"
            background = float(data["random_expectation"].flat[0]) if "random_expectation" in data else 0.
            return cls(data["gt"], data["counts"].reshape(SHAPE),
                       data[expected_key].reshape(SHAPE), float(data["scale"]),
                       float(data["pixel_cm"]), background)


def weights(schedule):
    t = np.arange(STEPS) / STEPS
    w = np.ones(STEPS) if schedule == "constant" else 2 * (1 - t)
    return w * STEPS / w.sum()


class Reconstructor:
    def __init__(self, device, conditional=True, fm_checkpoint=None, cfm_checkpoint=None):
        self.device = torch.device(device)
        self.matrix = sparse.load_npz(ASSETS / "projector.npz").tocsr()
        coo = self.matrix.tocoo()
        indices = torch.as_tensor(np.stack((coo.row, coo.col)), dtype=torch.long, device=device)
        self.projector = torch.sparse_coo_tensor(
            indices, coo.data, coo.shape, dtype=torch.float32, device=device
        ).coalesce()
        self.transpose = self.projector.transpose(0, 1).coalesce()
        self.unconditional = self.load_model("unconditional", TimeUNet, fm_checkpoint)
        self.conditional = self.load_model(
            "conditional", ConditionalTimeUNet, cfm_checkpoint
        ) if conditional else None

    def load_model(self, name, model_type, checkpoint):
        weights_file = checkpoint or ASSETS / "models" / f"{name}.pt"
        payload = torch.load(weights_file, map_location="cpu", weights_only=True)
        base = payload.get("base_channels", payload.get("config", {}).get("base_channels", 32))
        model = model_type(base).to(self.device)
        state = payload.get("state_dict")
        if state is None:
            state = payload["ema"] if name == "unconditional" and "ema" in payload else payload["model"]
        model.load_state_dict(state, strict=True)
        return model.requires_grad_(False).eval()

    def condition(self, measurement, expected_count):
        theta = np.linspace(0, 180, SHAPE[1], endpoint=False)
        counts = measurement.counts / (measurement.scale * measurement.pixel_cm)
        fbp = iradon(counts, theta=theta, output_size=IMAGE_SHAPE[0],
                     filter_name="ramp", circle=False, preserve_range=True)
        fbp = np.clip(fbp / 128, 0, 1).astype(np.float32) * 2 - 1
        log_count = 2 * np.log1p(expected_count) / np.log1p(max(COUNTS.values())) - 1
        count_channel = np.full(IMAGE_SHAPE, log_count, dtype=np.float32)
        return torch.from_numpy(np.stack((fbp, count_channel)))[None].to(self.device)

    @torch.no_grad()
    def mlem(self, measurement, iterations, background=0.):
        y = torch.tensor(measurement.counts, dtype=torch.float32, device=self.device).reshape(-1, 1)
        scale = measurement.scale * measurement.pixel_cm
        sensitivity = scale * torch.sparse.mm(self.transpose, torch.ones_like(y))
        x = torch.full_like(sensitivity, float(y.sum() / sensitivity.sum()))
        results = {}
        for i in range(1, max(iterations) + 1):
            prediction = scale * torch.sparse.mm(self.projector, x) + background
            back = scale * torch.sparse.mm(self.transpose, y / (prediction + 1e-8))
            x = torch.where(sensitivity > 0, x * back / sensitivity.clamp_min(1e-12), 0.)
            if i in iterations:
                results[i] = x.reshape(IMAGE_SHAPE).cpu().numpy()
        return results

    def flow(self, measurement, seed, schedule, strength, condition=None,
             background=0., matched_comparison=False):
        generator = torch.Generator(device=self.device).manual_seed(seed)
        state = torch.randn((1, 1, *IMAGE_SHAPE), generator=generator, device=self.device)
        y = torch.tensor(measurement.counts, dtype=torch.float32, device=self.device).reshape(-1, 1)
        variance = max(float(measurement.expected.mean()), 1.)
        for i, w in enumerate(weights(schedule)):
            state = state.detach().requires_grad_(strength != 0)
            t = torch.full((1,), i / STEPS, device=self.device)
            velocity = (self.unconditional(state, t) if condition is None
                        else self.conditional(state, t, condition))
            if strength:
                clean = state + (1 - i / STEPS) * velocity
                activity = F.softplus((clean + 1) * 64)
                projection = torch.sparse.mm(self.projector, activity.reshape(-1, 1))
                if matched_comparison:
                    expected = (measurement.scale * measurement.pixel_cm) * projection + background
                else:
                    expected = (measurement.scale * (projection * measurement.pixel_cm)
                                + background).clamp_min(1e-6)
                loss = (0.5 * (y - expected).square() / variance).mean()
                gradient, = torch.autograd.grad(loss, state)
                rms = gradient.square().mean().sqrt()
                normalized = gradient / rms.clamp_min(1e-12)
                if matched_comparison:
                    normalized = normalized * min(1., 2. / max(float(normalized.square().mean().sqrt()), 1e-12))
                with torch.no_grad():
                    state = state + velocity / STEPS - strength * float(w) * normalized
            else:
                state = state + velocity / STEPS
        image = ((state[0, 0] + 1) * 64).clamp_min(0).detach().cpu().numpy()
        if not np.isfinite(image).all():
            raise FloatingPointError("Reconstruction contains nonfinite values.")
        return image

    def metrics(self, measurement, image):
        gt = measurement.gt
        roi = gt > 64
        rate = (measurement.scale * measurement.pixel_cm
                * (self.matrix @ image.ravel())).reshape(SHAPE) + measurement.background
        return {
            "psnr": peak_signal_noise_ratio(gt, image, data_range=128),
            "ssim": structural_similarity(gt, image, data_range=128),
            "nmse": float(((image - gt) ** 2).sum() / (gt ** 2).sum()),
            "roi_mean_bias_percent": float(100 * (image[roi].mean() / gt[roi].mean() - 1)),
            "sinogram_residual_rmse": float(np.sqrt(((measurement.counts - rate) ** 2).mean())),
        }
