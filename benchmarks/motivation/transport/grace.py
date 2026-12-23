"""Single-reconstruction GRACE for the independent one-step wall-clock experiment.

The on-wire latents define both references. Canonical strides matter to cuDNN
and Inductor, in particular for the FP32 hyperprior in different processes.
"""

import hashlib

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.baselines import grace_webrtc as gw


def prediction(model, ref, motion):
    decoded = model.mvDecoder(motion.contiguous())
    if model.scale_factor != 1:
        decoded = F.interpolate(decoded, scale_factor=1 / model.scale_factor, mode="bicubic")
    return model.motioncompensation(ref.contiguous(), decoded)[0]


def reconstruct(model, pred, res):
    residual = model.resDecoder(model.unround_values(res.contiguous()))
    return (pred + residual).clamp_(0, 1).half().contiguous()


def sigma_from(model, z):
    return model.respriorDecoder(z.contiguous()).clamp_(1e-5, 1e5).contiguous()


class Grace(gw.GraceModelBank):
    def __init__(self, *, compiled=True):
        super().__init__(compile_models=compiled)
        self.grid_hash = self.init_grid()
        self.verify_history = None
        self.last_reference = None
        self.repredictions = 0
        self.reconstructions = 0

    @torch.no_grad()
    def init_grid(self):
        # Without priming, TX first calls torch_warp inside compiled opticFlow while RX
        # initializes its cached half-precision linspace in eager mode. Those grids differ.
        from grace.subnet.endecoder import Backward_tensorGrid, torch_warp

        grids = {}
        for factor in (1, 2, 4, 8):
            shape = 1088 // factor, 1920 // factor
            ref = torch.zeros(1, 3, *shape, dtype=torch.float16, device=self.device)
            flow = torch.zeros_like(ref[:, :2])
            torch_warp(ref, flow)
            grid = Backward_tensorGrid[ref.device.index][str(flow.size())]
            grids[str(factor)] = hashlib.sha256(grid.cpu().numpy().tobytes()).hexdigest()
        return grids

    @torch.no_grad()
    def encode_p(self, model_idx, cur_pad, ref_pad):
        m = self.models[model_idx]
        flow = m.opticFlow(cur_pad.contiguous(), ref_pad.contiguous())
        if m.scale_factor != 1:
            flow = F.interpolate(flow, scale_factor=m.scale_factor, mode="bicubic")
        motion = m.mvEncoder(flow).round().contiguous()
        pred = prediction(m, ref_pad, motion)
        res = m.round_values(m.resEncoder(cur_pad - pred)).contiguous()
        z = m.respriorEncoder(res.float()).round().clamp_(-127, 127).contiguous()
        sigma = sigma_from(m, z)
        # Same mask and clipping as the rANS path. Preserve the original residual analysis
        # even in the rare case where it used a motion vector outside the wire range.
        res = torch.where(sigma >= gw.RES_SKIP_SIGMA, res.clamp(-127, 127), 0)
        raw = motion.float().cpu().numpy()
        mv = np.clip(raw, -127, 127)
        if not np.array_equal(mv, raw):
            self.repredictions += 1
            pred = prediction(m, ref_pad, motion.clamp(-127, 127))
        payload = mv, z.cpu().numpy(), res.float().cpu().numpy(), sigma.cpu().numpy()
        self.reconstructions += 1
        # Overlap the only residual synthesis with TX packet coding, sync before e.
        return *payload, reconstruct(m, pred, res)

    @torch.no_grad()
    def decode_p(self, model_idx, ref_pad, mv_np, res_np):
        model = self.models[model_idx]
        mv = torch.as_tensor(mv_np, device=self.device, dtype=torch.float16)
        res = torch.as_tensor(res_np, device=self.device, dtype=torch.float16)
        out = reconstruct(model, prediction(model, ref_pad, mv), res)
        self.last_reference = out
        if self.verify_history is not None:
            self.verify_history.append(out)
        return out

    @torch.no_grad()
    def sigma_from_z(self, model_idx, z_np):
        z = torch.as_tensor(z_np, device=self.device, dtype=torch.float32)
        return sigma_from(self.models[model_idx], z).cpu().numpy()
