"""Plan F: PolarVLM-style Dual-SigLIP Polarization Branch for LeRobot 0.7.0 SmolVLAPolicy.

Never edits installed `lerobot`. Supports two modes under one unified wrapper:
  - `mode="shared_4th_cam"`  (F2): feeds polar image through the frozen shared RGB SigLIP + connector (0 new vision params).
  - `mode="separate_branch"` (F3, F4): dedicated trainable copy of pretrained SigLIP + connector + LayerNorm + learnable scale,
    trained in two stages (Stage 1: patch_embedding + position_embedding + connector + norm + scale;
    Stage 2: pure-PyTorch LoRA on self_attn {q_proj, k_proj, v_proj, out_proj} + connector + norm + scale),
    while the RGB SigLIP + connector and SmolVLM text_model stay 100% frozen throughout.

Verified module names on installed `SmolVLM2-500M-Video-Instruct`:
  - `vision_model` (86.43M params): `embeddings.{patch_embedding, position_embedding}`,
    `encoder.layers[0..11].self_attn.{q_proj, k_proj, v_proj, out_proj}`
  - `connector` (11.80M params): `modality_projection`
"""
from __future__ import annotations

import copy
import json
import math
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from polgrasp.polarvlm import POLAR_BRANCH_KEY


@dataclass
class PolarVLMConfig:
    mode: str = "separate_branch"  # "shared_4th_cam" | "separate_branch"
    condition: str = "F3"
    image_size: tuple[int, int] = (512, 512)  # (H, W)
    vlm_hidden_size: int = 960
    lora_r: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    lora_targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj")
    stage: int = 1  # 1 or 2 (ignored when mode=="shared_4th_cam")
    gradient_checkpointing: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["image_size"] = list(self.image_size)
        d["lora_targets"] = list(self.lora_targets)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PolarVLMConfig":
        return cls(
            mode=str(d["mode"]),
            condition=str(d.get("condition", "F3")),
            image_size=(int(d["image_size"][0]), int(d["image_size"][1])),
            vlm_hidden_size=int(d.get("vlm_hidden_size", 960)),
            lora_r=int(d.get("lora_r", 16)),
            lora_alpha=float(d.get("lora_alpha", 32.0)),
            lora_dropout=float(d.get("lora_dropout", 0.05)),
            lora_targets=tuple(str(x) for x in d.get("lora_targets", ("q_proj", "k_proj", "v_proj", "out_proj"))),
            stage=int(d.get("stage", 1)),
            gradient_checkpointing=bool(d.get("gradient_checkpointing", False)),
        )


def prepare_polar_image_for_siglip(
    pol_img_01: Tensor,
    target_hw: tuple[int, int] = (512, 512),
) -> Tensor:
    """Convert `prod_v2` polar_pol `(B, 3, H, W)` in `[0, 1]` into aspect-preserved `(B, 3, 512, 512)` with exact 0.0 pad.

    Channel semantics of `prod_v2` `polar_pol`:
      - ch0 = DoLP in [0, 1]              -> kept in [0, 1] (zero-padded outside image box)
      - ch1 = 0.5*sin(2*theta) + 0.5      -> mapped to sin(2*theta) in [-1, 1] (zero-padded to exact 0.0)
      - ch2 = 0.5*cos(2*theta) + 0.5      -> mapped to cos(2*theta) in [-1, 1] (zero-padded to exact 0.0)
    Padding is applied AFTER channel scaling so padded pixels are exact 0.0 (not -1.0!).
    """
    x = pol_img_01[:, -1] if pol_img_01.ndim == 5 else pol_img_01
    if x.dtype == torch.uint8:
        x = x.to(torch.float32) / 255.0
    else:
        x = x.to(torch.float32)

    b, c, h, w = x.shape
    if c != 3:
        raise ValueError(f"Expected 3-channel polar image, got shape {tuple(x.shape)}")

    # Scale channels BEFORE padding so zero-pad means neutral 0.0 across all 3 channels
    ch0 = x[:, 0:1]                 # DoLP in [0, 1]
    ch12 = x[:, 1:3] * 2.0 - 1.0    # sin(2theta), cos(2theta) in [-1, 1]
    scaled = torch.cat([ch0, ch12], dim=1)

    th, tw = int(target_hw[0]), int(target_hw[1])
    ratio = max(w / tw, h / th)
    rh = max(1, int(round(h / ratio)))
    rw = max(1, int(round(w / ratio)))
    resized = F.interpolate(scaled, size=(rh, rw), mode="bilinear", align_corners=False)

    pad_left = max(0, tw - rw)
    pad_top = max(0, th - rh)
    # Match SmolVLA's left/top zero padding convention (`resize_with_pad`) with exact 0.0 pad value
    return F.pad(resized, (pad_left, 0, pad_top, 0), mode="constant", value=0.0)


class LoRALinear(nn.Module):
    """Pure-PyTorch zero-init LoRA wrapper around `nn.Linear` (avoids PEFT `adapter_config.json` conflicts)."""

    def __init__(self, base_linear: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(max(r, 1))
        self.drop = nn.Dropout(p=float(dropout)) if float(dropout) > 0.0 else nn.Identity()

        in_f = base_linear.in_features
        out_f = base_linear.out_features
        dev = base_linear.weight.device
        dt = base_linear.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((self.r, in_f), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((out_f, self.r), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        base_out = self.base(x)
        dx = self.drop(x).to(dtype=self.lora_A.dtype)
        lora_out = F.linear(F.linear(dx, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out.to(dtype=base_out.dtype)


class PolarSigLIPBranch(nn.Module):
    """Separate trainable copy of pretrained SmolVLM2 SigLIP + connector + LayerNorm + learnable scale."""

    def __init__(self, vlm_model: Any, cfg: PolarVLMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.vision_model = copy.deepcopy(vlm_model.vision_model)
        self.connector = copy.deepcopy(vlm_model.connector)
        self.norm = nn.LayerNorm(int(cfg.vlm_hidden_size))
        self.scale = nn.Parameter(torch.tensor(math.sqrt(float(cfg.vlm_hidden_size)), dtype=torch.float32))
        self.lora_attached = False
        self.current_stage = 1

        if cfg.gradient_checkpointing and hasattr(self.vision_model, "gradient_checkpointing_enable"):
            self.vision_model.gradient_checkpointing_enable()

        self.set_stage(int(cfg.stage))

    def _attach_lora_if_needed(self) -> None:
        if self.lora_attached:
            return
        targets = set(self.cfg.lora_targets)
        n_wrapped = 0
        for layer in self.vision_model.encoder.layers:
            attn = layer.self_attn
            for name in targets:
                if hasattr(attn, name):
                    mod = getattr(attn, name)
                    if isinstance(mod, nn.Linear):
                        setattr(
                            attn,
                            name,
                            LoRALinear(
                                mod,
                                r=self.cfg.lora_r,
                                alpha=self.cfg.lora_alpha,
                                dropout=self.cfg.lora_dropout,
                            ),
                        )
                        n_wrapped += 1
        if n_wrapped == 0:
            raise RuntimeError(f"No attention Linear layers matched lora_targets={sorted(targets)}")
        self.lora_attached = True

    def set_stage(self, stage: int) -> None:
        """Configure trainable parameters for PolarVLM Stage 1 or Stage 2."""
        st = int(stage)
        if st not in (1, 2):
            raise ValueError(f"PolarVLM stage must be 1 or 2, got {stage}")

        # Freeze everything in polar branch first
        for p in self.parameters():
            p.requires_grad = False

        if st == 1:
            # Stage 1: patch_embedding, position_embedding, connector, norm, scale
            for p in self.vision_model.embeddings.parameters():
                p.requires_grad = True
            for p in self.connector.parameters():
                p.requires_grad = True
            for p in self.norm.parameters():
                p.requires_grad = True
            self.scale.requires_grad = True
        else:
            # Stage 2: attach LoRA on attention layers; train LoRA + connector + norm + scale (embeddings frozen)
            self._attach_lora_if_needed()
            for mod in self.vision_model.modules():
                if isinstance(mod, LoRALinear):
                    mod.lora_A.requires_grad = True
                    mod.lora_B.requires_grad = True
            for p in self.connector.parameters():
                p.requires_grad = True
            for p in self.norm.parameters():
                p.requires_grad = True
            self.scale.requires_grad = True

        self.current_stage = st
        self.cfg.stage = st

    def forward(self, pol_img_01: Tensor) -> Tensor:
        pixel_values = prepare_polar_image_for_siglip(pol_img_01, target_hw=self.cfg.image_size)
        vm_dtype = next(self.vision_model.parameters()).dtype
        hidden = self.vision_model(
            pixel_values=pixel_values.to(dtype=vm_dtype),
            patch_attention_mask=None,
        ).last_hidden_state
        tokens = self.connector(hidden)
        tokens_f = self.norm(tokens.float()) * self.scale.float()
        return tokens_f.to(dtype=tokens.dtype)


class SmolVLAPolarVLMPolicy(nn.Module):
    """Unified Plan F policy wrapper for `F2` (shared 4th cam) and `F3`/`F4` (PolarVLM separate SigLIP branch)."""

    def __init__(self, base_policy: Any, polar_cfg: PolarVLMConfig) -> None:
        super().__init__()
        self.base_policy = base_policy
        self.polar_cfg = polar_cfg
        self.config = base_policy.config
        self.condition = str(polar_cfg.condition)

        vlm_hidden = int(base_policy.model.vlm_with_expert.config.text_config.hidden_size)
        self.polar_cfg.vlm_hidden_size = vlm_hidden

        if polar_cfg.mode == "separate_branch":
            self.polar_branch: PolarSigLIPBranch | None = PolarSigLIPBranch(
                base_policy.model.vlm_with_expert.get_vlm_model(),
                polar_cfg,
            )
        elif polar_cfg.mode == "shared_4th_cam":
            self.polar_branch = None
        else:
            raise ValueError(f"Unknown PolarVLM mode: {polar_cfg.mode!r}")

        self._enforce_freeze_rules()
        self.reset()

    def _enforce_freeze_rules(self) -> None:
        """Keep RGB SigLIP + connector and SmolVLM text_model 100% frozen at all times."""
        vwe = self.base_policy.model.vlm_with_expert
        vwe.freeze_vision_encoder = True
        vwe.train_expert_only = True
        vwe.set_requires_grad()
        self.base_policy.config.freeze_vision_encoder = True
        self.base_policy.config.train_expert_only = True
        self.base_policy.model.set_requires_grad()

    def set_stage(self, stage: int) -> None:
        if self.polar_branch is not None:
            self.polar_branch.set_stage(stage)
        self._enforce_freeze_rules()

    def train(self, mode: bool = True) -> "SmolVLAPolarVLMPolicy":
        super().train(mode)
        self.base_policy.model.vlm_with_expert.train(mode)
        return self

    def reset(self) -> None:
        self.base_policy.reset()
        self._action_queue: deque[Tensor] = deque(maxlen=int(self.config.n_action_steps))

    @torch.no_grad()
    def calibrate_scale(self, rgb_batch_01: Tensor) -> float:
        """Set `polar_branch.scale` to match the per-element RMS norm of frozen RGB SigLIP tokens."""
        if self.polar_branch is None:
            return 0.0
        model = self.base_policy.model
        vwe = model.vlm_with_expert
        rgb_in = rgb_batch_01
        if rgb_in.dtype == torch.uint8:
            rgb_in = rgb_in.float() / 255.0
        # Match prepare_images resize + [-1, 1] scaling
        from lerobot.policies.common.vla_utils import resize_with_pad

        if self.config.resize_imgs_with_padding is not None:
            rgb_in = resize_with_pad(
                rgb_in,
                self.config.resize_imgs_with_padding[1],
                self.config.resize_imgs_with_padding[0],
                pad_value=0,
            )
        rgb_in = rgb_in * 2.0 - 1.0
        rgb_emb = vwe.embed_image(rgb_in)
        rgb_emb = rgb_emb * math.sqrt(float(rgb_emb.shape[-1]))
        # RMS across hidden dim (since LayerNorm outputs unit-RMS vectors, multiplying by rms matches RGB scale!)
        target_rms = float(rgb_emb.float().pow(2).mean(dim=-1).sqrt().mean().item())
        self.polar_branch.scale.fill_(target_rms)
        return target_rms

    def embed_prefix_with_polar(
        self,
        images: list[Tensor],
        img_masks: list[Tensor],
        lang_tokens: Tensor,
        lang_masks: Tensor,
        state: Tensor,
        pol_img_01: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, tuple[int, int]]]:
        """Build prefix embeddings, appending 64 polar tokens with `att_masks=0` right after RGB image tokens."""
        model = self.base_policy.model
        prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )

        bsize = prefix_embs.shape[0]
        total_base = prefix_embs.shape[1]
        lang_len = int(lang_tokens.shape[1])
        state_hits = torch.nonzero(prefix_att_masks[0], as_tuple=False)
        state_pos = int(state_hits[0].item()) if state_hits.numel() > 0 else (total_base - 1)
        img_len = max(0, state_pos - lang_len)

        if pol_img_01 is None:
            slices = {
                "img": (0, img_len),
                "pol": (img_len, img_len),
                "lang": (img_len, state_pos),
                "state": (state_pos, total_base),
            }
            return prefix_embs, prefix_pad_masks, prefix_att_masks, slices

        if self.polar_branch is not None:
            pol_tokens = self.polar_branch(pol_img_01)
        else:
            # F2: shared frozen SigLIP + connector (4th camera baseline, 0 new vision params)
            pol_pv = prepare_polar_image_for_siglip(pol_img_01, target_hw=self.polar_cfg.image_size)
            pol_tokens = model.vlm_with_expert.embed_image(pol_pv)
            pol_tokens = pol_tokens * math.sqrt(float(pol_tokens.shape[-1]))

        pol_tokens = pol_tokens.to(device=prefix_embs.device, dtype=prefix_embs.dtype)
        n_pol = int(pol_tokens.shape[1])

        # Insert 64 polar tokens immediately after the 192 RGB tokens (before language & state), att_masks=0
        img_embs = prefix_embs[:, :img_len, :]
        rest_embs = prefix_embs[:, img_len:, :]
        img_pad = prefix_pad_masks[:, :img_len]
        rest_pad = prefix_pad_masks[:, img_len:]
        img_att = prefix_att_masks[:, :img_len]
        rest_att = prefix_att_masks[:, img_len:]

        pol_pad = torch.ones((bsize, n_pol), dtype=prefix_pad_masks.dtype, device=prefix_pad_masks.device)
        pol_att = torch.zeros((bsize, n_pol), dtype=prefix_att_masks.dtype, device=prefix_att_masks.device)

        full_embs = torch.cat([img_embs, pol_tokens, rest_embs], dim=1)
        full_pad = torch.cat([img_pad, pol_pad, rest_pad], dim=1)
        full_att = torch.cat([img_att, pol_att, rest_att], dim=1)

        slices = {
            "img": (0, img_len),
            "pol": (img_len, img_len + n_pol),
            "lang": (img_len + n_pol, state_pos + n_pol),
            "state": (state_pos + n_pol, total_base + n_pol),
        }
        return full_embs, full_pad, full_att, slices

    def forward(
        self,
        batch: dict[str, Any],
        *,
        noise: Tensor | None = None,
        time: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """Flow-matching training forward pass with RGB SigLIP & VLM strictly frozen."""
        from lerobot.policies.common.flow_matching import FlowConvention, make_flow_matching_inputs
        from lerobot.policies.common.vla_utils import make_att_2d_masks
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

        bp = self.base_policy
        model = bp.model
        images, img_masks = bp.prepare_images(batch)
        state = bp.prepare_state(batch)
        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
        actions = bp.prepare_action(batch)
        actions_is_pad = batch.get("action_is_pad")
        pol_img = batch.get(POLAR_BRANCH_KEY)

        if noise is None:
            noise = model.sample_noise(actions.shape, actions.device)
        if time is None:
            time = model.sample_time(actions.shape[0], actions.device)

        x_t, u_t, _ = make_flow_matching_inputs(actions, noise, time, convention=FlowConvention.NOISE_AT_ONE)
        prefix_embs, prefix_pad_masks, prefix_att_masks, _ = self.embed_prefix_with_polar(
            images, img_masks, lang_tokens, lang_masks, state, pol_img
        )
        suffix_embs, suffix_pad_masks, suffix_att_masks = model.embed_suffix(x_t, time)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        (_, suffix_out), _ = model.vlm_with_expert.forward(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
        )
        suffix_out = suffix_out[:, -self.config.chunk_size :].to(dtype=torch.float32)
        v_t = model.action_out_proj(suffix_out)
        losses = F.mse_loss(u_t, v_t, reduction="none")

        act_dim = int(self.config.action_feature.shape[0])
        losses = losses[:, :, :act_dim]
        if actions_is_pad is not None:
            in_ep = ~actions_is_pad
            losses = losses * in_ep.unsqueeze(-1)
            fm_loss = losses.sum() / (in_ep.sum() * losses.shape[-1]).clamp_min(1)
        else:
            fm_loss = losses.mean()

        info = {
            "loss": float(fm_loss.detach().item()),
            "scale": float(self.polar_branch.scale.detach().item()) if self.polar_branch is not None else 0.0,
        }
        return fm_loss, info

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Any], *, noise: Tensor | None = None) -> Tensor:
        from lerobot.policies.common.flow_matching import euler_integrate
        from lerobot.policies.common.vla_utils import make_att_2d_masks
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

        self.eval()
        bp = self.base_policy
        model = bp.model
        images, img_masks = bp.prepare_images(batch)
        state = bp.prepare_state(batch)
        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
        pol_img = batch.get(POLAR_BRANCH_KEY)

        bsize = state.shape[0]
        device = state.device
        if noise is None:
            noise = model.sample_noise((bsize, self.config.chunk_size, self.config.max_action_dim), device)
        else:
            noise = noise.to(device=device, dtype=torch.float32)

        prefix_embs, prefix_pad_masks, prefix_att_masks, _ = self.embed_prefix_with_polar(
            images, img_masks, lang_tokens, lang_masks, state, pol_img
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        _, past_key_values = model.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=self.config.use_cache,
        )
        actions = euler_integrate(
            lambda input_x_t, current_timestep: model.denoise_step(
                x_t=input_x_t,
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                timestep=current_timestep,
            ),
            noise,
            self.config.num_steps,
        )
        act_dim = int(self.config.action_feature.shape[0])
        return actions[:, :, :act_dim]

    @torch.no_grad()
    def select_action(self, batch: dict[str, Any], *, noise: Tensor | None = None) -> Tensor:
        if len(self._action_queue) == 0:
            chunk = self.predict_action_chunk(batch, noise=noise)
            self._action_queue.extend(chunk.transpose(0, 1)[: int(self.config.n_action_steps)])
        return self._action_queue.popleft()

    @contextmanager
    def _capture_expert_attention(self, slices: dict[str, tuple[int, int]], storage: list[dict[str, float]]):
        vwe = self.base_policy.model.vlm_with_expert
        orig_get_iface = vwe.get_attention_interface
        img_s, img_e = slices["img"]
        pol_s, pol_e = slices["pol"]
        prefix_len = slices["state"][1]

        def _wrapped_eager(attention_mask, batch_size, head_dim, query_states, key_states, value_states):
            num_att_heads = vwe.num_attention_heads
            num_kv_heads = vwe.num_key_value_heads
            num_groups = num_att_heads // num_kv_heads
            seq_k = key_states.shape[1]
            ks = key_states[:, :, :, None, :].expand(batch_size, seq_k, num_kv_heads, num_groups, head_dim).reshape(
                batch_size, seq_k, num_att_heads, head_dim
            )
            vs = value_states[:, :, :, None, :].expand(batch_size, seq_k, num_kv_heads, num_groups, head_dim).reshape(
                batch_size, seq_k, num_att_heads, head_dim
            )
            q = query_states.to(torch.float32).transpose(1, 2)
            k = ks.to(torch.float32).transpose(1, 2)
            att = torch.matmul(q, k.transpose(2, 3)) * (head_dim ** -0.5)
            big_neg = torch.finfo(att.dtype).min
            masked = torch.where(attention_mask[:, None, :, :], att, big_neg)
            probs = F.softmax(masked, dim=-1)

            if query_states.shape[1] == int(self.config.chunk_size) and seq_k >= prefix_len and pol_e > pol_s:
                p_pol = float(probs[:, :, :, pol_s:pol_e].sum(dim=-1).mean().item())
                p_img = float(probs[:, :, :, img_s:img_e].sum(dim=-1).mean().item())
                p_pref = float(probs[:, :, :, :prefix_len].sum(dim=-1).mean().item())
                storage.append({"pol_mass": p_pol, "img_mass": p_img, "prefix_mass": p_pref})

            out = torch.matmul(probs.to(vs.dtype), vs.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
            return out.reshape(batch_size, -1, num_att_heads * head_dim)

        vwe.get_attention_interface = lambda: _wrapped_eager
        try:
            yield
        finally:
            vwe.get_attention_interface = orig_get_iface

    @torch.no_grad()
    def measure_m6_diagnostics(self, batch: dict[str, Any]) -> dict[str, float]:
        from lerobot.policies.common.flow_matching import euler_integrate
        from lerobot.policies.common.vla_utils import make_att_2d_masks
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

        self.eval()
        bp = self.base_policy
        model = bp.model
        images, img_masks = bp.prepare_images(batch)
        state = bp.prepare_state(batch)
        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
        pol_img = batch[POLAR_BRANCH_KEY]

        prefix_embs, prefix_pad_masks, prefix_att_masks, slices = self.embed_prefix_with_polar(
            images, img_masks, lang_tokens, lang_masks, state, pol_img
        )
        pol_s, pol_e = slices["pol"]
        img_s, img_e = slices["img"]
        pol_tok_norm = float(prefix_embs[:, pol_s:pol_e, :].float().norm(dim=-1).mean().item())
        img_tok_norm = float(prefix_embs[:, img_s:img_e, :].float().norm(dim=-1).mean().item())

        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        _, past_key_values = model.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=self.config.use_cache,
        )

        attn_records: list[dict[str, float]] = []
        noise = model.sample_noise((state.shape[0], self.config.chunk_size, self.config.max_action_dim), state.device)
        with self._capture_expert_attention(slices, attn_records):
            _ = euler_integrate(
                lambda input_x_t, current_timestep: model.denoise_step(
                    x_t=input_x_t,
                    prefix_pad_masks=prefix_pad_masks,
                    past_key_values=past_key_values,
                    timestep=current_timestep,
                ),
                noise,
                self.config.num_steps,
            )

        n_pol = max(pol_e - pol_s, 1)
        n_img = max(img_e - img_s, 1)
        mean_pol = float(sum(r["pol_mass"] for r in attn_records) / max(len(attn_records), 1))
        mean_img = float(sum(r["img_mass"] for r in attn_records) / max(len(attn_records), 1))
        return {
            "scale": round(float(self.polar_branch.scale.item()), 4) if self.polar_branch is not None else 0.0,
            "pol_token_norm": round(pol_tok_norm, 4),
            "rgb_token_norm": round(img_tok_norm, 4),
            "expert_pol_attn_mass": round(mean_pol, 6),
            "expert_img_attn_mass": round(mean_img, 6),
            "pol_share_of_visual_attn": round(mean_pol / max(mean_pol + mean_img, 1e-9), 6),
            "pol_per_token_vs_img_per_token": round((mean_pol / n_pol) / max(mean_img / n_img, 1e-9), 4),
        }

    def save_pretrained(
        self,
        save_dir: str | Path,
        *,
        preprocessor: Any | None = None,
        postprocessor: Any | None = None,
    ) -> None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.base_policy.save_pretrained(save_dir)
        # Never name config `adapter_config.json` (PEFT collision guard!)
        (save_dir / "polarvlm_config.json").write_text(
            json.dumps(self.polar_cfg.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        if self.polar_branch is not None:
            torch.save(
                {
                    "config": self.polar_cfg.to_dict(),
                    "lora_attached": self.polar_branch.lora_attached,
                    "state_dict": self.polar_branch.state_dict(),
                },
                save_dir / "polarvlm_branch.pt",
            )
        if preprocessor is not None:
            preprocessor.save_pretrained(save_dir, config_filename="policy_preprocessor.json")
        if postprocessor is not None:
            postprocessor.save_pretrained(save_dir, config_filename="policy_postprocessor.json")

    @classmethod
    def from_pretrained(
        cls,
        load_dir: str | Path,
        device: str | torch.device = "cuda",
    ) -> tuple["SmolVLAPolarVLMPolicy", Any, Any]:
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        load_dir = Path(load_dir)
        if (load_dir / "pretrained_model" / "polarvlm_config.json").is_file():
            load_dir = load_dir / "pretrained_model"

        cfg_dict = json.loads((load_dir / "polarvlm_config.json").read_text(encoding="utf-8"))
        polar_cfg = PolarVLMConfig.from_dict(cfg_dict)
        base_policy = SmolVLAPolicy.from_pretrained(str(load_dir))
        wrapped = cls(base_policy, polar_cfg)

        if wrapped.polar_branch is not None:
            ckpt = torch.load(load_dir / "polarvlm_branch.pt", map_location="cpu", weights_only=False)
            if ckpt.get("lora_attached", False):
                wrapped.set_stage(2)
            wrapped.polar_branch.load_state_dict(ckpt["state_dict"], strict=True)

        dev = torch.device(device if torch.cuda.is_available() or str(device) == "cpu" else "cpu")
        wrapped.to(dev)
        wrapped.eval()

        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=base_policy.config,
            pretrained_path=str(load_dir),
        )
        return wrapped, preprocessor, postprocessor
