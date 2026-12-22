"""Plan E T4: SmolVLAPolAdapterPolicy — side-channel polarization adapter wrapper around LeRobot 0.7.0 SmolVLAPolicy.

Never edits installed `lerobot`. Keeps SigLIP and VLM strictly frozen (`freeze_vision_encoder=True`,
`train_expert_only=True`) and injects 16 tanh-gated polarization tokens into the VLM prefix with
`att_masks = 0` (identical attention block to SigLIP image tokens) immediately before the state token.
"""
from __future__ import annotations

import json
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from polgrasp.adapter.pol_adapter import PolAdapter, PolAdapterConfig, compute_aux_physics_loss

ADAPTER_BATCH_KEY = "observation.pol"


def make_siglip_neutral_rgb(like_tensor: Tensor) -> Tensor:
    """Return neutral image in `[0, 1]` space that maps to exact `0.0` after SmolVLA's `img * 2.0 - 1.0`."""
    return torch.full_like(like_tensor, 0.5)


def make_adapter_neutral_tensor(like_tensor: Tensor, in_mean: Tensor) -> Tensor:
    """Return neutral image in `[0, 1]` space that maps to exact `0.0` after `PolAdapter.normalize_input`."""
    m = in_mean.to(device=like_tensor.device, dtype=like_tensor.dtype)
    if like_tensor.ndim == 4:
        return m.view(1, -1, 1, 1).expand_as(like_tensor).clone()
    if like_tensor.ndim == 3:
        return m.view(-1, 1, 1).expand_as(like_tensor).clone()
    raise ValueError(f"Expected 3D/4D image tensor, got shape {tuple(like_tensor.shape)}")


class SmolVLAPolAdapterPolicy(nn.Module):
    """Wrapper combining frozen-VLM `SmolVLAPolicy` with a trainable `PolAdapter` side-channel."""

    def __init__(
        self,
        base_policy: Any,
        pol_adapter: PolAdapter,
        *,
        condition: str = "A3",
        freeze_adapter: bool = False,
    ) -> None:
        super().__init__()
        self.base_policy = base_policy
        self.pol_adapter = pol_adapter
        self.condition = str(condition)
        self.freeze_adapter = bool(freeze_adapter)
        self.config = base_policy.config
        self._enforce_freeze_rules()
        self.reset()

    def _enforce_freeze_rules(self) -> None:
        """Enforce Plan E Rule 3: SigLIP and VLM stay strictly frozen."""
        vwe = self.base_policy.model.vlm_with_expert
        vwe.freeze_vision_encoder = True
        vwe.train_expert_only = True
        vwe.set_requires_grad()
        self.base_policy.config.freeze_vision_encoder = True
        self.base_policy.config.train_expert_only = True
        self.base_policy.model.set_requires_grad()
        if self.freeze_adapter:
            for p in self.pol_adapter.stem.parameters():
                p.requires_grad = False
            for p in self.pol_adapter.aux_spatial.parameters():
                p.requires_grad = False
            for p in self.pol_adapter.aux_material.parameters():
                p.requires_grad = False

    def train(self, mode: bool = True) -> "SmolVLAPolAdapterPolicy":
        super().train(mode)
        self.base_policy.model.vlm_with_expert.train(mode)
        if self.freeze_adapter:
            self.pol_adapter.stem.eval()
        return self

    def reset(self) -> None:
        self.base_policy.reset()
        self._action_queue: deque[Tensor] = deque(maxlen=int(self.config.n_action_steps))

    def _should_bypass_zero_gate(self) -> bool:
        """Exact zero-gate identity bypass during no-grad inference (Unit Test 1: gate=0 equals V1 exactly)."""
        return (not torch.is_grad_enabled()) and (float(self.pol_adapter.gate.detach().abs().max().item()) == 0.0)

    def embed_prefix_with_adapter(
        self,
        images: list[Tensor],
        img_masks: list[Tensor],
        lang_tokens: Tensor,
        lang_masks: Tensor,
        state: Tensor,
        pol_img: Tensor | None,
        *,
        return_aux: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, Tensor] | None, dict[str, tuple[int, int]]]:
        """Build prefix embeddings, inserting 16 gated PolAdapter tokens with att_masks=0 before state_emb."""
        model = self.base_policy.model
        prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )

        # Locate exact state token index via prefix_att_masks (state_emb is the first True entry;
        # handles add_image_special_tokens and any optional prefix_length trailing padding cleanly).
        bsize = prefix_embs.shape[0]
        total_base = prefix_embs.shape[1]
        lang_len = int(lang_tokens.shape[1])
        state_hits = torch.nonzero(prefix_att_masks[0], as_tuple=False)
        state_pos = int(state_hits[0].item()) if state_hits.numel() > 0 else (total_base - 1)
        img_len = max(0, state_pos - lang_len)

        aux_out: dict[str, Tensor] | None = None
        if pol_img is None or self._should_bypass_zero_gate():
            slices = {
                "img": (0, img_len),
                "lang": (img_len, state_pos),
                "pol": (state_pos, state_pos),
                "state": (state_pos, total_base),
            }
            return prefix_embs, prefix_pad_masks, prefix_att_masks, aux_out, slices

        pol_tokens, aux_out = self.pol_adapter(pol_img, return_aux=return_aux)
        pol_tokens = pol_tokens.to(device=prefix_embs.device, dtype=prefix_embs.dtype)
        n_pol = int(pol_tokens.shape[1])

        # Split base prefix right before state_emb so pol_tokens sit in att_mask block 0 (same as images)
        pre_state_embs = prefix_embs[:, :state_pos, :]
        post_state_embs = prefix_embs[:, state_pos:, :]
        pre_state_pad = prefix_pad_masks[:, :state_pos]
        post_state_pad = prefix_pad_masks[:, state_pos:]
        pre_state_att = prefix_att_masks[:, :state_pos]
        post_state_att = prefix_att_masks[:, state_pos:]

        pol_pad = torch.ones((bsize, n_pol), dtype=prefix_pad_masks.dtype, device=prefix_pad_masks.device)
        pol_att = torch.zeros((bsize, n_pol), dtype=prefix_att_masks.dtype, device=prefix_att_masks.device)

        full_embs = torch.cat([pre_state_embs, pol_tokens, post_state_embs], dim=1)
        full_pad = torch.cat([pre_state_pad, pol_pad, post_state_pad], dim=1)
        full_att = torch.cat([pre_state_att, pol_att, post_state_att], dim=1)

        slices = {
            "img": (0, img_len),
            "lang": (img_len, state_pos),
            "pol": (state_pos, state_pos + n_pol),
            "state": (state_pos + n_pol, state_pos + n_pol + post_state_embs.shape[1]),
        }
        return full_embs, full_pad, full_att, aux_out, slices

    def forward(
        self,
        batch: dict[str, Any],
        *,
        aux_targets: dict[str, Tensor] | None = None,
        aux_valid_mask: Tensor | None = None,
        aux_loss_lambda: float = 0.1,
        aux_loss_weights: dict[str, float] | None = None,
        noise: Tensor | None = None,
        time: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """Full Stage B training forward pass: flow-matching loss + optional `lambda * aux_physics_loss`."""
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
        pol_img = batch.get(ADAPTER_BATCH_KEY)

        if noise is None:
            noise = model.sample_noise(actions.shape, actions.device)
        if time is None:
            time = model.sample_time(actions.shape[0], actions.device)

        x_t, u_t, _ = make_flow_matching_inputs(actions, noise, time, convention=FlowConvention.NOISE_AT_ONE)

        want_aux = (aux_targets is not None) and (aux_loss_lambda > 0.0) and (not self.freeze_adapter)
        prefix_embs, prefix_pad_masks, prefix_att_masks, aux_pred, _ = self.embed_prefix_with_adapter(
            images, img_masks, lang_tokens, lang_masks, state, pol_img, return_aux=want_aux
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

        loss_dict: dict[str, float] = {
            "loss_fm": float(fm_loss.detach().item()),
            "gate": float(self.pol_adapter.gate.detach().item()),
            "gate_tanh": float(torch.tanh(self.pol_adapter.gate.detach()).item()),
        }
        total_loss = fm_loss

        if want_aux and aux_pred is not None and aux_targets is not None:
            if aux_valid_mask is not None and bool(aux_valid_mask.any()):
                sub_pred = {k: v[aux_valid_mask] for k, v in aux_pred.items()}
                sub_tgts = {k: v[aux_valid_mask] for k, v in aux_targets.items()}
                aux_loss, aux_info = compute_aux_physics_loss(sub_pred, sub_tgts, weights=aux_loss_weights)
                total_loss = total_loss + float(aux_loss_lambda) * aux_loss
                loss_dict.update(aux_info)
            elif aux_valid_mask is None:
                aux_loss, aux_info = compute_aux_physics_loss(aux_pred, aux_targets, weights=aux_loss_weights)
                total_loss = total_loss + float(aux_loss_lambda) * aux_loss
                loss_dict.update(aux_info)

        loss_dict["loss"] = float(total_loss.detach().item())
        return total_loss, loss_dict

    @torch.no_grad()
    def predict_action_chunk(
        self,
        batch: dict[str, Any],
        *,
        noise: Tensor | None = None,
    ) -> Tensor:
        """Predict an action chunk `(B, chunk_size, action_dim)` using cached prefix KV with PolAdapter tokens."""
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
        pol_img = batch.get(ADAPTER_BATCH_KEY)

        bsize = state.shape[0]
        device = state.device
        if noise is None:
            noise = model.sample_noise((bsize, self.config.chunk_size, self.config.max_action_dim), device)
        else:
            noise = noise.to(device=device, dtype=torch.float32)

        prefix_embs, prefix_pad_masks, prefix_att_masks, _, _ = self.embed_prefix_with_adapter(
            images, img_masks, lang_tokens, lang_masks, state, pol_img, return_aux=False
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
        """Select one action step using the exact `n_action_steps` action queue."""
        if len(self._action_queue) == 0:
            chunk = self.predict_action_chunk(batch, noise=noise)
            self._action_queue.extend(chunk.transpose(0, 1)[: int(self.config.n_action_steps)])
        return self._action_queue.popleft()

    @contextmanager
    def _capture_expert_attention(self, slices: dict[str, tuple[int, int]], storage: list[dict[str, float]]):
        """Temporary non-invasive hook on `vlm_with_expert.get_attention_interface` for M6 diagnostics."""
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

            # Capture only expert denoising queries attending to prefix (q_len == chunk_size, k_len >= prefix_len)
            if query_states.shape[1] == int(self.config.chunk_size) and seq_k >= prefix_len and pol_e > pol_s:
                # Sum attention mass going to pol tokens vs image tokens (averaged over batch, heads, action tokens)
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
        """Measure M6 descriptive stats: gate, tanh(gate), pol token L2 norm, and expert attention share."""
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
        pol_img = batch[ADAPTER_BATCH_KEY]

        pol_tokens, _ = self.pol_adapter(pol_img, return_aux=False)
        tok_norm = float(pol_tokens.float().norm(dim=-1).mean().item())

        prefix_embs, prefix_pad_masks, prefix_att_masks, _, slices = self.embed_prefix_with_adapter(
            images, img_masks, lang_tokens, lang_masks, state, pol_img, return_aux=False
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

        mean_pol = float(sum(r["pol_mass"] for r in attn_records) / max(len(attn_records), 1))
        mean_img = float(sum(r["img_mass"] for r in attn_records) / max(len(attn_records), 1))
        mean_pref = float(sum(r["prefix_mass"] for r in attn_records) / max(len(attn_records), 1))
        return {
            "gate": round(float(self.pol_adapter.gate.item()), 6),
            "gate_tanh": round(float(torch.tanh(self.pol_adapter.gate).item()), 6),
            "pol_token_norm": round(tok_norm, 4),
            "expert_pol_attn_mass": round(mean_pol, 6),
            "expert_img_attn_mass": round(mean_img, 6),
            "expert_prefix_attn_mass": round(mean_pref, 6),
            "pol_share_of_visual_attn": round(mean_pol / max(mean_pol + mean_img, 1e-9), 6),
            "pol_per_token_vs_img_per_token": round((mean_pol / 16.0) / max(mean_img / 192.0, 1e-9), 4),
        }

    def save_pretrained(
        self,
        save_dir: str | Path,
        *,
        preprocessor: Any | None = None,
        postprocessor: Any | None = None,
    ) -> None:
        """Save base SmolVLAPolicy + PolAdapter weights/config + pre/postprocessors atomically."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.base_policy.save_pretrained(save_dir)
        torch.save(
            {
                "config": self.pol_adapter.cfg.to_dict(),
                "state_dict": self.pol_adapter.state_dict(),
                "condition": self.condition,
                "freeze_adapter": self.freeze_adapter,
            },
            save_dir / "pol_adapter.pt",
        )
        # Use pol_adapter_config.json (NOT adapter_config.json!) to avoid colliding with PEFT's PEFT_ADAPTER_CONFIG_NAME
        (save_dir / "pol_adapter_config.json").write_text(
            json.dumps(
                {
                    "condition": self.condition,
                    "freeze_adapter": self.freeze_adapter,
                    "pol_adapter": self.pol_adapter.cfg.to_dict(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        if preprocessor is not None:
            preprocessor.save_pretrained(save_dir, config_filename="policy_preprocessor.json")
        if postprocessor is not None:
            postprocessor.save_pretrained(save_dir, config_filename="policy_postprocessor.json")

    @classmethod
    def from_pretrained(cls, load_dir: str | Path, device: str | torch.device = "cuda") -> tuple["SmolVLAPolAdapterPolicy", Any, Any]:
        """Load saved SmolVLAPolAdapterPolicy + preprocessor + postprocessor."""
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        load_dir = Path(load_dir)
        if (load_dir / "pretrained_model" / "pol_adapter.pt").is_file():
            load_dir = load_dir / "pretrained_model"

        base_policy = SmolVLAPolicy.from_pretrained(str(load_dir))
        ad_ckpt = torch.load(load_dir / "pol_adapter.pt", map_location="cpu", weights_only=False)
        ad_cfg = PolAdapterConfig.from_dict(ad_ckpt["config"])
        adapter = PolAdapter(ad_cfg)
        adapter.load_state_dict(ad_ckpt["state_dict"])

        wrapped = cls(
            base_policy,
            adapter,
            condition=str(ad_ckpt.get("condition", "A3")),
            freeze_adapter=bool(ad_ckpt.get("freeze_adapter", False)),
        )
        dev = torch.device(device if torch.cuda.is_available() or str(device) == "cpu" else "cpu")
        wrapped.to(dev)
        wrapped.eval()

        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=base_policy.config,
            pretrained_path=str(load_dir),
        )
        return wrapped, preprocessor, postprocessor
