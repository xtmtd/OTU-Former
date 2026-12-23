"""Pinned-style detection model: encoder, global-RPE decoder, proposals and heads."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, fields
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...data.provenance import canonical_digest
from ...vision.geometry import GeometryTrace
from ...vision.spatial_fusion import SpatialFusionRecipe, fusion_output_channels
from .decoder import DecoderLayer, refine_boxes_pixels
from .denoising import DenoisingInputs, denoising_identity
from .levels import SpatialLevel
from .positions import (
    level_position_mode,
    native_mask_sine_positions,
    query_positions,
    real_centre_sine_positions,
)
from .proposals import proposal_inventory
from .records import BranchOutput, CategoryMap, DetectionBatch, DetectorOutput
from .targets import validate_detection_support_domain

__all__ = ["DetectionModel", "DetectionRecipe", "build_detector"]

_POSITION_IDENTITY = {
    "mode_policy": "native-regular-else-real-centre",
    "modes": {
        "native-mask-sine": {
            "extent_policy": "cumulative-valid-extent",
            "normalization": "((cumulative-0.5)/(last+1e-6))*2*pi",
        },
        "real-centre-sine": {
            "extent_policy": "actual-view-wh",
            "normalization": "(centre/(W,H))*2*pi",
        },
    },
    "key_order": "consumed-level-then-row-major",
    "rpe_type": "linear",
    "rpe_units": "view-pixels",
    "rpe_direction": "box-corner-minus-key",
}


class LayerNorm2D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        moved = values.permute(0, 2, 3, 1)
        normalized = F.layer_norm(moved, (values.shape[1],), self.weight, self.bias)
        return normalized.permute(0, 3, 1, 2)


class EncoderLayer(nn.Module):
    """Pinned post-norm encoder layer: positions enter Q/K, values stay raw."""

    def __init__(self, hidden: int, heads: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm_first = False
        self.self_attn = nn.MultiheadAttention(hidden, heads, dropout=0.0, batch_first=True)
        self.linear1 = nn.Linear(hidden, ffn_dim)
        self.linear2 = nn.Linear(ffn_dim, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, src: torch.Tensor, *, pos: torch.Tensor, key_valid: torch.Tensor
    ) -> torch.Tensor:
        q = k = src + pos
        padding = ~key_valid
        attn = self.self_attn(
            q, k, value=src, key_padding_mask=padding, need_weights=False
        )[0]
        src = self.norm1(src + attn)
        ff = self.linear2(self.dropout(F.relu(self.linear1(src))))
        return self.norm2(src + ff)


@dataclass(frozen=True)
class DetectionRecipe:
    hidden_dim: int = 256
    encoder_layers: int = 6
    decoder_layers: int = 6
    heads: int = 8
    ffn_dim: int = 2048
    dropout: float = 0.0
    encoder_norm: str = "post"
    decoder_norm: str = "pre"
    final_norm: bool = True
    rpe_hidden_dim: int = 224
    rpe_type: str = "linear"
    reparam: bool = True
    look_forward_twice: bool = True
    num_queries: int = 300
    one_to_many_queries: int = 0
    target_repetitions: int = 6
    hybrid_weight: float = 1.0
    learn_query_content: bool = True
    cdn_num_denoising: int = 100
    cdn_label_noise_ratio: float = 0.5
    cdn_box_noise_scale: float = 1.0
    matcher_class_weight: float = 2.0
    matcher_l1_weight: float = 5.0
    matcher_giou_weight: float = 2.0
    matcher_alpha: float = 0.25
    matcher_gamma: float = 2.0
    vfl_class_weight: float = 1.0
    vfl_l1_weight: float = 5.0
    vfl_giou_weight: float = 2.0
    vfl_alpha: float = 0.75
    vfl_gamma: float = 2.0
    class_prior: float = 0.01
    eligibility_low: float = 0.01
    eligibility_high: float = 0.99
    proposal_base_side: float = 50.0
    proposal_side_factor: float = 2.0
    position_identity: Mapping[str, object] = field(
        default_factory=lambda: copy.deepcopy(_POSITION_IDENTITY)
    )

    def __post_init__(self) -> None:
        for name in (
            "hidden_dim",
            "encoder_layers",
            "decoder_layers",
            "heads",
            "ffn_dim",
            "rpe_hidden_dim",
            "num_queries",
            "target_repetitions",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("one_to_many_queries", "cdn_num_denoising"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.hidden_dim % self.heads != 0:
            raise ValueError("hidden_dim must be divisible by heads")
        if self.encoder_norm != "post" or self.decoder_norm != "pre" or not self.final_norm:
            raise ValueError("detection recipe fixes post-norm encoder and pre-norm decoder")
        if self.rpe_type != "linear" or not self.reparam or not self.look_forward_twice:
            raise ValueError("detection recipe fixes linear RPE, reparam and look-forward-twice")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0,1)")
        if not 0.0 < self.class_prior < 1.0:
            raise ValueError("class_prior must be in (0,1)")
        if not 0.0 <= self.eligibility_low < self.eligibility_high <= 1.0:
            raise ValueError("eligibility bounds are invalid")
        if dict(self.position_identity) != _POSITION_IDENTITY:
            raise ValueError("position_identity must equal the reviewed linear pixel recipe")
        if not isinstance(self.learn_query_content, bool):
            raise ValueError("learn_query_content must be a Boolean")
        if not (math.isfinite(self.hybrid_weight) and self.hybrid_weight >= 0):
            raise ValueError("hybrid_weight must be finite and non-negative")

    def to_json(self) -> dict[str, Any]:
        payload = {}
        for item in fields(self):
            value = getattr(self, item.name)
            payload[item.name] = copy.deepcopy(value) if isinstance(value, dict) else value
        return payload

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "DetectionRecipe":
        names = {item.name for item in fields(cls)}
        if not isinstance(payload, Mapping) or set(payload) != names:
            raise ValueError("detection recipe fields do not match the current format")
        return cls(
            **{
                name: copy.deepcopy(payload[name]) if isinstance(payload[name], dict) else payload[name]
                for name in names
            }
        )


class DetectionModel(nn.Module):
    def __init__(
        self,
        recipe: DetectionRecipe,
        fusion_recipe: SpatialFusionRecipe,
        *,
        categories: CategoryMap,
        executed_prefix: int,
    ) -> None:
        super().__init__()
        # Input contract: DetectionBatch carries already-fused SpatialLevels
        # from prepare_detection_features; this module owns no fusion state.
        self.recipe = recipe
        self.categories = categories
        hidden = recipe.hidden_dim
        fusion_width = fusion_output_channels(fusion_recipe)
        source_count = max(1, int(executed_prefix))
        self.input_projections = nn.ModuleList(
            [nn.Conv2d(fusion_width, hidden, 1) for _ in range(source_count)]
        )
        groups = 32 if hidden % 32 == 0 else max(1, math.gcd(hidden, 32))
        self.input_norms = nn.ModuleList(
            [nn.GroupNorm(groups, hidden) for _ in range(source_count)]
        )
        self.level_embed = nn.Parameter(torch.empty(source_count, hidden))
        self.encoder_layers = nn.ModuleList(
            [
                EncoderLayer(hidden, recipe.heads, recipe.ffn_dim, recipe.dropout)
                for _ in range(recipe.encoder_layers)
            ]
        )
        self.encoder_norm = None
        self.decoder_layers = nn.ModuleList(
            [
                DecoderLayer(
                    hidden_dim=hidden,
                    heads=recipe.heads,
                    ffn_dim=recipe.ffn_dim,
                    rpe_hidden_dim=recipe.rpe_hidden_dim,
                    dropout=recipe.dropout,
                )
                for _ in range(recipe.decoder_layers)
            ]
        )
        self.decoder_final_norm = nn.LayerNorm(hidden)
        self.enc_output = nn.Linear(hidden, hidden)
        self.enc_output_norm = nn.LayerNorm(hidden)
        self.enc_output_proj = (
            nn.ModuleList(
                [
                    nn.Sequential(nn.ConvTranspose2d(hidden, hidden, 2, stride=2)),
                    nn.Identity(),
                    nn.Sequential(nn.Conv2d(hidden, hidden, 2, stride=2)),
                    nn.Sequential(
                        nn.Conv2d(hidden, hidden, 2, stride=2),
                        LayerNorm2D(hidden),
                        nn.GELU(),
                        nn.Conv2d(hidden, hidden, 2, stride=2),
                    ),
                ]
            )
            if getattr(fusion_recipe, "kind", None) == "single-stage"
            else None
        )
        self.pos_trans = nn.Linear(hidden * 2, hidden * 2)
        self.pos_trans_norm = nn.LayerNorm(hidden * 2)
        if recipe.learn_query_content:
            self.query_content_1 = nn.Parameter(
                torch.randn(recipe.num_queries, hidden) * 0.02
            )
            if recipe.one_to_many_queries > 0:
                self.query_content_m = nn.Parameter(
                    torch.randn(recipe.one_to_many_queries, hidden) * 0.02
                )
        self.class_embed = nn.Embedding(
            self.categories.class_count + 1,
            hidden,
            padding_idx=self.categories.class_count,
        )
        # Pinned reset order: transformer xavier -> normal level embeddings ->
        # decoder trunc-normal/LayerNorm reset; head/input-projection setup follows.
        for name, parameter in self.named_parameters():
            if name.startswith(("input_projections.", "input_norms.", "class_embed.")):
                continue
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)
        nn.init.normal_(self.level_embed)

        def _decoder_init(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.bias, 0.0)
                nn.init.constant_(module.weight, 1.0)

        for layer in self.decoder_layers:
            layer.apply(_decoder_init)
        for proj in self.input_projections:
            nn.init.xavier_uniform_(proj.weight, gain=1.0)
            nn.init.constant_(proj.bias, 0.0)
        for norm in self.input_norms:
            nn.init.constant_(norm.weight, 1.0)
            nn.init.constant_(norm.bias, 0.0)
        nn.init.normal_(self.class_embed.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.class_embed.weight[self.categories.class_count].zero_()
        class_head = nn.Linear(hidden, categories.class_count)
        with torch.no_grad():
            prior = recipe.class_prior
            class_head.bias.fill_(-math.log((1.0 - prior) / prior))
        bbox_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 4),
        )
        with torch.no_grad():
            bbox_head[-1].weight.zero_()
            bbox_head[-1].bias.zero_()
        self.class_heads = nn.ModuleList(
            [copy.deepcopy(class_head) for _ in range(recipe.decoder_layers + 1)]
        )
        self.bbox_heads = nn.ModuleList(
            [copy.deepcopy(bbox_head) for _ in range(recipe.decoder_layers + 1)]
        )

    def _project_level(self, level: SpatialLevel) -> SpatialLevel:
        slot = level.stage_index
        if slot >= len(self.input_projections):
            raise ValueError(
                f"level stage {slot} is outside executed prefix {len(self.input_projections)}"
            )
        mask = level.coverage.to(device=level.tensor.device) > 0
        raw = level.tensor.masked_fill(~mask.unsqueeze(0), 0.0)
        tensor = self.input_projections[slot](raw.unsqueeze(0))
        tensor = self.input_norms[slot](tensor)[0]
        mask = mask.to(device=tensor.device)
        tensor = tensor.masked_fill(~mask.unsqueeze(0), 0.0)
        return SpatialLevel(
            stage_index=level.stage_index,
            source=level.source,
            role=level.role,
            tensor=tensor,
            coverage=level.coverage,
            conservative_valid=level.conservative_valid,
            centres_xy=level.centres_xy,
            bin_extents_xyxy=level.bin_extents_xyxy,
            trace=level.trace,
            pooled=level.pooled,
        )

    def _run_branch(
        self,
        content: torch.Tensor,
        references: torch.Tensor,
        query_pos: torch.Tensor,
        *,
        memory: torch.Tensor,
        memory_positions: torch.Tensor,
        key_centres: torch.Tensor,
        key_valid: torch.Tensor,
        view_wh: tuple[int, int],
        active: torch.Tensor,
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        q_count = int(content.shape[0])
        classes = self.categories.class_count
        outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        hidden_raw = content
        reference = references.detach()
        for layer_index, layer in enumerate(self.decoder_layers):
            if q_count:
                hidden_raw = layer(
                    hidden_raw.unsqueeze(0),
                    query_pos=query_pos.unsqueeze(0),
                    references_pixels=reference.unsqueeze(0),
                    memory=memory.unsqueeze(0),
                    memory_positions=memory_positions.unsqueeze(0),
                    key_centres=key_centres.unsqueeze(0),
                    key_valid=key_valid.unsqueeze(0),
                    active=active.unsqueeze(0),
                ).squeeze(0)
                output_norm = self.decoder_final_norm(hidden_raw)
                delta = self.bbox_heads[layer_index](output_norm)
                new_reference = refine_boxes_pixels(
                    reference, delta, view_wh=view_wh
                )
                logits = self.class_heads[layer_index](output_norm)
                normalized = new_reference / torch.tensor(
                    [view_wh[0], view_wh[1], view_wh[0], view_wh[1]],
                    device=new_reference.device,
                    dtype=new_reference.dtype,
                )
                reference = new_reference.detach()
            else:
                logits = torch.zeros((0, classes), device=content.device, dtype=content.dtype)
                normalized = torch.zeros((0, 4), device=content.device, dtype=content.dtype)
            outputs.append((logits, normalized))
        return outputs, reference

    def _prepare_image(self, levels, target):
        if not levels:
            raise ValueError("detection model needs at least one spatial level")
        projected = tuple(self._project_level(level) for level in levels)
        view_wh = (int(projected[0].trace.view_wh[0]), int(projected[0].trace.view_wh[1]))
        token_parts, position_parts, centre_parts, valid_parts, shapes = [], [], [], [], []
        for position_index, level in enumerate(projected):
            channels, height, width = (int(v) for v in level.tensor.shape)
            token_parts.append(level.tensor.permute(1, 2, 0).reshape(height * width, channels))
            centres = level.centres_xy.reshape(height * width, 2).to(dtype=level.tensor.dtype)
            centre_parts.append(centres)
            valid_parts.append(level.coverage.reshape(height * width) > 0)
            if level_position_mode(level) == "native-mask-sine":
                pos = native_mask_sine_positions(level.coverage > 0, self.recipe.hidden_dim)
            else:
                pos = real_centre_sine_positions(
                    level.centres_xy, view_wh, self.recipe.hidden_dim
                )
            pos = pos.reshape(height * width, self.recipe.hidden_dim)
            pos = pos + self.level_embed[position_index % self.level_embed.shape[0]]
            position_parts.append(pos)
            shapes.append((channels, height, width))
        tokens = torch.cat(token_parts, dim=0)
        positions = torch.cat(position_parts, dim=0)
        key_centres = torch.cat(centre_parts, dim=0)
        key_valid = torch.cat(valid_parts, dim=0)
        if not bool(key_valid.any()):
            raise ValueError("spatial level has no valid support tokens")
        encoded = tokens.unsqueeze(0)
        for layer in self.encoder_layers:
            encoded = layer(encoded, pos=positions.unsqueeze(0), key_valid=key_valid.unsqueeze(0))
        encoded_tokens = encoded[0]
        encoded_levels = []
        offset = 0
        for level, (channels, height, width) in zip(projected, shapes):
            count = height * width
            encoded_levels.append(
                SpatialLevel(
                    stage_index=level.stage_index,
                    source=level.source,
                    role=level.role,
                    tensor=encoded_tokens[offset : offset + count]
                    .reshape(height, width, channels)
                    .permute(2, 0, 1),
                    coverage=level.coverage,
                    conservative_valid=level.conservative_valid,
                    centres_xy=level.centres_xy,
                    bin_extents_xyxy=level.bin_extents_xyxy,
                    trace=level.trace,
                    pooled=level.pooled,
                )
            )
            offset += count
        base_grid_h, base_grid_w = int(projected[0].tensor.shape[1]), int(projected[0].tensor.shape[2])
        if view_wh[0] % base_grid_w == 0 and view_wh[1] % base_grid_h == 0:
            base_stride = float(view_wh[0] // base_grid_w)
        else:
            base_stride = float(view_wh[0]) / float(base_grid_w)
        proposal_strides = tuple(base_stride * factor for factor in (0.5, 1.0, 2.0, 4.0))
        use_pyramid = self.enc_output_proj is not None and len(levels) == 1
        inventory = proposal_inventory(
            tuple(encoded_levels),
            self.recipe,
            enc_output=self.enc_output,
            enc_output_norm=self.enc_output_norm,
            enc_output_proj=self.enc_output_proj if use_pyramid else None,
            proposal_strides=proposal_strides if use_pyramid else None,
        )
        proposal_logits = self.class_heads[-1](inventory.memory)
        proposal_deltas = self.bbox_heads[-1](inventory.memory)
        proposal_boxes = refine_boxes_pixels(
            inventory.boxes_cxcywh_pixels, proposal_deltas, view_wh=view_wh
        )
        source_domain = validate_detection_support_domain(projected[0].trace)
        source_x1, source_y1, source_x2, source_y2 = source_domain
        domain_ok = (
            (proposal_boxes[:, 0] >= source_x1)
            & (proposal_boxes[:, 0] <= source_x2)
            & (proposal_boxes[:, 1] >= source_y1)
            & (proposal_boxes[:, 1] <= source_y2)
        )
        finite_positive = (
            torch.isfinite(proposal_boxes).all(dim=-1)
            & (proposal_boxes[:, 2] > 0)
            & (proposal_boxes[:, 3] > 0)
        )
        eligible = inventory.eligible & finite_positive & domain_ok
        view_scale = torch.tensor(
            [view_wh[0], view_wh[1], view_wh[0], view_wh[1]],
            device=proposal_boxes.device,
            dtype=proposal_boxes.dtype,
        )
        proposal_output = BranchOutput(
            logits=proposal_logits,
            boxes=proposal_boxes / view_scale,
            active=eligible,
        )
        scores = torch.sigmoid(proposal_logits).max(dim=-1).values
        eligible_indices = torch.nonzero(eligible, as_tuple=False).flatten()
        ranked = eligible_indices[
            torch.argsort(scores[eligible_indices], descending=True, stable=True)
        ]
        available = int(ranked.numel())
        k_queries = self.recipe.num_queries
        m_queries = self.recipe.one_to_many_queries
        q1 = min(k_queries, available)
        training = target is not None
        q_many = min(m_queries, max(0, available - q1)) if training else 0
        targets_count = 0 if target is None else int(target.labels.numel())
        if training and targets_count > 0:
            need_many = self.recipe.one_to_many_queries > 0
            required_many = self.recipe.target_repetitions * targets_count
            if q1 < targets_count or (need_many and q_many < required_many):
                need = f"q1>={targets_count}"
                if need_many:
                    need += f" and qm>={required_many}"
                raise ValueError(
                    "insufficient eligible proposals for hybrid targets: "
                    f"need {need}, have q1={q1}, qm={q_many}, available={available}"
                )
        selected = ranked[: q1 + q_many]
        references_all = proposal_boxes[selected].detach()
        if self.recipe.learn_query_content:
            content_1 = self.query_content_1[:q1]
            if q_many:
                content_m = self.query_content_m[:q_many]
            else:
                content_m = content_1.new_zeros((0, self.recipe.hidden_dim))
        else:
            content_1 = inventory.memory[selected[:q1]].detach()
            content_m = inventory.memory[selected[q1 : q1 + q_many]].detach()
        refs_1 = references_all[:q1]
        refs_m = references_all[q1 : q1 + q_many]
        pos_1 = query_positions(refs_1, pos_trans=self.pos_trans, pos_trans_norm=self.pos_trans_norm)
        pos_m = query_positions(refs_m, pos_trans=self.pos_trans, pos_trans_norm=self.pos_trans_norm)
        meta = {
            "q1": q1,
            "q_many": q_many,
            "available": available,
            "proposal_count": int(inventory.memory.shape[0]),
            "proposal_identity": dict(inventory.identity),
        }
        return {
            "one": (content_1, refs_1, pos_1),
            "many": (content_m, refs_m, pos_m),
            "key_grid_shapes": tuple(
                (int(height), int(width)) for _, height, width in shapes
            ),
            "memory": encoded_tokens,
            "memory_positions": positions,
            "key_centres": key_centres,
            "key_valid": key_valid,
            "view_wh": view_wh,
            "proposal": proposal_output,
            "meta": meta,
        }

    def _run_batched_branch(self, prepared, which: str):
        batch = len(prepared)
        hidden = self.recipe.hidden_dim
        device = prepared[0]["memory"].device
        dtype = prepared[0]["memory"].dtype
        q_max = max(item["meta"]["q1" if which == "one" else "q_many"] for item in prepared)
        layers = self.recipe.decoder_layers
        if q_max == 0:
            return tuple(
                BranchOutput(
                    logits=torch.zeros((batch, 0, self.categories.class_count), device=device, dtype=dtype),
                    boxes=torch.zeros((batch, 0, 4), device=device, dtype=dtype),
                    active=torch.zeros((batch, 0), dtype=torch.bool, device=device),
                )
                for _ in range(layers)
            )
        content = torch.zeros((batch, q_max, hidden), device=device, dtype=dtype)
        references = torch.zeros((batch, q_max, 4), device=device, dtype=dtype)
        query_pos = torch.zeros((batch, q_max, hidden), device=device, dtype=dtype)
        active = torch.zeros((batch, q_max), dtype=torch.bool, device=device)
        n_max = max(int(item["memory"].shape[0]) for item in prepared)
        memory = torch.zeros((batch, n_max, hidden), device=device, dtype=dtype)
        memory_positions = torch.zeros((batch, n_max, hidden), device=device, dtype=dtype)
        key_centres = torch.zeros((batch, n_max, 2), device=device, dtype=dtype)
        key_valid = torch.zeros((batch, n_max), dtype=torch.bool, device=device)
        view_whs = []
        for row, item in enumerate(prepared):
            content_row, refs_row, pos_row = item[which]
            count = int(content_row.shape[0])
            if count:
                content[row, :count] = content_row
                references[row, :count] = refs_row
                query_pos[row, :count] = pos_row
                active[row, :count] = True
            n = int(item["memory"].shape[0])
            memory[row, :n] = item["memory"]
            memory_positions[row, :n] = item["memory_positions"]
            key_centres[row, :n] = item["key_centres"]
            key_valid[row, :n] = item["key_valid"]
            view_whs.append(item["view_wh"])
        view_whs = tuple(view_whs)
        view_tensor = torch.tensor(view_whs, device=device, dtype=dtype)
        key_grids = tuple(tuple(item["key_grid_shapes"]) for item in prepared)
        hidden_raw = content
        reference = references.detach()
        previous_reference = None
        outputs = []
        for layer_index, layer in enumerate(self.decoder_layers):
            hidden_raw = layer(
                hidden_raw,
                query_pos=query_pos,
                references_pixels=reference,
                memory=memory,
                memory_positions=memory_positions,
                key_centres=key_centres,
                key_valid=key_valid,
                active=active,
                key_grid_shapes=key_grids,
            )
            output_norm = self.decoder_final_norm(hidden_raw)
            delta = self.bbox_heads[layer_index](output_norm)
            new_reference = refine_boxes_pixels(reference, delta, view_wh=view_tensor)
            active_3 = active.unsqueeze(-1)
            output_reference = new_reference if previous_reference is None else refine_boxes_pixels(
                previous_reference, delta, view_wh=view_tensor
            )
            logits = self.class_heads[layer_index](output_norm)
            logits = logits.masked_fill(~active_3, 0.0)
            normalized = output_reference / torch.cat(
                (view_tensor[:, :1], view_tensor[:, 1:2], view_tensor[:, :1], view_tensor[:, 1:2]), dim=-1
            ).unsqueeze(1)
            normalized = normalized.masked_fill(~active_3, 0.0)
            previous_reference = torch.where(
                active_3, new_reference, torch.zeros_like(new_reference)
            )
            reference = previous_reference.detach()
            outputs.append(BranchOutput(logits=logits, boxes=normalized, active=active))
        return tuple(outputs)

    @staticmethod
    def _pad_layers(per_image, *, channels: int, device: torch.device):
        if not per_image:
            return ()
        layers = len(per_image[0])
        outputs = []
        batch = len(per_image)
        for layer_index in range(layers):
            q_max = max(int(image_layers[layer_index][0].shape[0]) for image_layers in per_image)
            logits = torch.zeros((batch, q_max, channels), device=device)
            boxes = torch.zeros((batch, q_max, 4), device=device)
            active = torch.zeros((batch, q_max), dtype=torch.bool, device=device)
            for row_index, image_layers in enumerate(per_image):
                row_logits, row_boxes = image_layers[layer_index]
                count = int(row_logits.shape[0])
                if count:
                    logits[row_index, :count] = row_logits
                    boxes[row_index, :count] = row_boxes
                    active[row_index, :count] = True
            outputs.append(BranchOutput(logits=logits, boxes=boxes, active=active))
        return tuple(outputs)

    def _run_combined_branch(self, prepared, denoising: DenoisingInputs):
        if not isinstance(denoising, DenoisingInputs):
            raise ValueError("denoising must be DenoisingInputs or None")
        batch = len(prepared)
        if denoising.content.ndim != 3 or denoising.boxes_pixels.ndim != 3:
            raise ValueError("denoising content and boxes must be batched")
        if int(denoising.content.shape[0]) != batch or int(denoising.boxes_pixels.shape[0]) != batch:
            raise ValueError("denoising batch must align with detection batch")
        if int(denoising.content.shape[1]) != int(denoising.boxes_pixels.shape[1]):
            raise ValueError("denoising content and boxes must align")
        qdn = int(denoising.content.shape[1])
        if denoising.boxes_pixels.shape[-1] != 4 or denoising.content.shape[-1] != self.recipe.hidden_dim:
            raise ValueError("denoising content/boxes have wrong width")
        one_cap = int(self.recipe.num_queries)
        many_cap = int(self.recipe.one_to_many_queries)
        expected_mask = (qdn + one_cap + many_cap, qdn + one_cap + many_cap)
        if tuple(denoising.attention_mask.shape) != expected_mask:
            raise ValueError("denoising attention_mask does not match recipe capacities")
        device = denoising.content.device
        dtype = denoising.content.dtype
        q1_max = max(item["meta"]["q1"] for item in prepared)
        qm_max = max(item["meta"]["q_many"] for item in prepared)
        total = qdn + q1_max + qm_max
        hidden = self.recipe.hidden_dim
        content = torch.zeros((batch, total, hidden), device=device, dtype=dtype)
        references = torch.zeros((batch, total, 4), device=device, dtype=dtype)
        query_pos = torch.zeros((batch, total, hidden), device=device, dtype=dtype)
        active = torch.zeros((batch, total), dtype=torch.bool, device=device)
        content[:, :qdn] = denoising.content.to(device=device, dtype=dtype)
        references[:, :qdn] = denoising.boxes_pixels.to(device=device, dtype=dtype)
        query_pos[:, :qdn] = query_positions(
            denoising.boxes_pixels.to(device=device, dtype=dtype),
            pos_trans=self.pos_trans,
            pos_trans_norm=self.pos_trans_norm,
        )
        active[:, :qdn] = True
        one_start = qdn
        many_start = qdn + q1_max
        for row, item in enumerate(prepared):
            content_row, refs_row, pos_row = item["one"]
            count = int(content_row.shape[0])
            if count:
                content[row, one_start : one_start + count] = content_row
                references[row, one_start : one_start + count] = refs_row
                query_pos[row, one_start : one_start + count] = pos_row
                active[row, one_start : one_start + count] = True
            content_row, refs_row, pos_row = item["many"]
            count = int(content_row.shape[0])
            if count:
                content[row, many_start : many_start + count] = content_row
                references[row, many_start : many_start + count] = refs_row
                query_pos[row, many_start : many_start + count] = pos_row
                active[row, many_start : many_start + count] = True
        n_max = max(int(item["memory"].shape[0]) for item in prepared)
        memory = torch.zeros((batch, n_max, hidden), device=device, dtype=dtype)
        memory_positions = torch.zeros((batch, n_max, hidden), device=device, dtype=dtype)
        key_centres = torch.zeros((batch, n_max, 2), device=device, dtype=dtype)
        key_valid = torch.zeros((batch, n_max), dtype=torch.bool, device=device)
        view_whs = []
        for row, item in enumerate(prepared):
            n = int(item["memory"].shape[0])
            memory[row, :n] = item["memory"]
            memory_positions[row, :n] = item["memory_positions"]
            key_centres[row, :n] = item["key_centres"]
            key_valid[row, :n] = item["key_valid"]
            view_whs.append(item["view_wh"])
        view_tensor = torch.tensor(view_whs, device=device, dtype=dtype)
        index_list = (
            list(range(qdn))
            + [qdn + i for i in range(q1_max)]
            + [qdn + one_cap + j for j in range(qm_max)]
        )
        full_mask = denoising.attention_mask.to(device=device, dtype=torch.bool)
        attn_mask = full_mask[index_list][:, index_list].unsqueeze(0).expand(batch, total, total)
        key_grids = tuple(tuple(item["key_grid_shapes"]) for item in prepared)
        hidden_raw = content
        reference = references.detach()
        previous_reference = None
        one_outputs, many_outputs, dn_outputs = [], [], []
        for layer_index, layer in enumerate(self.decoder_layers):
            hidden_raw = layer(
                hidden_raw,
                query_pos=query_pos,
                references_pixels=reference,
                memory=memory,
                memory_positions=memory_positions,
                key_centres=key_centres,
                key_valid=key_valid,
                active=active,
                attention_mask=attn_mask,
                key_grid_shapes=key_grids,
            )
            output_norm = self.decoder_final_norm(hidden_raw)
            delta = self.bbox_heads[layer_index](output_norm)
            new_reference = refine_boxes_pixels(reference, delta, view_wh=view_tensor)
            active_all = active.unsqueeze(-1)
            output_reference = new_reference if previous_reference is None else refine_boxes_pixels(
                previous_reference, delta, view_wh=view_tensor
            )
            logits = self.class_heads[layer_index](output_norm)
            normalized = output_reference / torch.cat(
                (view_tensor[:, :1], view_tensor[:, 1:2], view_tensor[:, :1], view_tensor[:, 1:2]),
                dim=-1,
            ).unsqueeze(1)
            safe_logits = logits.masked_fill(~active_all, 0.0)
            safe_norm = normalized.masked_fill(~active_all, 0.0)
            dn_active = active[:, :qdn]
            one_active = active[:, one_start : one_start + q1_max]
            many_active = active[:, many_start : many_start + qm_max]
            dn_outputs.append(
                BranchOutput(
                    logits=safe_logits[:, :qdn],
                    boxes=safe_norm[:, :qdn],
                    active=dn_active,
                )
            )
            one_outputs.append(
                BranchOutput(
                    logits=safe_logits[:, one_start : one_start + q1_max],
                    boxes=safe_norm[:, one_start : one_start + q1_max],
                    active=one_active,
                )
            )
            many_outputs.append(
                BranchOutput(
                    logits=safe_logits[:, many_start : many_start + qm_max],
                    boxes=safe_norm[:, many_start : many_start + qm_max],
                    active=many_active,
                )
            )
            previous_reference = torch.where(
                active_all, new_reference, torch.zeros_like(new_reference)
            )
            reference = previous_reference.detach()
        return tuple(one_outputs), tuple(many_outputs), tuple(dn_outputs)

    def forward(self, batch: DetectionBatch, *, denoising: Any | None = None) -> DetectorOutput:
        if len(batch.rows) != len(batch.levels):
            raise ValueError("detection batch rows and levels must align")
        if batch.targets is not None and len(batch.targets) != len(batch.rows):
            raise ValueError("detection batch targets must align with rows")
        prepared = []
        for row_index, levels in enumerate(batch.levels):
            target = None if batch.targets is None else batch.targets[row_index]
            prepared.append(self._prepare_image(tuple(levels), target))
        if denoising is None:
            one_to_one = self._run_batched_branch(prepared, "one")
            one_to_many = self._run_batched_branch(prepared, "many")
            denoising_outputs = ()
            metadata = {"images": [item["meta"] for item in prepared]}
        else:
            one_to_one, one_to_many, denoising_outputs = self._run_combined_branch(
                prepared, denoising
            )
            metadata = {
                "images": [item["meta"] for item in prepared],
                "denoising": denoising_identity(denoising),
            }
        batch_size = len(prepared)
        channels = self.categories.class_count
        device = prepared[0]["memory"].device if prepared else next(self.parameters()).device
        dtype = prepared[0]["memory"].dtype if prepared else torch.float32
        n_max = max(int(item["proposal"].logits.shape[0]) for item in prepared)
        p_logits = torch.zeros((batch_size, n_max, channels), device=device, dtype=dtype)
        p_boxes = torch.zeros((batch_size, n_max, 4), device=device, dtype=dtype)
        p_active = torch.zeros((batch_size, n_max), dtype=torch.bool, device=device)
        for row, item in enumerate(prepared):
            proposal = item["proposal"]
            n = int(proposal.logits.shape[0])
            p_logits[row, :n] = proposal.logits
            p_boxes[row, :n] = proposal.boxes
            p_active[row, :n] = proposal.active
        return DetectorOutput(
            one_to_one=one_to_one,
            one_to_many=one_to_many,
            proposals=BranchOutput(p_logits, p_boxes, p_active),
            denoising=denoising_outputs,
            metadata=metadata,
        )


def build_detector(
    recipe: DetectionRecipe,
    fusion_recipe: SpatialFusionRecipe,
    *,
    categories: CategoryMap,
    executed_prefix: int,
    device: torch.device,
) -> DetectionModel:
    if not isinstance(recipe, DetectionRecipe):
        raise ValueError("build_detector needs a DetectionRecipe")
    model = DetectionModel(
        recipe,
        fusion_recipe,
        categories=categories,
        executed_prefix=executed_prefix,
    )
    return model.to(device)
