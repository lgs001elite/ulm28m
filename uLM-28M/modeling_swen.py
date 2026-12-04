from __future__ import annotations

import math
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
from transformers import GenerationMixin, PreTrainedModel
from transformers.activations import ACT2FN
from transformers.modeling_outputs import CausalLMOutputWithPast

try:
    from .configuration_swen import SwenConfig
except ImportError:
    from configuration_swen import SwenConfig


LegacyCache = Tuple[Tuple[torch.Tensor, torch.Tensor], ...]


def _to_legacy_cache(past_key_values) -> Optional[LegacyCache]:
    """Normalize cache input and discard empty placeholder entries."""
    if past_key_values is None:
        return None

    if hasattr(past_key_values, "to_legacy_cache"):
        past_key_values = past_key_values.to_legacy_cache()

    if not isinstance(past_key_values, (tuple, list)):
        raise TypeError(
            "Unsupported past_key_values type: "
            f"{type(past_key_values).__name__}"
        )

    if len(past_key_values) == 0:
        return None

    normalized = []
    has_real_cache = False

    for layer_cache in past_key_values:
        if layer_cache is None:
            normalized.append(None)
            continue

        if not isinstance(layer_cache, (tuple, list)) or len(layer_cache) < 2:
            normalized.append(None)
            continue

        key_states, value_states = layer_cache[0], layer_cache[1]

        if torch.is_tensor(key_states) and torch.is_tensor(value_states):
            normalized.append((key_states, value_states))
            has_real_cache = True
        else:
            normalized.append(None)

    return tuple(normalized) if has_real_cache else None


def _cache_length(past_key_values) -> int:
    """Return cached sequence length; empty placeholders count as zero."""
    legacy = _to_legacy_cache(past_key_values)
    if legacy is None:
        return 0

    for layer_cache in legacy:
        if layer_cache is None:
            continue

        key_states, value_states = layer_cache

        if not torch.is_tensor(key_states) or not torch.is_tensor(value_states):
            continue

        return int(key_states.shape[1])

    return 0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(
            x.pow(2).mean(-1, keepdim=True) + self.eps
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * self._norm(x.float()).type_as(x)


def precompute_freqs_cis(
    dim: int,
    end: int = 32 * 1024,
    rope_base: float = 1e6,
    rope_scaling: Optional[dict] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (
        rope_base
        ** (
            torch.arange(0, dim, 2)[: dim // 2].float()
            / dim
        )
    )

    if rope_scaling is not None:
        original_max = rope_scaling.get(
            "original_max_position_embeddings", 2048
        )
        factor = rope_scaling.get("factor", 4)
        beta_fast = rope_scaling.get("beta_fast", 4.0)
        beta_slow = rope_scaling.get("beta_slow", 1.0)

        if end / original_max > 1.0:
            correction_dim = next(
                (
                    i
                    for i in range(dim // 2)
                    if 2 * math.pi / freqs[i] > original_max
                ),
                dim // 2,
            )
            power = (
                torch.arange(0, dim // 2, device=freqs.device).float()
                / max(dim // 2 - 1, 1)
            )
            beta = beta_slow + (beta_fast - beta_slow) * power
            scale = torch.where(
                torch.arange(dim // 2, device=freqs.device)
                < correction_dim,
                (beta * factor - beta + 1) / (beta * factor),
                1.0 / factor,
            )
            freqs = freqs * scale

    positions = torch.arange(end, device=freqs.device)
    freqs = torch.outer(positions, freqs).float()

    freqs_cos = torch.cat(
        [torch.cos(freqs), torch.cos(freqs)],
        dim=-1,
    )
    freqs_sin = torch.cat(
        [torch.sin(freqs), torch.sin(freqs)],
        dim=-1,
    )
    return freqs_cos, freqs_sin


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat(
            (-x[..., half:], x[..., :half]),
            dim=-1,
        )

    q_embed = (
        q * cos.unsqueeze(unsqueeze_dim)
        + rotate_half(q) * sin.unsqueeze(unsqueeze_dim)
    )
    k_embed = (
        k * cos.unsqueeze(unsqueeze_dim)
        + rotate_half(k) * sin.unsqueeze(unsqueeze_dim)
    )
    return q_embed, k_embed


def repeat_kv(x: torch.Tensor, repeats: int) -> torch.Tensor:
    batch_size, seq_len, kv_heads, head_dim = x.shape

    if repeats == 1:
        return x

    return (
        x[:, :, :, None, :]
        .expand(
            batch_size,
            seq_len,
            kv_heads,
            repeats,
            head_dim,
        )
        .reshape(
            batch_size,
            seq_len,
            kv_heads * repeats,
            head_dim,
        )
    )


def _normalize_attention_mask(
    attention_mask: torch.Tensor,
    batch_size: int,
    total_kv_length: int,
    device: torch.device,
) -> torch.Tensor:
    if attention_mask.ndim != 2:
        raise ValueError(
            "attention_mask must have shape [batch, sequence], "
            f"got {tuple(attention_mask.shape)}"
        )

    if attention_mask.shape[0] != batch_size:
        raise ValueError(
            "attention_mask batch size does not match input batch size"
        )

    attention_mask = attention_mask.to(device=device)

    current_length = attention_mask.shape[-1]

    if current_length > total_kv_length:
        attention_mask = attention_mask[:, -total_kv_length:]
    elif current_length < total_kv_length:
        prefix = torch.ones(
            (
                batch_size,
                total_kv_length - current_length,
            ),
            dtype=attention_mask.dtype,
            device=device,
        )
        attention_mask = torch.cat(
            [prefix, attention_mask],
            dim=-1,
        )

    return attention_mask


class Attention(nn.Module):
    def __init__(self, config: SwenConfig):
        super().__init__()

        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = (
            self.num_attention_heads // self.num_key_value_heads
        )
        self.head_dim = (
            config.hidden_size // config.num_attention_heads
        )
        self.dropout = config.dropout

        self.q_proj = nn.Linear(
            config.hidden_size,
            self.num_attention_heads * self.head_dim,
            bias=False,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=False,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=False,
        )
        self.o_proj = nn.Linear(
            self.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=False,
        )

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        past_key_value: Optional[
            Tuple[torch.Tensor, torch.Tensor]
        ] = None,
        use_cache: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor,
        Optional[Tuple[torch.Tensor, torch.Tensor]],
    ]:
        batch_size, query_length, _ = hidden_states.shape

        query_states = self.q_proj(hidden_states).view(
            batch_size,
            query_length,
            self.num_attention_heads,
            self.head_dim,
        )
        key_states = self.k_proj(hidden_states).view(
            batch_size,
            query_length,
            self.num_key_value_heads,
            self.head_dim,
        )
        value_states = self.v_proj(hidden_states).view(
            batch_size,
            query_length,
            self.num_key_value_heads,
            self.head_dim,
        )

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(
            query_states,
            key_states,
            cos[:query_length],
            sin[:query_length],
        )

        past_length = 0

        if past_key_value is not None:
            past_key, past_value = past_key_value
            past_length = int(past_key.shape[1])
            key_states = torch.cat(
                [past_key, key_states],
                dim=1,
            )
            value_states = torch.cat(
                [past_value, value_states],
                dim=1,
            )

        present_key_value = (
            (key_states, value_states)
            if use_cache
            else None
        )

        key_states_for_attention = repeat_kv(
            key_states,
            self.num_key_value_groups,
        ).transpose(1, 2)
        value_states_for_attention = repeat_kv(
            value_states,
            self.num_key_value_groups,
        ).transpose(1, 2)
        query_states = query_states.transpose(1, 2)

        total_kv_length = key_states_for_attention.shape[-2]

        attention_scores = (
            query_states
            @ key_states_for_attention.transpose(-2, -1)
        ) / math.sqrt(self.head_dim)

        query_positions = (
            torch.arange(
                query_length,
                device=attention_scores.device,
            )
            + past_length
        ).unsqueeze(-1)
        key_positions = torch.arange(
            total_kv_length,
            device=attention_scores.device,
        ).unsqueeze(0)

        causal_mask = key_positions > query_positions
        attention_scores = attention_scores.masked_fill(
            causal_mask.unsqueeze(0).unsqueeze(0),
            float("-inf"),
        )

        if attention_mask is not None:
            normalized_mask = _normalize_attention_mask(
                attention_mask=attention_mask,
                batch_size=batch_size,
                total_kv_length=total_kv_length,
                device=attention_scores.device,
            )
            invalid_keys = normalized_mask == 0
            attention_scores = attention_scores.masked_fill(
                invalid_keys[:, None, None, :],
                float("-inf"),
            )

        attention_probs = F.softmax(
            attention_scores.float(),
            dim=-1,
        ).type_as(query_states)
        attention_probs = self.attn_dropout(attention_probs)

        attention_output = (
            attention_probs @ value_states_for_attention
        )
        attention_output = attention_output.transpose(
            1, 2
        ).reshape(
            batch_size,
            query_length,
            -1,
        )
        attention_output = self.resid_dropout(
            self.o_proj(attention_output)
        )

        return attention_output, present_key_value


class FeedForward(nn.Module):
    def __init__(self, config: SwenConfig):
        super().__init__()

        if config.intermediate_size is None:
            intermediate_size = int(
                config.hidden_size * 8 / 3
            )
            config.intermediate_size = 64 * (
                (intermediate_size + 63) // 64
            )

        self.gate_proj = nn.Linear(
            config.hidden_size,
            config.intermediate_size,
            bias=False,
        )
        self.down_proj = nn.Linear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
        )
        self.up_proj = nn.Linear(
            config.hidden_size,
            config.intermediate_size,
            bias=False,
        )
        self.dropout = nn.Dropout(config.dropout)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(
            self.down_proj(
                self.act_fn(self.gate_proj(x))
                * self.up_proj(x)
            )
        )


class SwenBlock(nn.Module):
    def __init__(
        self,
        layer_id: int,
        config: SwenConfig,
    ):
        super().__init__()

        self.layer_id = layer_id
        self.self_attn = Attention(config)
        self.input_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.mlp = FeedForward(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[
            torch.Tensor,
            torch.Tensor,
        ],
        past_key_value: Optional[
            Tuple[torch.Tensor, torch.Tensor]
        ] = None,
        use_cache: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings=position_embeddings,
            past_key_value=past_key_value,
            use_cache=use_cache,
            attention_mask=attention_mask,
        )
        hidden_states = hidden_states + residual

        hidden_states = hidden_states + self.mlp(
            self.post_attention_layernorm(hidden_states)
        )

        return hidden_states, present_key_value


class SwenModel(nn.Module):
    def __init__(self, config: SwenConfig):
        super().__init__()

        self.config = config
        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
        )
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList(
            [
                SwenBlock(layer_id, config)
                for layer_id in range(
                    config.num_hidden_layers
                )
            ]
        )
        self.norm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )

        freqs_cos, freqs_sin = precompute_freqs_cis(
            dim=(
                config.hidden_size
                // config.num_attention_heads
            ),
            end=config.max_position_embeddings,
            rope_base=config.rope_theta,
            rope_scaling=config.rope_scaling,
        )
        self.register_buffer(
            "freqs_cos",
            freqs_cos,
            persistent=False,
        )
        self.register_buffer(
            "freqs_sin",
            freqs_sin,
            persistent=False,
        )

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values=None,
        use_cache: bool = False,
        **kwargs,
    ):
        if input_ids is None:
            raise ValueError("input_ids is required")

        _, sequence_length = input_ids.shape

        legacy_cache = _to_legacy_cache(
            past_key_values
        )

        if legacy_cache is None:
            layer_caches: List[
                Optional[
                    Tuple[torch.Tensor, torch.Tensor]
                ]
            ] = [None] * len(self.layers)
            start_position = 0
        else:
            layer_caches = list(legacy_cache)

            if len(layer_caches) < len(self.layers):
                layer_caches.extend(
                    [None]
                    * (
                        len(self.layers)
                        - len(layer_caches)
                    )
                )
            elif len(layer_caches) > len(self.layers):
                raise ValueError(
                    "past_key_values contains more layers "
                    "than the model"
                )

            start_position = _cache_length(
                legacy_cache
            )

        end_position = (
            start_position + sequence_length
        )

        if end_position > self.freqs_cos.shape[0]:
            raise ValueError(
                f"Sequence position {end_position} exceeds "
                f"max_position_embeddings="
                f"{self.freqs_cos.shape[0]}"
            )

        hidden_states = self.dropout(
            self.embed_tokens(input_ids)
        )

        position_embeddings = (
            self.freqs_cos[
                start_position:end_position
            ],
            self.freqs_sin[
                start_position:end_position
            ],
        )

        presents = []

        for layer, layer_cache in zip(
            self.layers,
            layer_caches,
        ):
            hidden_states, present = layer(
                hidden_states,
                position_embeddings=position_embeddings,
                past_key_value=layer_cache,
                use_cache=use_cache,
                attention_mask=attention_mask,
            )
            presents.append(present)

        hidden_states = self.norm(hidden_states)

        return (
            hidden_states,
            tuple(presents) if use_cache else None,
        )


class SwenForCausalLM(
    PreTrainedModel,
    GenerationMixin,
):
    config_class = SwenConfig
    base_model_prefix = "model"
    main_input_name = "input_ids"
    _tied_weights_keys = ["lm_head.weight"]
    _supports_cache_class = False
    _supports_static_cache = False

    def __init__(self, config: SwenConfig):
        super().__init__(config)

        self.model = SwenModel(config)
        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
        )

        self.post_init()
        self.tie_weights()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value
        self.tie_weights()

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value
        self.tie_weights()

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.Tensor,
        past_key_values=None,
        attention_mask: Optional[
            torch.Tensor
        ] = None,
        **kwargs,
    ):
        legacy_cache = _to_legacy_cache(
            past_key_values
        )
        past_length = _cache_length(
            legacy_cache
        )

        if past_length > 0:
            if input_ids.shape[1] > past_length:
                input_ids = input_ids[
                    :,
                    past_length:,
                ]
            else:
                input_ids = input_ids[:, -1:]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "past_key_values": legacy_cache,
            "use_cache": kwargs.get(
                "use_cache",
                self.config.use_cache,
            ),
        }

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[
            torch.Tensor
        ] = None,
        past_key_values=None,
        labels: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        logits_to_keep: Union[
            int,
            torch.Tensor,
        ] = 0,
        **kwargs,
    ):
        use_cache = (
            self.config.use_cache
            if use_cache is None
            else use_cache
        )
        return_dict = (
            self.config.use_return_dict
            if return_dict is None
            else return_dict
        )

        hidden_states, next_cache = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **kwargs,
        )

        if labels is not None:
            selected_hidden_states = hidden_states
        elif isinstance(logits_to_keep, int):
            if logits_to_keep > 0:
                selected_hidden_states = hidden_states[
                    :,
                    -logits_to_keep:,
                    :,
                ]
            else:
                selected_hidden_states = hidden_states
        else:
            selected_hidden_states = hidden_states[
                :,
                logits_to_keep,
                :,
            ]

        logits = self.lm_head(
            selected_hidden_states
        )

        loss = None

        if labels is not None:
            shift_logits = logits[
                :,
                :-1,
                :,
            ].contiguous()
            shift_labels = labels[
                :,
                1:,
            ].contiguous()

            loss = F.cross_entropy(
                shift_logits.view(
                    -1,
                    shift_logits.size(-1),
                ),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        if not return_dict:
            output = (
                logits,
                next_cache,
            )
            return (
                (loss,) + output
                if loss is not None
                else output
            )

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=next_cache,
        )


__all__ = [
    "SwenConfig",
    "SwenModel",
    "SwenForCausalLM",
]
