import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast

try:
    from .configuration_petal_llm import PetalLlmConfig
except ImportError:
    from configuration_petal_llm import PetalLlmConfig


class PetalLlmRMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        n = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * n).type_as(x) * self.w


def petal_rope_cache(T, hd, device, theta=10000.0):
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, device=device).float() / hd))
    f = torch.outer(torch.arange(T, device=device).float(), inv)
    return f.cos(), f.sin()


def petal_apply_rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    if cos.dim() == 2:
        cos, sin = cos[: x.size(2)], sin[: x.size(2)]
    else:
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2).type_as(x)


class PetalLlmAttention(nn.Module):
    def __init__(self, config: PetalLlmConfig):
        super().__init__()
        d = config.hidden_size
        self.h = config.num_attention_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, past_key_value=None, attn_mask=None, layer_idx=0):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        q, k = petal_apply_rope(q, cos, sin), petal_apply_rope(k, cos, sin)
        past_len = 0
        if past_key_value is not None:
            if isinstance(past_key_value, tuple):
                past_len = past_key_value[0].size(2)
                k = torch.cat([past_key_value[0], k], dim=2)
                v = torch.cat([past_key_value[1], v], dim=2)
            else:
                past_len = past_key_value.get_seq_length(layer_idx)
                k, v = past_key_value.update(k, v, layer_idx)
        if attn_mask is not None:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        elif past_len > 0:
            if T == 1:
                y = F.scaled_dot_product_attention(q, k, v)
            else:
                rows = torch.arange(past_len, past_len + T, device=x.device)[:, None]
                cols = torch.arange(past_len + T, device=x.device)[None, :]
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=cols <= rows)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = self.o(y.transpose(1, 2).reshape(B, T, C))
        return out, (k, v)


class PetalLlmSwiGLU(nn.Module):
    def __init__(self, config: PetalLlmConfig):
        super().__init__()
        d, ffn = config.hidden_size, config.intermediate_size
        self.w1 = nn.Linear(d, ffn, bias=False)
        self.w3 = nn.Linear(d, ffn, bias=False)
        self.w2 = nn.Linear(ffn, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class PetalLlmBlock(nn.Module):
    def __init__(self, config: PetalLlmConfig):
        super().__init__()
        self.n1, self.n2 = PetalLlmRMSNorm(config.hidden_size, config.rms_norm_eps), PetalLlmRMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.attn, self.mlp = PetalLlmAttention(config), PetalLlmSwiGLU(config)

    def forward(self, x, cos, sin, past_key_value=None, attn_mask=None, layer_idx=0):
        attn, cache = self.attn(
            self.n1(x), cos, sin, past_key_value=past_key_value, attn_mask=attn_mask, layer_idx=layer_idx
        )
        x = x + attn
        return x + self.mlp(self.n2(x)), cache


class PetalLlmForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = PetalLlmConfig
    base_model_prefix = "petal_llm"
    supports_gradient_checkpointing = False
    _tied_weights_keys = {"head.weight": "emb.weight"}

    def __init__(self, config: PetalLlmConfig):
        super().__init__(config)
        self.config = config
        self.emb = nn.Embedding(config.vocab_size, config.hidden_size)
        self.blocks = nn.ModuleList(PetalLlmBlock(config) for _ in range(config.num_hidden_layers))
        self.norm = PetalLlmRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.head.weight = self.emb.weight
        cos, sin = petal_rope_cache(
            config.max_position_embeddings,
            config.hidden_size // config.num_attention_heads,
            "cpu",
            config.rope_theta,
        )
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.post_init()
        for n, p in self.named_parameters():
            if n.endswith("attn.o.weight") or n.endswith("mlp.w2.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * config.num_hidden_layers))

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, 0.0, 0.02)
        elif module is self:
            cos, sin = petal_rope_cache(
                self.config.max_position_embeddings,
                self.config.hidden_size // self.config.num_attention_heads,
                self.cos.device,
                self.config.rope_theta,
            )
            self.cos.copy_(cos)
            self.sin.copy_(sin)

    def get_input_embeddings(self):
        return self.emb

    def set_input_embeddings(self, value):
        self.emb = value

    def get_output_embeddings(self):
        return self.head

    def set_output_embeddings(self, value):
        self.head = value

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        labels=None,
        use_cache=None,
        **kwargs,
    ):
        if input_ids is None:
            raise ValueError("input_ids is required")
        if use_cache is None:
            use_cache = bool(getattr(self.config, "use_cache", True))
        tuple_cache = isinstance(past_key_values, tuple)
        if not use_cache and past_key_values is not None and not tuple_cache:
            if hasattr(past_key_values, "layers"):
                pairs = [(layer.keys, layer.values) for layer in past_key_values.layers]
            else:
                pairs = list(zip(past_key_values.key_cache, past_key_values.value_cache))
            tuple_cache = True
        elif tuple_cache:
            pairs = list(past_key_values)
        else:
            pairs = None
        if tuple_cache:
            past_len = pairs[0][0].size(2) if pairs else 0
        else:
            if use_cache and past_key_values is None:
                past_key_values = DynamicCache(config=self.config)
            past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
        B, T = input_ids.shape
        if position_ids is None:
            positions = torch.arange(past_len, past_len + T, device=input_ids.device).unsqueeze(0).expand(B, T)
        else:
            positions = position_ids
        limit = max(past_len + T, int(positions.max()) + 1 if positions.numel() else 0)
        if limit > self.config.max_position_embeddings:
            raise ValueError(
                f"position {limit - 1} exceeds model context {self.config.max_position_embeddings}"
            )
        cos, sin = self.cos[positions], self.sin[positions]
        attn_mask = None
        if attention_mask is not None:
            key_slots = torch.arange(past_len + T, device=input_ids.device)
            query_slots = torch.arange(past_len, past_len + T, device=input_ids.device)
            allowed = key_slots[None, :] <= query_slots[:, None]
            allowed = allowed[None, :, :] & attention_mask.bool()[:, None, :]
            empty = ~allowed.any(dim=-1)
            safe = allowed.clone()
            safe[..., 0] = safe[..., 0] | empty
            attn_mask = safe[:, None, :, :]
        x = self.emb(input_ids)
        updated_pairs = []
        for i, b in enumerate(self.blocks):
            pair = pairs[i] if tuple_cache and i < len(pairs) else None
            x, cache = b(x, cos, sin, past_key_value=pair if tuple_cache else past_key_values,
                         attn_mask=attn_mask, layer_idx=i)
            if tuple_cache:
                updated_pairs.append(cache)
        logits = self.head(self.norm(x))
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.float().view(-1, shift_logits.size(-1)), shift_labels.view(-1)
            )
        if tuple_cache:
            out_cache = tuple(updated_pairs) if use_cache else None
        else:
            out_cache = past_key_values if use_cache else None
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=out_cache)


try:
    from transformers import AutoConfig, AutoModelForCausalLM

    AutoConfig.register("petal_llm", PetalLlmConfig)
    AutoModelForCausalLM.register(PetalLlmConfig, PetalLlmForCausalLM)
except Exception:
    pass
