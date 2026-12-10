"""AlphaBalatro V2 Architecture (`PolicyV2`):
1. 5 Dedicated Semantic Global Context Tokens (Run/Econ/Boss, HandLevels, DeckComp, OwnedVouchers, Learner)
   instead of crushing 527 global floats into 1 overloaded CLS token.
2. Modern Transformer Backbone: RMSNorm + per-head QK-Norm (prevents attention entropy collapse / plasticity
   death over long PPO runs) + SwiGLU FFN + Flash/SDPA attention + 4-query Learned Attention Pooling readout.
3. Unified Flat `(kind, slot)` Action-Token Pointer Head: every legal shop item, voucher, booster, pack card,
   joker sell/move, consumable, play candidate, and discard candidate gets its own direct nonlinear token score
   and competes head-to-head with non-slot actions (`LeaveShop`, `Reroll`, `SkipBlind`, `RerollBoss`) in ONE
   unified softmax — eliminating `Kind(cls) -> Slot(h)` blindness and 1-slot voucher gradient starvation.
4. Rich per-token `shop_prev_mlp` on offered shop/pack jokers (`[delta_ln, delta_boss_clear, pos_flags]`).
"""
from __future__ import annotations

import math


def build_model_v2(
    torch,
    *,
    lay: dict[str, tuple[int, int, int]],
    engine_mod,
    hand_features_fn,
    groups: tuple[str, ...],
    slot_group: dict[int, str],
    n_kinds: int,
    n_values: int,
    max_hand: int,
    n_joker_tokens: int,
    hand_extra: int,
    never: tuple[int, ...],
    never_full: tuple[int, ...],
    move_card: int,
    use_consumable: int,
    pack_choose: int,
    play_kind: int,
    discard_kind: int,
    free_slot: int,
    d_free: int,
    d: int = 384,
    layers: int = 6,
    heads: int = 6,
    ff: int = 1024,
    discards: bool = True,
    effects: bool = True,
    full_actions: bool = True,
    no_move_card: bool = True,
    stage_head: bool = False,
):
    nn = torch.nn
    F = torch.nn.functional
    has_eff_keys = all(hasattr(engine_mod, k) for k in ("JOKER_KEYS", "CONSUMABLE_KEYS", "VOUCHER_KEYS"))
    use_effects = bool(effects and has_eff_keys)

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            inv = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
            return (x.float() * inv).to(x.dtype) * self.weight

    class SwiGLUBlock(nn.Module):
        def __init__(self, dim: int, n_heads: int, ff_dim: int):
            super().__init__()
            if dim % n_heads != 0:
                raise ValueError(f"d={dim} must be divisible by heads={n_heads}")
            self.n_heads = n_heads
            self.head_dim = dim // n_heads
            self.norm1 = RMSNorm(dim)
            self.qkv = nn.Linear(dim, 3 * dim, bias=False)
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
            self.o_proj = nn.Linear(dim, dim, bias=False)
            self.norm2 = RMSNorm(dim)
            self.w_gate_up = nn.Linear(dim, 2 * ff_dim, bias=False)
            self.w_down = nn.Linear(ff_dim, dim, bias=False)

        def forward(self, x, attn_mask):
            B, T, D = x.shape
            h = self.norm1(x)
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            q = self.q_norm(q.view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
            k = self.k_norm(k.view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
            v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(B, T, D))
            h2 = self.norm2(x)
            gate, up = self.w_gate_up(h2).chunk(2, dim=-1)
            x = x + self.w_down(F.silu(gate) * up)
            return x

    class AttnPool(nn.Module):
        def __init__(self, dim: int, n_queries: int = 4):
            super().__init__()
            self.n_queries = n_queries
            self.scale = 1.0 / math.sqrt(dim)
            self.queries = nn.Parameter(torch.randn(1, n_queries, dim) * (1.0 / math.sqrt(dim)))
            self.k_proj = nn.Linear(dim, dim, bias=False)
            self.v_proj = nn.Linear(dim, dim, bias=False)
            self.out_proj = nn.Linear(n_queries * dim, dim, bias=False)
            self.norm = RMSNorm(dim)

        def forward(self, h, present):
            B, _, D = h.shape
            k = self.k_proj(h)
            v = self.v_proj(h)
            scores = torch.einsum("qd,btd->bqt", self.queries[0], k).float() * self.scale
            scores = scores.masked_fill(~present[:, None, :], -1e9)
            w = torch.softmax(scores, dim=-1).to(v.dtype)
            pooled = torch.einsum("bqt,btd->bqd", w, v).reshape(B, self.n_queries * D)
            return self.norm(self.out_proj(pooled) + h[:, :5].mean(dim=1))

    # 5 semantic global token specs: (name, tuple of OBS_LAYOUT part names)
    GLOBAL_TOKEN_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("run", ("global", "pack_booster", "tail")),
        ("hands", ("hand_levels",)),
        ("deck", ("deck",)),
        ("vouchers", ("vouchers",)),
        ("learner", ("learner",)),
    )
    N_GLOBAL_TOKS = len(GLOBAL_TOKEN_SPECS)

    class PolicyV2(nn.Module):
        def __init__(self):
            super().__init__()
            self.arch = "v2"
            self.is_flat = True
            self.cfg = {
                "arch": "v2",
                "d": int(d),
                "layers": int(layers),
                "heads": int(heads),
                "ff": int(ff),
                "discards": bool(discards),
                "effects": bool(use_effects),
                "full_actions": bool(full_actions),
                "no_move_card": bool(no_move_card),
                "stage_head": bool(stage_head),
            }
            self.discards = bool(discards)
            self.effects = bool(use_effects)
            self.full_actions = bool(full_actions)
            self.no_move_card = bool(no_move_card)
            self.has_stage_head = bool(stage_head)
            self.lay = lay

            # 5 dedicated global projections
            self.glob_projs = nn.ModuleDict(
                {
                    name: nn.Linear(sum(lay[p][1] * lay[p][2] for p in parts), d)
                    for name, parts in GLOBAL_TOKEN_SPECS
                }
            )
            self.glob_tok_emb = nn.Embedding(N_GLOBAL_TOKS, d)

            # Object group projections
            self.proj = nn.ModuleDict(
                {g: nn.Linear(lay[g][2] + (hand_extra if g == "hand" else 0), d) for g in groups}
            )
            self.group_emb = nn.Embedding(len(groups), d)
            self.slot_emb = nn.Embedding(max_hand, d)
            self.joker_emb = nn.Embedding(n_joker_tokens + 1, d)

            if use_effects:
                from balatro_meta.item_effects import build_effect_tables

                tabs = build_effect_tables(
                    list(engine_mod.JOKER_KEYS),
                    list(engine_mod.CONSUMABLE_KEYS),
                    list(engine_mod.VOUCHER_KEYS),
                )
                self.register_buffer("joker_eff", torch.from_numpy(tabs["joker"]), persistent=False)
                self.register_buffer("cons_eff", torch.from_numpy(tabs["consumable"]), persistent=False)
                self.register_buffer("vouch_eff", torch.from_numpy(tabs["voucher"]), persistent=False)
                self.eff_joker = nn.Linear(tabs["joker"].shape[1], d, bias=False)
                self.eff_cons = nn.Linear(tabs["consumable"].shape[1], d, bias=False)
                self.eff_vouch = nn.Linear(tabs["voucher"].shape[1], d, bias=False)
                # Rich 4-feature shop/pack joker preview MLP: [delta_ln, delta_boss_clear, pos_ln, pos_boss]
                self.shop_prev_mlp = nn.Sequential(
                    nn.Linear(4, d // 2),
                    nn.SiLU(),
                    nn.Linear(d // 2, d, bias=False),
                )

            self.norm_in = RMSNorm(d)
            self.blocks = nn.ModuleList([SwiGLUBlock(d, heads, ff) for _ in range(layers)])
            self.norm_out = RMSNorm(d)
            self.pool = AttnPool(d, n_queries=4)

            # Token spans (0..4 are the 5 global context tokens; object groups start at 5).
            spans, at = {}, N_GLOBAL_TOKS
            for g in groups:
                spans[g] = (at, at + lay[g][1])
                at += lay[g][1]
            self.spans, self.n_tokens = spans, at
            self.n_in = max(s + k * w for s, k, w in lay.values())

            # Build flat (kind, slot) action table: non-slot actions first, then slot-indexed actions.
            flat_kind_list: list[int] = []
            flat_slot_list: list[int] = []
            flat_tok_list: list[int] = []
            flat_is_slot_list: list[bool] = []
            non_slot_kinds: list[int] = []
            slot_kinds_list: list[int] = []
            slot_toks_list: list[int] = []

            ks_to_flat = torch.zeros((n_kinds, max_hand + 1), dtype=torch.long)
            for k in range(n_kinds):
                if k not in slot_group:
                    idx = len(flat_kind_list)
                    flat_kind_list.append(k)
                    flat_slot_list.append(-1)
                    flat_tok_list.append(0)
                    flat_is_slot_list.append(False)
                    non_slot_kinds.append(k)
                    ks_to_flat[k, :] = idx
            self.n_non_slot = len(non_slot_kinds)

            for k in range(n_kinds):
                if k in slot_group:
                    g = slot_group[k]
                    a, b = spans[g]
                    n_s = b - a
                    base_idx = len(flat_kind_list)
                    for s in range(n_s):
                        idx = len(flat_kind_list)
                        flat_kind_list.append(k)
                        flat_slot_list.append(s)
                        flat_tok_list.append(a + s)
                        flat_is_slot_list.append(True)
                        slot_kinds_list.append(k)
                        slot_toks_list.append(a + s)
                        if s + 1 < max_hand + 1:
                            ks_to_flat[k, s + 1] = idx
                    # Fallback if slot == -1 is ever passed for a slot-indexed kind
                    fallback_s = free_slot if k == play_kind else (d_free if k == discard_kind else 0)
                    ks_to_flat[k, 0] = base_idx + min(fallback_s, n_s - 1)

            self.n_flat = len(flat_kind_list)
            self.register_buffer("flat_kind", torch.tensor(flat_kind_list, dtype=torch.long), persistent=False)
            self.register_buffer("flat_slot", torch.tensor(flat_slot_list, dtype=torch.long), persistent=False)
            self.register_buffer("flat_tok", torch.tensor(flat_tok_list, dtype=torch.long), persistent=False)
            self.register_buffer("flat_is_slot", torch.tensor(flat_is_slot_list, dtype=torch.bool), persistent=False)
            self.register_buffer("non_slot_kinds", torch.tensor(non_slot_kinds, dtype=torch.long), persistent=False)
            self.register_buffer("flat_slot_kinds", torch.tensor(slot_kinds_list, dtype=torch.long), persistent=False)
            self.register_buffer("flat_slot_toks", torch.tensor(slot_toks_list, dtype=torch.long), persistent=False)
            self.register_buffer("ks_to_flat", ks_to_flat, persistent=False)

            # Flat action spans per slot-indexed kind for O(1) flat_ok masking
            self.flat_kind_span: dict[int, tuple[int, int]] = {}
            for k in range(n_kinds):
                if k in slot_group:
                    start = int(ks_to_flat[k, 1].item())
                    n_s = spans[slot_group[k]][1] - spans[slot_group[k]][0]
                    self.flat_kind_span[k] = (start, start + n_s)

            # Unified Flat Action-Token Pointer Head
            self.kind_emb = nn.Embedding(n_kinds, d)
            self.global_act_head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, self.n_non_slot))
            self.q_act = nn.Linear(d, d, bias=False)
            self.k_act = nn.Linear(d, d, bias=False)
            self.act_token_mlp = nn.Sequential(
                nn.Linear(2 * d, d // 2),
                nn.SiLU(),
                nn.Linear(d // 2, 1),
            )

            # Secondary conditional heads: `to` (MOVE_JOKER destination) and `cards` (card selections)
            self.q_to = nn.Linear(d, d, bias=False)
            self.k_to = nn.Linear(d, d, bias=False)
            self.card_head = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 1))

            # Value and optional 25-way ending-stage head
            self.value_head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, n_values))
            nn.init.zeros_(self.value_head[-1].weight)
            nn.init.zeros_(self.value_head[-1].bias)
            if self.has_stage_head:
                self.stage_head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 25))

            group_of = torch.zeros(n_kinds, at, dtype=torch.bool)
            for k, g in slot_group.items():
                a, b = spans[g]
                group_of[k, a:b] = True
            self.register_buffer("group_of", group_of, persistent=False)
            allowed = torch.ones(n_kinds, dtype=torch.bool)
            self.register_buffer("allowed", allowed, persistent=False)
            self._refresh_allowed()

        def _refresh_allowed(self) -> None:
            self.allowed.fill_(True)
            self.allowed[list(never_full if self.full_actions else never)] = False
            if self.no_move_card:
                self.allowed[move_card] = False

        def set_full_actions(self, on: bool) -> None:
            self.full_actions = bool(on)
            self.cfg["full_actions"] = self.full_actions
            self._refresh_allowed()

        def set_no_move_card(self, on: bool) -> None:
            self.no_move_card = bool(on)
            self.cfg["no_move_card"] = self.no_move_card
            self._refresh_allowed()

        @staticmethod
        def _joker_ids(scalar, has):
            ids = torch.round(scalar.float() * n_joker_tokens).long().clamp(0, n_joker_tokens - 1)
            return torch.where(has, ids, torch.full_like(ids, n_joker_tokens))

        def encode(self, x):
            """Returns `(h, present, ctx)` where `h` is `(B, 85, d)`, `present` is `(B, 85)`, `ctx` is `(B, d)`."""
            B = x.shape[0]
            if x.shape[1] < self.n_in:
                x = F.pad(x, (0, self.n_in - x.shape[1]))
            sq = torch.sign(x) * torch.log1p(torch.abs(x))
            toks, present = [], []

            # 5 dedicated global semantic tokens
            for g_idx, (name, parts) in enumerate(GLOBAL_TOKEN_SPECS):
                vec = torch.cat([sq[:, s : s + n * w] for s, n, w in (self.lay[p] for p in parts)], dim=1)
                tok = self.glob_projs[name](vec) + self.glob_tok_emb.weight[g_idx]
                toks.append(tok[:, None, :])
            present.append(torch.ones(B, N_GLOBAL_TOKS, dtype=torch.bool, device=x.device))

            prev5 = None
            in_shop = None
            in_pack = None
            if self.effects and "learner" in self.lay:
                ls, _, lw = self.lay["learner"]
                gs = self.lay["global"][0]
                if lw >= 24 and x.shape[1] >= ls + 24:
                    prev5 = x[:, ls + 14 : ls + 24].reshape(B, 5, 2).float()
                    in_shop = x[:, gs + 3] > 0.5
                    in_pack = x[:, gs + 5] > 0.5

            for gi, g in enumerate(groups):
                s, n, w = self.lay[g]
                raw = x[:, s : s + n * w].reshape(B, n, w)
                feats = sq[:, s : s + n * w].reshape(B, n, w)
                if g == "hand":
                    feats = torch.cat([hand_features_fn(torch, raw), feats], -1)
                t = self.proj[g](feats) + self.group_emb.weight[gi] + self.slot_emb.weight[:n][None]
                if g == "jokers":
                    j_ids = self._joker_ids(raw[..., 1], raw[..., 0] > 0)
                    t = t + self.joker_emb(j_ids)
                    if self.effects:
                        t = t + self.eff_joker(self.joker_eff[j_ids])
                    p = raw[..., 0] > 0
                elif g in ("shop_row", "pack"):
                    is_joker = raw[..., 0] > 0
                    j_ids = self._joker_ids(raw[..., 4], is_joker)
                    t = t + self.joker_emb(j_ids)
                    if self.effects:
                        t = t + self.eff_joker(self.joker_eff[j_ids])
                        if prev5 is not None:
                            ph_ok = in_shop if g == "shop_row" else in_pack
                            pv = prev5[:, :n]
                            pv4 = torch.cat(
                                [pv, (pv[..., 0:1] > 0.0).float(), (pv[..., 1:2] > 0.0).float()],
                                dim=-1,
                            )
                            t = t + self.shop_prev_mlp(pv4) * (is_joker & ph_ok[:, None]).unsqueeze(-1)
                        jw = self.lay["jokers"][2]
                        nc = self.cons_eff.shape[0]
                        c_oh = raw[..., 3 + jw : 3 + jw + nc].float() * (raw[..., 1:2] > 0)
                        t = t + self.eff_cons(c_oh @ self.cons_eff)
                    p = raw[..., 0:3].sum(-1) > 0
                else:
                    if self.effects and g == "consumables":
                        nc = self.cons_eff.shape[0]
                        c_oh = raw[..., 1 : 1 + nc].float() * (raw[..., 0:1] > 0)
                        t = t + self.eff_cons(c_oh @ self.cons_eff)
                    elif self.effects and g == "shop_vouchers":
                        nv = self.vouch_eff.shape[0]
                        v_oh = raw[..., 1 : 1 + nv].float() * (raw[..., 0:1] > 0)
                        t = t + self.eff_vouch(v_oh @ self.vouch_eff)
                    p = raw[..., 0] > 0
                if g == "dcands" and not self.discards:
                    p = torch.zeros_like(p)
                toks.append(t)
                present.append(p)

            h = self.norm_in(torch.cat(toks, dim=1))
            pres = torch.cat(present, dim=1)
            # SDPA boolean mask: True = attend, False = masked out.
            attn_mask = pres[:, None, None, :]
            for blk in self.blocks:
                h = blk(h, attn_mask)
            h = self.norm_out(h)
            ctx = self.pool(h, pres)
            return h, pres, ctx

        def flat_logits(self, h, ctx, flat_ok):
            """Unified flat `(kind, slot)` logits `(B, N_FLAT)` over all legal actions simultaneously."""
            g_scores = self.global_act_head(ctx).float()
            h_s = h[:, self.flat_slot_toks]
            q_ctx = ctx[:, None, :] + self.kind_emb(self.flat_slot_kinds)[None, :, :]
            dot = (self.q_act(q_ctx) * self.k_act(h_s)).sum(-1) / math.sqrt(h.shape[-1])
            mlp_s = self.act_token_mlp(torch.cat([h_s, q_ctx], dim=-1)).squeeze(-1)
            s_scores = (dot + mlp_s).float()
            logits = torch.cat([g_scores, s_scores], dim=1)
            return logits.masked_fill(~flat_ok, -1e9)

        def to_logits(self, h, present, ctx, kind, slot_tok):
            src = h[torch.arange(h.shape[0], device=h.device), slot_tok]
            q = self.q_to(ctx + self.kind_emb(kind) + src)
            logits = torch.einsum("bd,btd->bt", q, self.k_to(h)).float() / math.sqrt(q.shape[-1])
            ok = self.group_of[kind] & present
            ok[torch.arange(h.shape[0], device=h.device), slot_tok] = False
            return logits.masked_fill(~ok, -1e9), ok

        def card_logits(self, h, present, ctx, kind, slot_tok, forced):
            a, b = self.spans["hand"]
            with_slot = (kind == use_consumable) | (kind == pack_choose)
            src = h[torch.arange(h.shape[0], device=h.device), slot_tok] * with_slot[:, None]
            q = (ctx + self.kind_emb(kind) + src)[:, None, :].expand(-1, b - a, -1)
            logits = self.card_head(torch.cat([h[:, a:b], q], -1)).squeeze(-1).float()
            here = present[:, a:b]
            logits = torch.where(forced & here, torch.full_like(logits, 30.0), logits)
            return logits.masked_fill(~here, -1e9), here

        def value(self, ctx):
            return self.value_head(ctx).float()

        def stage_logits(self, ctx):
            return self.stage_head(ctx).float() if self.has_stage_head else None

    return PolicyV2()
