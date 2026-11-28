"""Structured static feature tables for all 150 jokers, 52 consumables, and 32 vouchers.

Every item is described by compact numeric indicators of its game mechanics (scoring role,
scaling trigger, economy, hand/suit/rank conditions, pack/slot/rule effects) so the policy
transformer can generalize across rare jokers, consumables, and vouchers from update 1 rather
than relying solely on sparse ID embeddings.

No game text or scripts are copied here; features are our own numeric summaries keyed by the
engine's canonical item keys (`_engine.JOKER_KEYS`, `CONSUMABLE_KEYS`, `VOUCHER_KEYS`).
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------- Joker features (36 dims)
JOKER_FEAT_NAMES = (
    # Core scoring outputs (0..7)
    "chips", "mult", "xmult", "retrigger_play", "retrigger_held", "copy_joker", "rule_change", "saves_run",
    # Scaling & lifecycle (8..13)
    "scales_chips", "scales_mult", "scales_xmult", "decays_or_perishes", "destroys_cards", "destroys_jokers",
    # Economy & generation (14..20)
    "gives_money", "scales_with_money", "makes_tarot", "makes_planet", "makes_spectral", "makes_joker_or_card", "shop_econ",
    # Trigger scope (21..26)
    "on_played_card", "on_held_card", "on_discard", "on_hand_played", "on_blind_or_shop", "on_end_of_round",
    # Condition families (27..35)
    "cond_hand_type", "cond_suit", "cond_face", "cond_rank", "cond_card_mod", "cond_deck_size",
    "cond_hands_discards", "cond_jokers", "extra_hand_or_discard_or_size",
)
N_JOKER_FEATS = len(JOKER_FEAT_NAMES)
_JF = {name: i for i, name in enumerate(JOKER_FEAT_NAMES)}

_JOKER_TAGS: dict[str, tuple[str, ...]] = {
    "j_joker": ("mult", "on_hand_played"),
    "j_greedy_joker": ("mult", "on_played_card", "cond_suit"),
    "j_lusty_joker": ("mult", "on_played_card", "cond_suit"),
    "j_wrathful_joker": ("mult", "on_played_card", "cond_suit"),
    "j_gluttenous_joker": ("mult", "on_played_card", "cond_suit"),
    "j_jolly": ("mult", "on_hand_played", "cond_hand_type"),
    "j_zany": ("mult", "on_hand_played", "cond_hand_type"),
    "j_mad": ("mult", "on_hand_played", "cond_hand_type"),
    "j_crazy": ("mult", "on_hand_played", "cond_hand_type"),
    "j_droll": ("mult", "on_hand_played", "cond_hand_type"),
    "j_sly": ("chips", "on_hand_played", "cond_hand_type"),
    "j_wily": ("chips", "on_hand_played", "cond_hand_type"),
    "j_clever": ("chips", "on_hand_played", "cond_hand_type"),
    "j_devious": ("chips", "on_hand_played", "cond_hand_type"),
    "j_crafty": ("chips", "on_hand_played", "cond_hand_type"),
    "j_half": ("mult", "on_hand_played", "cond_hand_type"),
    "j_stencil": ("xmult", "on_hand_played", "cond_jokers"),
    "j_four_fingers": ("rule_change", "cond_hand_type"),
    "j_mime": ("retrigger_held", "on_held_card", "on_end_of_round"),
    "j_credit_card": ("shop_econ", "gives_money"),
    "j_ceremonial": ("mult", "scales_mult", "destroys_jokers", "on_blind_or_shop", "cond_jokers"),
    "j_banner": ("chips", "on_hand_played", "cond_hands_discards"),
    "j_mystic_summit": ("mult", "on_hand_played", "cond_hands_discards"),
    "j_marble": ("makes_joker_or_card", "on_blind_or_shop", "cond_card_mod"),
    "j_loyalty_card": ("xmult", "on_hand_played", "cond_hands_discards"),
    "j_8_ball": ("makes_tarot", "on_played_card", "cond_rank"),
    "j_misprint": ("mult", "on_hand_played"),
    "j_dusk": ("retrigger_play", "on_played_card", "cond_hands_discards"),
    "j_raised_fist": ("mult", "on_held_card", "cond_rank"),
    "j_chaos": ("shop_econ", "on_blind_or_shop"),
    "j_fibonacci": ("mult", "on_played_card", "cond_rank"),
    "j_steel_joker": ("xmult", "scales_xmult", "on_hand_played", "cond_card_mod"),
    "j_scary_face": ("chips", "on_played_card", "cond_face"),
    "j_abstract": ("mult", "on_hand_played", "cond_jokers"),
    "j_delayed_grat": ("gives_money", "on_end_of_round", "cond_hands_discards"),
    "j_hack": ("retrigger_play", "on_played_card", "cond_rank"),
    "j_pareidolia": ("rule_change", "cond_face"),
    "j_gros_michel": ("mult", "decays_or_perishes", "on_hand_played", "on_end_of_round"),
    "j_even_steven": ("mult", "on_played_card", "cond_rank"),
    "j_odd_todd": ("chips", "on_played_card", "cond_rank"),
    "j_scholar": ("chips", "mult", "on_played_card", "cond_rank"),
    "j_business": ("gives_money", "on_played_card", "cond_face"),
    "j_supernova": ("mult", "scales_mult", "on_hand_played", "cond_hand_type"),
    "j_ride_the_bus": ("mult", "scales_mult", "on_hand_played", "cond_face"),
    "j_space": ("makes_planet", "on_hand_played", "cond_hand_type"),
    "j_egg": ("gives_money", "shop_econ", "on_end_of_round"),
    "j_burglar": ("extra_hand_or_discard_or_size", "rule_change", "on_blind_or_shop", "cond_hands_discards"),
    "j_blackboard": ("xmult", "on_held_card", "cond_suit"),
    "j_runner": ("chips", "scales_chips", "on_hand_played", "cond_hand_type"),
    "j_ice_cream": ("chips", "decays_or_perishes", "on_hand_played"),
    "j_dna": ("makes_joker_or_card", "on_hand_played", "cond_hands_discards"),
    "j_splash": ("rule_change", "on_played_card"),
    "j_blue_joker": ("chips", "on_hand_played", "cond_deck_size"),
    "j_sixth_sense": ("makes_spectral", "destroys_cards", "on_hand_played", "cond_rank"),
    "j_constellation": ("xmult", "scales_xmult", "on_blind_or_shop", "on_hand_played"),
    "j_hiker": ("chips", "scales_chips", "on_played_card"),
    "j_faceless": ("gives_money", "on_discard", "cond_face"),
    "j_green_joker": ("mult", "scales_mult", "on_hand_played", "on_discard"),
    "j_superposition": ("makes_tarot", "on_hand_played", "cond_hand_type", "cond_rank"),
    "j_todo_list": ("gives_money", "on_hand_played", "cond_hand_type"),
    "j_cavendish": ("xmult", "decays_or_perishes", "on_hand_played", "on_end_of_round"),
    "j_card_sharp": ("xmult", "on_hand_played", "cond_hand_type"),
    "j_red_card": ("mult", "scales_mult", "on_blind_or_shop", "on_hand_played"),
    "j_madness": ("xmult", "scales_xmult", "destroys_jokers", "on_blind_or_shop", "on_hand_played"),
    "j_square": ("chips", "scales_chips", "on_hand_played", "cond_hand_type"),
    "j_seance": ("makes_spectral", "on_hand_played", "cond_hand_type"),
    "j_riff_raff": ("makes_joker_or_card", "on_blind_or_shop", "cond_jokers"),
    "j_vampire": ("xmult", "scales_xmult", "on_hand_played", "cond_card_mod"),
    "j_shortcut": ("rule_change", "cond_hand_type"),
    "j_hologram": ("xmult", "scales_xmult", "on_blind_or_shop", "on_hand_played", "cond_deck_size"),
    "j_vagabond": ("makes_tarot", "on_hand_played", "scales_with_money"),
    "j_baron": ("xmult", "on_held_card", "cond_rank", "cond_face"),
    "j_cloud_9": ("gives_money", "on_end_of_round", "cond_rank", "cond_deck_size"),
    "j_rocket": ("gives_money", "scales_with_money", "on_end_of_round"),
    "j_obelisk": ("xmult", "scales_xmult", "on_hand_played", "cond_hand_type"),
    "j_midas_mask": ("rule_change", "on_hand_played", "cond_face", "cond_card_mod"),
    "j_luchador": ("saves_run", "rule_change", "on_blind_or_shop"),
    "j_photograph": ("xmult", "on_played_card", "cond_face"),
    "j_gift": ("gives_money", "shop_econ", "on_end_of_round", "cond_jokers"),
    "j_turtle_bean": ("extra_hand_or_discard_or_size", "decays_or_perishes", "on_end_of_round"),
    "j_erosion": ("mult", "scales_mult", "on_hand_played", "cond_deck_size"),
    "j_reserved_parking": ("gives_money", "on_held_card", "cond_face"),
    "j_mail": ("gives_money", "on_discard", "cond_rank"),
    "j_to_the_moon": ("gives_money", "scales_with_money", "on_end_of_round"),
    "j_hallucination": ("makes_tarot", "on_blind_or_shop"),
    "j_fortune_teller": ("mult", "scales_mult", "on_hand_played"),
    "j_juggler": ("extra_hand_or_discard_or_size", "rule_change"),
    "j_drunkard": ("extra_hand_or_discard_or_size", "rule_change"),
    "j_stone": ("chips", "scales_chips", "on_hand_played", "cond_card_mod", "cond_deck_size"),
    "j_golden": ("gives_money", "on_end_of_round"),
    "j_lucky_cat": ("xmult", "scales_xmult", "on_played_card", "cond_card_mod"),
    "j_baseball": ("xmult", "on_hand_played", "cond_jokers"),
    "j_bull": ("chips", "scales_with_money", "on_hand_played"),
    "j_diet_cola": ("shop_econ", "on_blind_or_shop"),
    "j_trading": ("gives_money", "destroys_cards", "on_discard", "cond_hands_discards"),
    "j_flash": ("mult", "scales_mult", "on_blind_or_shop", "on_hand_played"),
    "j_popcorn": ("mult", "decays_or_perishes", "on_hand_played", "on_end_of_round"),
    "j_trousers": ("mult", "scales_mult", "on_hand_played", "cond_hand_type"),
    "j_ancient": ("xmult", "on_played_card", "cond_suit"),
    "j_ramen": ("xmult", "decays_or_perishes", "on_hand_played", "on_discard"),
    "j_walkie_talkie": ("chips", "mult", "on_played_card", "cond_rank"),
    "j_selzer": ("retrigger_play", "decays_or_perishes", "on_played_card"),
    "j_castle": ("chips", "scales_chips", "on_discard", "cond_suit"),
    "j_smiley": ("mult", "on_played_card", "cond_face"),
    "j_campfire": ("xmult", "scales_xmult", "on_blind_or_shop", "on_hand_played"),
    "j_ticket": ("gives_money", "on_played_card", "cond_card_mod"),
    "j_mr_bones": ("saves_run", "on_end_of_round"),
    "j_acrobat": ("xmult", "on_hand_played", "cond_hands_discards"),
    "j_sock_and_buskin": ("retrigger_play", "on_played_card", "cond_face"),
    "j_swashbuckler": ("mult", "on_hand_played", "cond_jokers"),
    "j_troubadour": ("extra_hand_or_discard_or_size", "rule_change"),
    "j_certificate": ("makes_joker_or_card", "on_blind_or_shop", "cond_card_mod"),
    "j_smeared": ("rule_change", "cond_suit"),
    "j_throwback": ("xmult", "scales_xmult", "on_blind_or_shop", "on_hand_played"),
    "j_hanging_chad": ("retrigger_play", "on_played_card"),
    "j_rough_gem": ("gives_money", "on_played_card", "cond_suit"),
    "j_bloodstone": ("xmult", "on_played_card", "cond_suit"),
    "j_arrowhead": ("chips", "on_played_card", "cond_suit"),
    "j_onyx_agate": ("mult", "on_played_card", "cond_suit"),
    "j_glass": ("xmult", "scales_xmult", "on_hand_played", "cond_card_mod"),
    "j_ring_master": ("rule_change", "shop_econ"),
    "j_flower_pot": ("xmult", "on_hand_played", "cond_suit"),
    "j_blueprint": ("copy_joker", "cond_jokers"),
    "j_wee": ("chips", "scales_chips", "on_played_card", "cond_rank"),
    "j_merry_andy": ("extra_hand_or_discard_or_size", "rule_change"),
    "j_oops": ("rule_change", "cond_card_mod"),
    "j_idol": ("xmult", "on_played_card", "cond_rank", "cond_suit"),
    "j_seeing_double": ("xmult", "on_hand_played", "cond_suit"),
    "j_matador": ("gives_money", "on_hand_played"),
    "j_hit_the_road": ("xmult", "scales_xmult", "on_discard", "cond_rank", "cond_face"),
    "j_duo": ("xmult", "on_hand_played", "cond_hand_type"),
    "j_trio": ("xmult", "on_hand_played", "cond_hand_type"),
    "j_family": ("xmult", "on_hand_played", "cond_hand_type"),
    "j_order": ("xmult", "on_hand_played", "cond_hand_type"),
    "j_tribe": ("xmult", "on_hand_played", "cond_hand_type"),
    "j_stuntman": ("chips", "extra_hand_or_discard_or_size", "on_hand_played"),
    "j_invisible": ("copy_joker", "makes_joker_or_card", "on_end_of_round", "cond_jokers"),
    "j_brainstorm": ("copy_joker", "cond_jokers"),
    "j_satellite": ("gives_money", "on_end_of_round"),
    "j_shoot_the_moon": ("mult", "on_held_card", "cond_rank", "cond_face"),
    "j_drivers_license": ("xmult", "on_hand_played", "cond_card_mod", "cond_deck_size"),
    "j_cartomancer": ("makes_tarot", "on_blind_or_shop"),
    "j_astronomer": ("shop_econ", "makes_planet"),
    "j_burnt": ("makes_planet", "on_discard", "cond_hand_type"),
    "j_bootstraps": ("mult", "scales_with_money", "on_hand_played"),
    "j_caino": ("xmult", "scales_xmult", "on_hand_played", "cond_face"),
    "j_triboulet": ("xmult", "on_played_card", "cond_face", "cond_rank"),
    "j_yorick": ("xmult", "scales_xmult", "on_discard", "on_hand_played"),
    "j_chicot": ("saves_run", "rule_change", "on_blind_or_shop"),
    "j_perkeo": ("makes_tarot", "makes_planet", "makes_spectral", "on_blind_or_shop"),
}

# ---------------------------------------------------------------------------- Consumable features (20 dims)
CONS_FEAT_NAMES = (
    "set_tarot", "set_planet", "set_spectral",
    "needs_targets", "targets_1", "targets_2", "targets_3",
    "levels_hand", "levels_all_hands",
    "enhances_scoring", "enhances_held", "enhances_stone",
    "changes_suit", "changes_rank", "copies_card", "destroys_cards",
    "adds_seal", "adds_edition", "gives_money", "creates_items_or_jokers",
)
N_CONS_FEATS = len(CONS_FEAT_NAMES)
_CF = {name: i for i, name in enumerate(CONS_FEAT_NAMES)}

_CONS_TAGS: dict[str, tuple[str, ...]] = {
    # Tarots
    "c_fool": ("set_tarot", "creates_items_or_jokers"),
    "c_magician": ("set_tarot", "needs_targets", "targets_2", "enhances_scoring"),
    "c_high_priestess": ("set_tarot", "creates_items_or_jokers"),
    "c_empress": ("set_tarot", "needs_targets", "targets_2", "enhances_scoring"),
    "c_emperor": ("set_tarot", "creates_items_or_jokers"),
    "c_heirophant": ("set_tarot", "needs_targets", "targets_2", "enhances_scoring"),
    "c_lovers": ("set_tarot", "needs_targets", "targets_1", "enhances_scoring", "changes_suit"),
    "c_chariot": ("set_tarot", "needs_targets", "targets_1", "enhances_held"),
    "c_justice": ("set_tarot", "needs_targets", "targets_1", "enhances_scoring"),
    "c_hermit": ("set_tarot", "gives_money"),
    "c_wheel_of_fortune": ("set_tarot", "adds_edition"),
    "c_strength": ("set_tarot", "needs_targets", "targets_2", "changes_rank"),
    "c_hanged_man": ("set_tarot", "needs_targets", "targets_2", "destroys_cards"),
    "c_death": ("set_tarot", "needs_targets", "targets_2", "copies_card"),
    "c_temperance": ("set_tarot", "gives_money"),
    "c_devil": ("set_tarot", "needs_targets", "targets_1", "enhances_held", "gives_money"),
    "c_tower": ("set_tarot", "needs_targets", "targets_1", "enhances_stone"),
    "c_star": ("set_tarot", "needs_targets", "targets_3", "changes_suit"),
    "c_moon": ("set_tarot", "needs_targets", "targets_3", "changes_suit"),
    "c_sun": ("set_tarot", "needs_targets", "targets_3", "changes_suit"),
    "c_judgement": ("set_tarot", "creates_items_or_jokers"),
    "c_world": ("set_tarot", "needs_targets", "targets_3", "changes_suit"),
    # Planets
    "c_mercury": ("set_planet", "levels_hand"),
    "c_venus": ("set_planet", "levels_hand"),
    "c_earth": ("set_planet", "levels_hand"),
    "c_mars": ("set_planet", "levels_hand"),
    "c_jupiter": ("set_planet", "levels_hand"),
    "c_saturn": ("set_planet", "levels_hand"),
    "c_uranus": ("set_planet", "levels_hand"),
    "c_neptune": ("set_planet", "levels_hand"),
    "c_pluto": ("set_planet", "levels_hand"),
    "c_planet_x": ("set_planet", "levels_hand"),
    "c_ceres": ("set_planet", "levels_hand"),
    "c_eris": ("set_planet", "levels_hand"),
    # Spectrals
    "c_familiar": ("set_spectral", "destroys_cards", "creates_items_or_jokers"),
    "c_grim": ("set_spectral", "destroys_cards", "creates_items_or_jokers"),
    "c_incantation": ("set_spectral", "destroys_cards", "creates_items_or_jokers"),
    "c_talisman": ("set_spectral", "needs_targets", "targets_1", "adds_seal", "gives_money"),
    "c_aura": ("set_spectral", "needs_targets", "targets_1", "adds_edition"),
    "c_wraith": ("set_spectral", "creates_items_or_jokers"),
    "c_sigil": ("set_spectral", "changes_suit"),
    "c_ouija": ("set_spectral", "changes_rank"),
    "c_ectoplasm": ("set_spectral", "adds_edition"),
    "c_immolate": ("set_spectral", "destroys_cards", "gives_money"),
    "c_ankh": ("set_spectral", "creates_items_or_jokers"),
    "c_deja_vu": ("set_spectral", "needs_targets", "targets_1", "adds_seal"),
    "c_hex": ("set_spectral", "adds_edition"),
    "c_trance": ("set_spectral", "needs_targets", "targets_1", "adds_seal"),
    "c_medium": ("set_spectral", "needs_targets", "targets_1", "adds_seal"),
    "c_cryptid": ("set_spectral", "needs_targets", "targets_1", "copies_card"),
    "c_soul": ("set_spectral", "creates_items_or_jokers"),
    "c_black_hole": ("set_spectral", "levels_hand", "levels_all_hands"),
}

# ---------------------------------------------------------------------------- Voucher features (20 dims)
VOUCH_FEAT_NAMES = (
    "tier1", "tier2",
    "extra_shop_slot", "shop_discount", "edition_rate", "reroll_discount",
    "consumable_slot", "spectral_in_arcana", "telescope", "observatory_xmult",
    "extra_hand", "extra_discard", "tarot_rate", "planet_rate",
    "interest_cap", "joker_slot", "playing_cards_in_shop",
    "ante_minus_1_tradeoff", "boss_reroll", "extra_hand_size",
)
N_VOUCH_FEATS = len(VOUCH_FEAT_NAMES)
_VF = {name: i for i, name in enumerate(VOUCH_FEAT_NAMES)}

_VOUCH_TAGS: dict[str, tuple[str, ...]] = {
    "v_overstock_norm": ("tier1", "extra_shop_slot"),
    "v_overstock_plus": ("tier2", "extra_shop_slot"),
    "v_clearance_sale": ("tier1", "shop_discount"),
    "v_liquidation": ("tier2", "shop_discount"),
    "v_hone": ("tier1", "edition_rate"),
    "v_glow_up": ("tier2", "edition_rate"),
    "v_reroll_surplus": ("tier1", "reroll_discount"),
    "v_reroll_glut": ("tier2", "reroll_discount"),
    "v_crystal_ball": ("tier1", "consumable_slot"),
    "v_omen_globe": ("tier2", "spectral_in_arcana"),
    "v_telescope": ("tier1", "telescope"),
    "v_observatory": ("tier2", "observatory_xmult"),
    "v_grabber": ("tier1", "extra_hand"),
    "v_nacho_tong": ("tier2", "extra_hand"),
    "v_wasteful": ("tier1", "extra_discard"),
    "v_recyclomancy": ("tier2", "extra_discard"),
    "v_tarot_merchant": ("tier1", "tarot_rate"),
    "v_tarot_tycoon": ("tier2", "tarot_rate"),
    "v_planet_merchant": ("tier1", "planet_rate"),
    "v_planet_tycoon": ("tier2", "planet_rate"),
    "v_seed_money": ("tier1", "interest_cap"),
    "v_money_tree": ("tier2", "interest_cap"),
    "v_blank": ("tier1",),
    "v_antimatter": ("tier2", "joker_slot"),
    "v_magic_trick": ("tier1", "playing_cards_in_shop"),
    "v_illusion": ("tier2", "playing_cards_in_shop", "edition_rate"),
    "v_hieroglyph": ("tier1", "ante_minus_1_tradeoff"),
    "v_petroglyph": ("tier2", "ante_minus_1_tradeoff"),
    "v_directors_cut": ("tier1", "boss_reroll"),
    "v_retcon": ("tier2", "boss_reroll"),
    "v_paint_brush": ("tier1", "extra_hand_size"),
    "v_palette": ("tier2", "extra_hand_size"),
}


def build_effect_tables(joker_keys: list[str], consumable_keys: list[str], voucher_keys: list[str]) -> dict[str, np.ndarray]:
    """Build float32 lookup tables aligned with the engine's exact key ordering.

    Joker table has N_JOKERS + 3 rows matching `observe::joker_token`:
      0 = empty, 1 = face-down, 2..N+2 = joker_keys[i], N+2 = pad/absent.
    Consumable table has N_CONSUMABLES rows.
    Voucher table has N_VOUCHERS rows.
    """
    j = np.zeros((len(joker_keys) + 3, N_JOKER_FEATS), dtype=np.float32)
    for idx, k in enumerate(joker_keys):
        for tag in _JOKER_TAGS[k]:
            j[2 + idx, _JF[tag]] = 1.0

    c = np.zeros((len(consumable_keys), N_CONS_FEATS), dtype=np.float32)
    for idx, k in enumerate(consumable_keys):
        for tag in _CONS_TAGS[k]:
            c[idx, _CF[tag]] = 1.0

    v = np.zeros((len(voucher_keys), N_VOUCH_FEATS), dtype=np.float32)
    for idx, k in enumerate(voucher_keys):
        for tag in _VOUCH_TAGS[k]:
            v[idx, _VF[tag]] = 1.0

    return {"joker": j, "consumable": c, "voucher": v}
