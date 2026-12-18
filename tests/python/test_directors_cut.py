"""Screen-only decisions for the optional Gold CPU study."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import gold_directors_cut as dc
import train_policy as tp


def decide(rule, *, shop=False, boss=19, money=35, ante=6, clear=0.5, selected=True, legal=True):
    x = np.zeros((1, 140), dtype=np.float32)
    x[0, 6], x[0, 9] = ante / 8, money / 25
    x[0, dc.BOSS_SELECT] = selected
    x[0, dc.BOSS_START + boss] = 1
    x[0, 115] = clear
    x[0, 124:128] = [1, 0, 1, 1]
    kinds = np.array([tp.LEAVE_SHOP if shop else tp.SELECT_BLIND])
    args = np.array([0])
    mask = np.zeros((1, tp.N_KINDS), dtype=bool)
    mask[0, [tp.REDEEM_VOUCHER, tp.REROLL_BOSS]] = legal
    rule.capture(None, kinds, args, mask, [0])
    rule.check(None, x, kinds, args, [0])
    return kinds[0], args[0]


def make_rule(shadow=False):
    layout = {"global": (0, 1, 110), "learner": (110, 1, 10), "shop_vouchers": (120, 2, 4)}
    return dc.DirectorsCut(layout, ["other", "v_directors_cut"], shadow=shadow)


def test_purchase_requires_spare_cash_and_correct_slot():
    assert decide(make_rule(), shop=True, money=34)[0] == tp.LEAVE_SHOP
    assert decide(make_rule(), shop=True, legal=False)[0] == tp.LEAVE_SHOP
    assert decide(make_rule(), shop=True) == (tp.REDEEM_VOUCHER, 1)
    assert decide(make_rule(), shop=True, ante=8, boss=24)[0] == tp.LEAVE_SHOP


def test_reroll_only_when_selecting_a_risky_boss_once():
    rule = make_rule()
    for args in (dict(boss=24), dict(clear=0.9), dict(legal=False), dict(selected=False), dict(money=9)):
        assert decide(rule, **args)[0] == tp.SELECT_BLIND
    assert decide(rule)[0] == tp.REROLL_BOSS
    assert decide(rule)[0] == tp.SELECT_BLIND
    assert decide(rule, ante=8, boss=27)[0] == tp.REROLL_BOSS


def test_shadow_marks_first_opportunity_without_changing_play():
    rule = make_rule(True)
    assert decide(rule, shop=True)[0] == tp.LEAVE_SHOP
    assert decide(rule)[0] == tp.SELECT_BLIND
    assert rule.first == {0: (6, tp.REDEEM_VOUCHER, 1, 19)}
