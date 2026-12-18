"""Paired CPU screen of a Director's Cut rule. Leaves training and the exam untouched."""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import train_policy as tp
from compare_runs import compare

# observe.rs::encode, global block. The selectable boss slot is distinct from the active blind.
BOSS_SELECT = 55 + 2 * 5 + 1
BOSS_START = 55 + 3 * 5
# Boss::ALL in blinds.rs. Avoid rerolling every weak build into another equally difficult blind.
THREATS = {2: "Eye", 11: "Mouth", 12: "Needle", 19: "Wall", 27: "Violet Vessel"}


class DirectorsCut:
    def __init__(self, layout, voucher_keys, *, shadow):
        self.g = layout["global"][0]
        self.clear = layout["learner"][0] + tp.SCHEMA.LEARNER_BOSS_CLEAR
        self.start, self.n, self.width = layout["shop_vouchers"]
        self.dc = 1 + list(voucher_keys).index("v_directors_cut")
        self.shadow = shadow
        self.first = {}
        self.rerolled = set()
        self.counts = Counter()
        self.events = []

    def check(self, env, obs, kinds, args, slots):
        """Use the same masked legal actions as the policy and only the current screen."""
        rows = np.flatnonzero((kinds == tp.LEAVE_SHOP) | (kinds == tp.SELECT_BLIND))
        for i in rows:
            run = slots[i]
            if run < 0 or (self.shadow and run in self.first):
                continue
            x = obs[i]
            g = x[self.g:]
            ante = round(float(g[6]) * 8)
            money = round(float(g[tp.SCHEMA.GLOBAL_MONEY_DIV25]) * 25)
            boss = int(g[BOSS_START:BOSS_START + 28].argmax())
            if kinds[i] == tp.LEAVE_SHOP:
                if not self.legal[i, tp.REDEEM_VOUCHER]:
                    continue
                vouchers = x[self.start:self.start + self.n * self.width].reshape(self.n, self.width)
                offers = np.flatnonzero((vouchers[:, 0] > 0.5) & (vouchers[:, self.dc] > 0.5))
                if not offers.size:
                    continue
                arg = int(offers[0])
                cost = round(float(vouchers[arg, -1]) * 10)
                if money - cost < 25 or (ante == 8 and boss not in THREATS):
                    continue
                action, label = tp.REDEEM_VOUCHER, "voucher"
            else:
                if not self.legal[i, tp.REROLL_BOSS] or g[BOSS_SELECT] < 0.5 or (run, ante) in self.rerolled:
                    continue
                if boss not in THREATS or x[self.clear] >= 0.85 or money < 10:
                    continue
                action, arg, label = tp.REROLL_BOSS, 0, THREATS[boss]
                self.rerolled.add((run, ante))
            self.first.setdefault(run, (ante, action, arg, boss))
            self.counts[label] += 1
            self.events.append(dict(run=run, ante=ante, action=label, money=money,
                                    clear=round(float(x[self.clear]), 4), boss=boss))
            if not self.shadow:
                kinds[i], args[i] = action, arg

    def capture(self, env, kinds, args, legal, slots):
        self.legal = legal
        return kinds, args


def screen(model, runs, block, output):
    torch = tp.need_torch()
    torch.set_num_threads(1)
    e = tp.engine()
    if not e.rules_on() or not tp.RULES:
        raise ValueError("This screen requires the usual rules.")
    device = torch.device("cpu")
    network, _ = tp.load_model(torch, model, device)
    network.eval()
    policy = tp.Parts(torch, network)
    seeds = tp.eval_seeds(e, tp.EVAL_BASE, runs)
    settings = dict(model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                    engine_sha256=hashlib.sha256(Path(e.__file__).read_bytes()).hexdigest(),
                    seed_base=tp.EVAL_BASE, target=runs, block=block, eval_stake=8, version=2)
    data = dict(settings=settings, control="", candidate="", blocks=[])
    if output.exists():
        data = json.loads(output.read_text())
        if data["settings"] != settings:
            raise ValueError("Saved study settings differ")

    def play(batch, shadow):
        rule = DirectorsCut(tp.layout(), e.VOUCHER_KEYS, shadow=shadow)
        stats, stages, _ = tp.play_seeds(
            torch, policy, device, e, batch, 64, 1, True, tp.SHOP_CAP,
            stake=8, full_actions=True, no_move_card=True, intervene=rule.capture, last_hand=rule)
        return stages, rule, stats["refusal_examples"]

    for offset in range(len(data["control"]), runs, block):
        start = time.monotonic()
        batch = seeds[offset:offset + block]
        base, shadow, refusals = play(batch, True)
        # Until the first override the policies are identical. Replay only games that reach one.
        indices = sorted(shadow.first)
        candidate = base.copy()
        counts, refused, events = {}, [], []
        if indices:
            alt, rule, refused = play([batch[i] for i in indices], False)
            for j, i in enumerate(indices):
                if rule.first.get(j) != shadow.first[i]:
                    raise RuntimeError(f"First intervention failed to reproduce for index {offset + i}")
                candidate[i] = alt[j]
            counts = dict(rule.counts)
            events = [dict(event, run=offset + indices[event["run"]]) for event in rule.events]
            refused = [dict(item, index=offset + indices[item["index"]]) for item in refused]
        data["control"] += "".join(base)
        data["candidate"] += "".join(candidate)
        refusals = [dict(item, index=offset + item["index"]) for item in refusals]
        data["blocks"].append(dict(offset=offset, events=events, counts=counts, control_refusals=refusals,
                                   replay_refusals=refused, seconds=round(time.monotonic() - start, 1)))
        data["paired"] = compare(*[dict(run_stages=data[k], seed_base=tp.EVAL_BASE, eval_stake=8)
                                   for k in ("control", "candidate")])
        tp.write_json(output, data)
        print(len(data["control"]), counts, data["paired"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=10000)
    parser.add_argument("--block", type=int, default=500)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.runs <= tp.EVAL_RUNS or args.block <= 0:
        parser.error("Use 1 to 10,000 games and a positive block size.")
    screen(args.model, args.runs, args.block, args.out)
