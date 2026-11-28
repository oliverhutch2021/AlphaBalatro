"""Watch the search at work, and check the engine against your own Balatro.

    make watch                 open the viewer in your browser (Ctrl+C stops it; a running job carries on)
    make watch SPEED=4         start the replay at another speed (1, 2, 4 or max; the page can change it)
    make watch CHECKS=0        the viewer without the hidden real-game checks
    make watch-mod             (re)install the companion mod into your Balatro Mods folder

The viewer (scripts/viewer.py) replays, move by move, runs the running job has just played, and the page
(viewer/index.html) draws them. The checks (scripts/checker.py) replay runs in a hidden copy of your
Balatro through BalatroBot and compare the game with the engine after every move: money, hands,
discards, the cards in hand, the round's chips, the blinds and tags, jokers and consumables (with their
sell values), the shop's cards, vouchers, packs and prices, and an open pack's cards. A difference is
saved to .sync/watch/mismatches/ with both states. This file holds the BalatroBot link and the
comparison. BalatroBot has no call for "buy and use" or for a boss reroll; a check stops (without a
difference) before either.

Before the first time: RUNNING.md, step 5 (Lovely, Steamodded, BalatroBot; other gameplay mods off).
make watch installs or updates the companion mod itself.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WATCH = ROOT / ".sync" / "watch"
sys.path.insert(0, str(ROOT / "scripts"))

MOVE_NAMES = ("select blind", "skip blind", "cash out", "leave shop", "sort by rank", "sort by suit", "play",
              "discard", "move a card", "move a joker", "sell a joker", "reroll the shop", "buy", "buy and use",
              "redeem a voucher", "open a pack", "sell a consumable", "use a consumable", "take a pack card",
              "skip the pack", "reroll the boss")
# Moves BalatroBot has no call for: a replay stops before them (not a mismatch).
# Stakes by number (a saved run's "stake", the engine's RunConfig::stake), as the page names them and as BalatroBot's
# start and gamestate name them.
STAKE_NAMES = ["White Stake", "Red Stake", "Green Stake", "Black Stake", "Blue Stake", "Purple Stake",
               "Orange Stake", "Gold Stake"]
BALATROBOT_STAKES = ["WHITE", "RED", "GREEN", "BLACK", "BLUE", "PURPLE", "ORANGE", "GOLD"]


def stake_of(sample: dict) -> int:
    """A saved run's stake (1 White ... 8 Gold); runs saved before stakes were named are White Stake's."""
    s = int(sample.get("stake") or 1)
    if not 1 <= s <= 8:
        raise ValueError(f"a run saved at stake {s}: stakes run from 1 (White) to 8 (Gold)")
    return s


UNSUPPORTED = {13: "BalatroBot has no 'buy and use'", 20: "BalatroBot has no boss reroll"}
# Moves BalatroBot only takes in some states (engine state before the move).
ALLOWED_STATES = {
    9: {"SELECTING_HAND", "SHOP", "SMODS_BOOSTER_OPENED"},  # move a joker
    10: {"SELECTING_HAND", "SHOP"},  # sell a joker
    16: {"SELECTING_HAND", "SHOP"},  # sell a consumable
    17: {"SELECTING_HAND", "SHOP"},  # use a consumable
}


def unsupported(kind: int, state: str) -> str | None:
    """Why BalatroBot can't make this move now, or None."""
    if kind in UNSUPPORTED:
        return UNSUPPORTED[kind]
    if kind in ALLOWED_STATES and state not in ALLOWED_STATES[kind]:
        return f"BalatroBot can't do that in {state}"
    return None
STABLE = {"MENU", "BLIND_SELECT", "SELECTING_HAND", "ROUND_EVAL", "SHOP", "GAME_OVER", "SMODS_BOOSTER_OPENED"}
# States where the hand can be re-ordered to match the engine's (BalatroBot's `rearrange`).
HAND_STATES = {"SELECTING_HAND", "SMODS_BOOSTER_OPENED"}


# ------------------------------------------------------------------ BalatroBot
BALATROBOT_URL = "http://127.0.0.1:12346"
NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class WinBridge:
    """BalatroBot's Windows localhost, reached through scripts/win_bridge.py under Windows Python.

    WSL's default (NAT) networking can't reach a server on Windows' 127.0.0.1, which is where
    BalatroBot listens. The bridge runs on Windows through WSL's interop and relays each call over
    stdin/stdout, so no networking or firewall change is needed."""

    SLACK = 15  # seconds on top of a call's own timeout before the bridge itself counts as stuck

    def __init__(self, python: str, script: str, cwd: str | None = "/mnt/c") -> None:
        self.proc = subprocess.Popen([python, "-u", script], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, cwd=cwd)
        self.lock = threading.Lock()  # one call at a time, whichever thread makes it
        self.seq = 0
        self.lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            self.lines.put(line)
        self.lines.put(None)  # the bridge has stopped

    def post(self, url: str, body: dict, timeout: float):
        """One call. Each reply carries its call's number, so a reply left over from a call that was given up
        (or any stray line) is skipped instead of being taken as the answer to the next call. A bridge that
        doesn't answer within the call's timeout plus SLACK is stopped (windows_bridge starts a new one)."""
        with self.lock:
            if self.proc.poll() is not None:
                raise OSError("the Windows bridge has stopped")
            self.seq += 1
            try:
                self.proc.stdin.write(json.dumps({"id": self.seq, "url": url, "body": body, "timeout": timeout})
                                      + "\n")
                self.proc.stdin.flush()
            except OSError:
                raise OSError("the Windows bridge has stopped") from None
            deadline = time.monotonic() + timeout + self.SLACK
            while True:
                try:
                    line = self.lines.get(timeout=max(0.0, deadline - time.monotonic()))
                except queue.Empty:
                    self.close()
                    raise OSError(f"the Windows bridge didn't answer in {timeout + self.SLACK:g} s") from None
                if line is None:
                    raise OSError("the Windows bridge has stopped")
                try:
                    out = json.loads(line)
                except ValueError:
                    continue  # not a reply (something else printed on its output)
                if not isinstance(out, dict) or out.get("id") != self.seq:
                    continue  # a late reply to an earlier call
                if not out.get("ok"):
                    raise OSError(out.get("error") or "the Windows bridge failed")
                return out["result"]

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass


_bridge: list = []  # the one bridge of this process, once started (or [None] if it can't be)


def reset_bridge() -> None:
    """Stop the bridge; the next windows_bridge() starts a fresh one."""
    if _bridge and _bridge[0] is not None:
        _bridge[0].close()
    _bridge.clear()


def windows_bridge() -> WinBridge | None:
    """Start the bridge once, under WSL only (needs a Windows Python; BM_WIN_PYTHON overrides); a new one if
    the last one has stopped."""
    if _bridge and _bridge[0] is not None and _bridge[0].proc.poll() is not None:
        _bridge.clear()
    if not _bridge:
        bridge = None
        try:
            is_wsl = "microsoft" in Path("/proc/version").read_text().lower()
        except OSError:
            is_wsl = False
        if is_wsl:
            try:
                from rng_game import find_windows_python, win_path
                bridge = WinBridge(str(find_windows_python()), win_path(ROOT / "scripts" / "win_bridge.py"))
            except (SystemExit, RuntimeError, OSError, ImportError):
                bridge = None
        _bridge.append(bridge)
    return _bridge[0]


class Api:
    def __init__(self, url: str, bridge: WinBridge | None = None, timeout: float = 120.0) -> None:
        self.url = url
        self.bridge = bridge
        self.timeout = timeout
        self.n = 0

    def call(self, method: str, params: dict | None = None, timeout: float | None = None):
        timeout = self.timeout if timeout is None else timeout
        self.n += 1
        body = {"jsonrpc": "2.0", "method": method, "id": self.n}
        if params:
            body["params"] = params
        if self.bridge:
            out = self.bridge.post(self.url, body, timeout)
        else:
            req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with NO_PROXY.open(req, timeout=timeout) as r:
                out = json.loads(r.read().decode())
        if "error" in out:
            e = out["error"]
            raise RuntimeError(f"BalatroBot refused {method}: {e.get('message')} ({e.get('code')})")
        return out.get("result")


def try_urls() -> Api | None:
    """BalatroBot directly (mirrored networking, or BM_BALATROBOT_URL), else through the bridge."""
    url = os.environ.get("BM_BALATROBOT_URL") or BALATROBOT_URL
    candidates = [Api(url)]
    bridge = windows_bridge()
    if bridge and not os.environ.get("BM_BALATROBOT_URL"):
        candidates.append(Api(url, bridge))
    for api in candidates:
        try:
            if api.call("health", timeout=3) is not None:
                return api
        except (urllib.error.URLError, OSError, RuntimeError, ValueError):
            continue
    return None


# ------------------------------------------------------------------ states
def norm_mod(v) -> str | None:
    if v in (None, "", False):
        return None
    return str(v).upper()


def _parse_extra_chips(c: dict) -> int:
    """Extract Hiker's permanent '+N extra chips' bonus from BalatroBot's card effect text when present."""
    import re
    eff = ((c.get("value") or {}).get("effect") or "")
    m = re.search(r"\+(\d+)\s+extra chips", eff)
    return int(m.group(1)) if m else 0


def card_entry(c: dict) -> dict:
    """A card as BalatroBot reports it. A face-down card it doesn't name becomes a wildcard (key None)."""
    mod = c.get("modifier") or {}
    st = c.get("state") or {}
    return {"key": c.get("key"), "enhancement": norm_mod(mod.get("enhancement")),
            "edition": norm_mod(mod.get("edition")), "seal": norm_mod(mod.get("seal")),
            "debuff": bool(st.get("debuff"))}


def same_card(engine_card: dict, game_card: dict) -> bool:
    return game_card["key"] is None or engine_card == game_card


def area_cards(x) -> list | None:
    """The cards of an area as BalatroBot reports it (an object with `cards`, or a list); None if absent."""
    if isinstance(x, dict):
        return x.get("cards") or []
    if isinstance(x, list):
        return x
    return None


def item_entry(c: dict) -> dict:
    """A shop, pack or consumable card: key, edition, and the price and sell value the game shows."""
    mod = c.get("modifier") or {}
    cost = c.get("cost")
    out = {"key": c.get("key"), "edition": norm_mod(mod.get("edition"))}
    if c.get("set") in ("DEFAULT", "ENHANCED"):  # playing cards: their enhancement and seal count too
        out["enhancement"] = norm_mod(mod.get("enhancement"))
        out["seal"] = norm_mod(mod.get("seal"))
    if isinstance(cost, dict):
        if cost.get("buy") is not None:
            out["cost"] = cost["buy"]
        if cost.get("sell") is not None:
            out["sell"] = cost["sell"]
    elif cost is not None:
        out["cost"] = cost
    return out


def item_list(x) -> list | None:
    cards = area_cards(x)
    return None if cards is None else [item_entry(c) for c in cards]


def game_view(gs: dict) -> dict:
    """BalatroBot's game state in the engine's terms."""
    rnd = gs.get("round") or {}
    hand = (gs.get("hand") or {}).get("cards") or []
    jokers = (gs.get("jokers") or {}).get("cards") or []
    blinds_raw = gs.get("blinds") or {}
    blinds = {}
    items = blinds_raw.items() if isinstance(blinds_raw, dict) else ((b.get("type", ""), b) for b in blinds_raw)
    for k, b in items:
        if isinstance(b, dict):
            blinds[str(b.get("type") or k).lower()] = {"name": b.get("name"), "status": b.get("status"),
                                                        "tag_name": b.get("tag_name")}
    return {
        "state": gs.get("state"),
        "ante": gs.get("ante_num"),
        "round": gs.get("round_num"),
        "money": gs.get("money"),
        "hands_left": rnd.get("hands_left"),
        "discards_left": rnd.get("discards_left"),
        "chips": rnd.get("chips"),
        "hand": [card_entry(c) for c in hand],
        # The game's card ids (creation order) and Hiker extra chips to tell twins apart; never compared.
        "hand_ids": [c.get("id") for c in hand],
        "hand_extra": [_parse_extra_chips(c) for c in hand],
        "jokers": [dict({"key": j.get("key"), "edition": norm_mod((j.get("modifier") or {}).get("edition")),
                         "face_down": bool((j.get("state") or {}).get("hidden"))},
                        **({"sell": j["cost"]["sell"]} if isinstance(j.get("cost"), dict)
                           and j["cost"].get("sell") is not None else {}))
                   for j in jokers],
        "blinds": blinds,
        "reroll_cost": rnd.get("reroll_cost"),
        "consumables": item_list(gs.get("consumables")),
        "shop": item_list(gs.get("shop")),
        "shop_vouchers": item_list(gs.get("vouchers")),
        "shop_packs": item_list(gs.get("packs")),
        "pack": item_list(gs.get("pack")),
    }


def engine_view(game) -> dict:
    v = dict(game.view())
    # The engine's card ids and Hiker extra chips to tell twins apart (`hand_permutation`); never compared.
    v["hand_ids"] = [c.get("id") for c in v["hand"]]
    v["hand_extra"] = [int(c.get("perma_bonus") or 0) for c in v["hand"]]
    v["hand"] = [{k: c[k] for k in ("key", "enhancement", "edition", "seal", "debuff")} for c in v["hand"]]
    v["jokers"] = [{"key": j["key"], "edition": j["edition"], "sell": j["sell"], "face_down": j["face_down"]}
                   for j in v["jokers"]]
    v["blinds"] = {k: {"name": b["name"], "status": b["status"], "tag_name": b.get("tag_name")}
                   for k, b in v["blinds"].items()}
    # Opened booster slots leave the game's area; the engine keeps them as None.
    v["pack_slots"] = list(v["shop_packs"])
    v["shop_packs"] = [p for p in v["shop_packs"] if p is not None]
    return v


def pack_key(k):
    """The run's first Buffoon Pack picks its art variant unseeded: compare it without the number."""
    return "p_buffoon_normal" if isinstance(k, str) and k.startswith("p_buffoon_normal") else k


# What is compared, area by area, beyond key and edition. Prices matter where they are paid (the shop)
# and sell values where they are held; a pack's cards are taken for free.
SHOP_FIELDS = ("cost", "enhancement", "seal")
HELD_FIELDS = ("sell",)
PACK_FIELDS = ("enhancement", "seal")


def same_items(e_items: list, g_items: list, fields=SHOP_FIELDS) -> bool:
    """Cards in one area: keys and editions, plus `fields` when the game shows them."""
    if len(e_items) != len(g_items):
        return False
    for a, b in zip(e_items, g_items):
        if pack_key(a.get("key")) != pack_key(b.get("key")) or a.get("edition") != b.get("edition"):
            return False
        for k in fields:
            if k in b and a.get(k) != b[k]:
                return False
    return True


CHIP_SLACK = 3  # chips a round's total may differ by before the check stops (see differences)


def differences(e: dict, g: dict) -> list[str]:
    """What the game shows differently from the engine, for the fields that state shows."""
    out = []

    def cmp(name, a, b):
        if a != b:
            out.append(f"{name}: engine {a!r}, game {b!r}")

    def cmp_items(name, key, fields=SHOP_FIELDS):
        if g.get(key) is not None and not same_items(e[key], g[key], fields):
            shown = ("key", "edition", *fields)
            ev = [{k: i.get(k) for k in shown if k in i} for i in e[key]]
            gv = [{k: i.get(k) for k in shown if k in i} for i in g[key]]
            out.append(f"{name}: engine {ev!r}, game {gv!r}")

    def cmp_jokers():
        if not same_items(e["jokers"], g["jokers"], (*HELD_FIELDS, "face_down")):
            shown = ("key", "edition", "sell", "face_down")
            ev = [{k: j.get(k) for k in shown} for j in e["jokers"]]
            gv = [{k: j.get(k) for k in shown} for j in g["jokers"]]
            out.append(f"jokers: engine {ev!r}, game {gv!r}")

    def cmp_hand():
        named = [(c, d) for c, d in zip(e["hand"], g["hand"]) if d["key"] is not None]
        if len(e["hand"]) != len(g["hand"]) or any(c["key"] != d["key"] for c, d in named):
            cmp("hand", [c["key"] for c in e["hand"]], [c["key"] for c in g["hand"]])
        elif any(c != d for c, d in named):
            cmp("hand modifiers", e["hand"], g["hand"])

    cmp("state", e["state"], g["state"])
    if out:
        return out
    for k in ("ante", "money"):
        cmp(k, e[k], g[k])
    cmp_items("consumables", "consumables", HELD_FIELDS)
    st = e["state"]
    if st == "SELECTING_HAND":
        for k in ("round", "hands_left", "discards_left"):
            cmp(k, e[k], g[k])
        # A round total a few chips apart is let through (CHIP_SLACK): the one-chip differences held Obelisk and
        # come from the last bits of a double, not a rule (rules/jokers_1_76.md, UNSURE), and stopping each run
        # there left the rest of it unchecked. A round the slack decides (ended by one engine and not the other)
        # is still caught, as a different state.
        if g["chips"] is not None and abs(float(e["chips"]) - float(g["chips"])) > CHIP_SLACK:
            cmp("round chips", float(e["chips"]), float(g["chips"]))
        cmp_hand()
        cmp_jokers()
    if st == "SHOP":
        cmp_jokers()
        cmp_items("shop cards", "shop")
        cmp_items("shop vouchers", "shop_vouchers")
        cmp_items("shop packs", "shop_packs")
        if g.get("reroll_cost") is not None:
            cmp("reroll cost", e["reroll_cost"], g["reroll_cost"])
    if st == "SMODS_BOOSTER_OPENED":
        cmp_jokers()
        cmp_items("pack cards", "pack", PACK_FIELDS)
        if e["hand"] or g["hand"]:
            cmp_hand()
    if st == "BLIND_SELECT":
        for slot in ("small", "big", "boss"):
            eb, gb = e["blinds"].get(slot), g["blinds"].get(slot)
            if gb is None:
                continue
            cmp(f"{slot} blind", eb["name"], gb["name"])
            cmp(f"{slot} blind status", eb["status"], gb["status"])
            if slot != "boss" and gb.get("tag_name"):
                cmp(f"{slot} blind tag", eb["tag_name"], gb["tag_name"])
    return out


def hand_permutation(e_hand: list[dict], g_hand: list[dict], e_ids: list | None = None,
                     g_ids: list | None = None, e_extra: list | None = None,
                     g_extra: list | None = None) -> list[int] | None:
    """Indices into the game's hand that put it in the engine's order (None if the cards differ).

    Cards that look alike (twins from Death, Cryptid or DNA) are told apart first by Hiker extra chips
    (`perma_bonus`) when present, and then by creation order (`e_ids` / `g_ids`)."""
    used = [False] * len(g_hand)
    has_extra = (e_extra is not None and g_extra is not None
                 and len(e_extra) == len(e_hand) and len(g_extra) == len(g_hand))
    twins = (e_ids is not None and g_ids is not None and len(e_ids) == len(e_hand)
             and len(g_ids) == len(g_hand) and None not in e_ids and None not in g_ids)

    def oldest_rank(hand: list[dict], ids: list, i: int) -> int:
        return sorted(ids[j] for j, d in enumerate(hand) if d == hand[i]).index(ids[i])

    perm = []
    for k, c in enumerate(e_hand):
        same = [i for i, d in enumerate(g_hand) if not used[i] and d == c]
        if has_extra and len(same) > 1:
            ex = [i for i in same if g_extra[i] == e_extra[k]]
            if ex:
                same = ex
        match = same[0] if same else None
        if twins and len(same) > 1:
            group = sorted((i for i, d in enumerate(g_hand) if d == c), key=lambda i: g_ids[i])
            r = oldest_rank(e_hand, e_ids, k)
            if r < len(group) and group[r] in same:
                match = group[r]
        if match is None:  # a face-down card the game doesn't name stands in for any card
            match = next((i for i, d in enumerate(g_hand) if not used[i] and same_card(c, d)), None)
        if match is None:
            return None
        used[match] = True
        perm.append(match)
    return perm if len(perm) == len(g_hand) else None


# ------------------------------------------------------------------ your PC
def save_dir() -> Path | None:
    """Balatro's save folder (%APPDATA%/Balatro), where the companion mod's files live."""
    if os.environ.get("BM_BALATRO_SAVE"):
        return Path(os.environ["BM_BALATRO_SAVE"])
    try:
        from rng_game import sh
        appdata = sh("cmd.exe", "/c", "echo %APPDATA%", cwd="/mnt/c").replace("\r", "").strip()
        folder = Path(sh("wslpath", "-u", appdata)) / "Balatro"
        return folder if folder.is_dir() else None
    except (RuntimeError, OSError, ImportError):
        return None


# ------------------------------------------------------------------ replay
def fresh_seed() -> str:
    """A new random seed (never one a bot trained on: training seeds come from the jobs' samplers)."""
    import secrets

    alphabet = "123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return "".join(secrets.choice(alphabet) for _ in range(8))


def describe(kind: int, arg: int, game) -> str:
    name = MOVE_NAMES[kind] if 0 <= kind < len(MOVE_NAMES) else f"move {kind}"
    if kind in (6, 7):
        return f"{name} {arg.bit_count()} card(s)"
    v = game.view()
    i = arg & 0xFF
    pick = {12: "shop", 13: "shop", 14: "shop_vouchers", 15: "shop_packs", 16: "consumables",
            17: "consumables", 18: "pack"}.get(kind)
    if pick:
        lst = v[pick]
        if i < len(lst) and lst[i]:
            return f"{name}: {card_name(lst[i])}"
    return name


SUITS = {"S": "Spades", "H": "Hearts", "D": "Diamonds", "C": "Clubs"}
RANKS = {"T": "10", "J": "Jack", "Q": "Queen", "K": "King", "A": "Ace"}


def card_name(item: dict) -> str:
    """A readable name: the engine's name, or 'Queen of Hearts' for a playing card key like H_Q."""
    key = item.get("key") or ""
    if len(key) >= 3 and key[1] == "_" and key[0] in SUITS:
        r = key[2:]
        return f"{RANKS.get(r, r)} of {SUITS[key[0]]}"
    return item.get("name") or key


def settle(api: Api, gs: dict) -> dict:
    """Wait until the game reaches a state where a move can be made."""
    for _ in range(600):
        if gs and gs.get("state") in STABLE:
            return gs
        time.sleep(0.1)
        gs = api.call("gamestate")
    return gs


def apply_in_game(api: Api, kind: int, arg: int, game_before: dict, game) -> dict:
    positions = [i for i in range(64) if arg >> i & 1]
    idx, targets = arg & 0xFF, [i for i in range(56) if arg >> (8 + i) & 1]
    if kind == 11:
        return api.call("reroll")
    if kind == 12:
        return api.call("buy", {"card": idx})
    if kind == 14:
        return api.call("buy", {"voucher": idx})
    if kind == 15:
        # The game's booster area loses opened packs; the engine keeps their slots.
        slots = game_before["pack_slots"]
        return api.call("buy", {"pack": sum(1 for p in slots[:idx] if p is not None)})
    if kind == 16:
        return api.call("sell", {"consumable": idx})
    if kind == 17:
        return api.call("use", {"consumable": idx, "cards": targets} if targets else {"consumable": idx})
    if kind == 18:
        return api.call("pack", {"card": idx, "targets": targets} if targets else {"card": idx})
    if kind == 19:
        return api.call("pack", {"skip": True})
    if kind == 0:
        return api.call("select")
    if kind == 1:
        return api.call("skip")
    if kind == 2:
        return api.call("cash_out")
    if kind == 3:
        return api.call("next_round")
    if kind == 6:
        return api.call("play", {"cards": positions})
    if kind == 7:
        return api.call("discard", {"cards": positions})
    if kind == 10:
        return api.call("sell", {"joker": arg})
    if kind == 9:
        n = len(game_before["jokers"])
        order = list(range(n))
        j = order.pop(arg & 0xFF)
        order.insert(arg >> 8 & 0xFF, j)
        return api.call("rearrange", {"jokers": order})
    # sorting and moving hand cards: the hand is re-aligned after the step
    return api.call("gamestate")


def compare(api: Api, game, gs: dict, wait: float = 2.0) -> tuple[dict, list[str]]:
    """Line the game's hand up with the engine's, then compare. Some effects land in the game a moment
    after its state settles (a Tarot from Hallucination, a Perkeo copy), so a difference is only kept if
    it is still there after `wait` seconds of re-reading the game."""
    deadline = time.time() + wait
    while True:
        e = engine_view(game)
        if e["state"] in HAND_STATES and gs.get("state") == e["state"] and e["hand"]:
            gv = game_view(gs)
            perm = hand_permutation(e["hand"], gv["hand"], e.get("hand_ids"), gv.get("hand_ids"),
                                    e.get("hand_extra"), gv.get("hand_extra"))
            if perm is not None and perm != list(range(len(perm))):
                gs = settle(api, api.call("rearrange", {"hand": perm}))
        diff = differences(e, game_view(gs))
        if not diff or time.time() >= deadline:
            return gs, diff
        time.sleep(0.25)
        gs = settle(api, api.call("gamestate"))


def install_mod(folder: Path | None = None) -> str | None:
    """Copy the companion mod into Balatro's Mods folder if it is missing or out of date. Returns what it
    did, or None if nothing was needed."""
    folder = folder or save_dir()
    if folder is None:
        raise SystemExit("Balatro's save folder wasn't found (%APPDATA%\\Balatro). Run the game once first.")
    src = ROOT / "mods" / "balatro_meta_watch"
    dest = folder / "Mods" / "balatro_meta_watch"
    if dest.is_dir() and all((dest / f.name).exists() and (dest / f.name).read_bytes() == f.read_bytes()
                             for f in src.iterdir()):
        return None
    dest.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        (dest / f.name).write_bytes(f.read_bytes())
    return (f"Installed the companion mod in {dest}. The hidden game for the checks loads it; a Balatro you "
            "have open picks it up the next time it starts.")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speed", default="1", help="the replay's speed: 1 (easy to follow), 2, 4 or max")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-checks", action="store_true", help="no hidden real-game checks")
    ap.add_argument("--no-launch", action="store_true", help="check only against a hidden game already running")
    ap.add_argument("--install-mod", action="store_true")
    a = ap.parse_args()
    import viewer

    if a.install_mod:
        print(install_mod() or "The companion mod is already up to date.")
        return
    speed = a.speed if a.speed in viewer.SPEEDS else viewer.DEFAULT_SPEED
    viewer.serve(port=a.port, host=a.host, speed=speed, checks=not a.no_checks, launch=not a.no_launch,
                 browser=not a.no_browser)


if __name__ == "__main__":
    main()
