"""Strategist — a Durak bot for the durak_bot tournament engine.

How it plays
------------
* Card tracking.  The engine never calls ``on_opponent_move``, so the bot
  rebuilds what it knows from the ``GameState`` snapshots: which cards are
  discarded, which are known to be in the opponent's hand, and which are
  still unseen.
* Early game (deck > 12): fast heuristics.
    - Attack: the engine lets the first attack contain any cards (up to 6),
      so open with all low non-trump cards at once.  The opponent either
      spends cards beating them or takes junk; trumps and high cards are kept
      for defence.
    - Add: throw in matching low cards.
    - Defend: beat everything with the cheapest cover when possible (that
      takes the initiative); otherwise take.
* Late game (deck <= 12): alpha-beta search over the exact engine rules,
  averaged over sampled deals of the unseen cards (determinised Monte
  Carlo).  The key fact it exploits: once the deck is empty, an attacker
  holding <= 6 cards wins by playing its whole hand, so the search fights
  for the initiative at the moment the deck runs out.  With an empty deck
  the opponent's hand is usually known exactly and the search is exact.
* It never steers into a both-hands-empty "draw": the provided engine loops
  forever in that case.

Every move it returns is legal under ``DurakGame``'s validation.  If anything
goes wrong internally it falls back to a safe legal move rather than
raising.
"""

from __future__ import annotations

import random
import time

from durak_bot.bot import (
    RANKS,
    SUITS,
    AttackMove,
    Card,
    DefendMove,
    DurakBot,
    GameState,
    PassMove,
    TakeMove,
)

# --------------------------------------------------------------------------- #
#  Card encoding: index = rank * 4 + suit, hands are 36-bit masks              #
# --------------------------------------------------------------------------- #

N_CARDS = 36
ALL_MASK = (1 << N_CARDS) - 1
CARDS = [Card(RANKS[i >> 2], SUITS[i & 3]) for i in range(N_CARDS)]
CARD_IDX = {c: i for i, c in enumerate(CARDS)}
RANK_MASK = [sum(1 << (r * 4 + s) for s in range(4)) for r in range(9)]
MAX_TABLE = 6

WIN, LOSS = 1.0, -1.0
# Both hands empty at once is a "draw", but the provided engine then loops
# forever.  The bot treats it as a loss so it never steers into one.
HANG = -1.0


def bits(m: int) -> list[int]:
    out = []
    while m:
        b = m & -m
        out.append(b.bit_length() - 1)
        m ^= b
    return out


def to_mask(cards) -> int:
    m = 0
    for c in cards:
        m |= 1 << CARD_IDX[c]
    return m


def mask_of(idxs) -> int:
    m = 0
    for i in idxs:
        m |= 1 << i
    return m


def ranks_mask(m: int) -> int:
    """Mask of all cards sharing a rank with any card in m."""
    out = 0
    for r in range(9):
        if m & RANK_MASK[r]:
            out |= RANK_MASK[r]
    return out


class Ctx:
    """Trump-dependent lookup tables and matching helpers."""

    def __init__(self, trump: int) -> None:
        self.t = trump
        self._cover_cache: dict = {}
        self.trump_mask = sum(1 << (r * 4 + trump) for r in range(9))
        self.val = [(i >> 2) + (9 if (i & 3) == trump else 0) for i in range(N_CARDS)]
        self.beat = []
        for i in range(N_CARDS):
            r, s = i >> 2, i & 3
            m = 0
            for r2 in range(r + 1, 9):
                m |= 1 << (r2 * 4 + s)
            if s != trump:
                m |= self.trump_mask
            self.beat.append(m)

    # -- bipartite matching (Kuhn) ---------------------------------------- #
    def _aug(self, ai, atks, D, owner, seen):
        cand = self.beat[atks[ai]] & D & ~seen[0]
        while cand:
            b = cand & -cand
            cand ^= b
            seen[0] |= b
            d = b.bit_length() - 1
            o = owner.get(d)
            if o is None or self._aug(o, atks, D, owner, seen):
                owner[d] = ai
                return True
        return False

    def can_cover(self, D: int, atks: list[int]) -> bool:
        if len(atks) > D.bit_count():
            return False
        owner: dict[int, int] = {}
        for ai in range(len(atks)):
            if not self._aug(ai, atks, D, owner, [0]):
                return False
        return True

    def max_match(self, D: int, atks: list[int]) -> list[tuple[int, int]]:
        owner: dict[int, int] = {}
        for ai in range(len(atks)):
            self._aug(ai, atks, D, owner, [0])
        return [(atks[ai], d) for d, ai in owner.items()]

    # -- cheapest full covers ---------------------------------------------- #
    def covers(self, D: int, atks: list[int], k: int = 1, node_limit: int = 600):
        key = (D, tuple(atks), k)
        hit = self._cover_cache.get(key)
        if hit is None:
            if len(self._cover_cache) > 200000:
                self._cover_cache.clear()
            hit = self._cover_cache[key] = self._covers(D, atks, k, node_limit)
        return hit

    def _covers(self, D: int, atks: list[int], k: int, node_limit: int):
        """Up to k cheapest full covers with distinct sets of used cards.

        Returns list of (cost, used_mask, [(attack, defence), ...]).
        """
        if not atks:
            return [(0, 0, [])]
        if not self.can_cover(D, atks):
            return []
        val, beat = self.val, self.beat
        order = sorted(atks, key=lambda a: (beat[a] & D).bit_count())
        best: list = []
        used_seen: set[int] = set()
        nodes = [0]
        n = len(order)

        def rec(i, used, cost, pairs):
            nodes[0] += 1
            if len(best) >= k and cost >= best[-1][0]:
                return
            if i == n:
                if used in used_seen:
                    return
                used_seen.add(used)
                best.append((cost, used, list(pairs)))
                best.sort(key=lambda x: x[0])
                del best[k:]
                return
            if nodes[0] > node_limit and best:
                return
            a = order[i]
            cand = bits(beat[a] & D & ~used)
            cand.sort(key=val.__getitem__)
            for d in cand:
                nu = used | (1 << d)
                if i + 1 < n and not self.can_cover(D & ~nu, order[i + 1:]):
                    continue
                pairs.append((a, d))
                rec(i + 1, nu, cost + val[d], pairs)
                pairs.pop()

        rec(0, 0, 0, [])
        return best

    def partial_options(self, D: int, U: int):
        """Partial defences: list of (used_mask, beaten_attack_mask, pairs)."""
        atks = sorted(bits(U), key=lambda a: -self.val[a])
        opts = [(0, 0, [])]  # beat nothing: take only the attack cards
        mm = self.max_match(D, atks)
        if mm:
            opts.append((mask_of(d for _, d in mm), mask_of(a for a, _ in mm), mm))
        cheap = [(a, d) for a, d in mm if not (1 << d) & self.trump_mask]
        if cheap and len(cheap) != len(mm):
            opts.append((mask_of(d for _, d in cheap), mask_of(a for a, _ in cheap), cheap))
        return opts

    # -- candidate attacks ------------------------------------------------- #
    def attack_options(self, A: int, limit_singles: int = 3) -> list[int]:
        val = self.val
        cards = sorted(bits(A), key=val.__getitem__)
        n = len(cards)
        opts: list[int] = []
        seen: set[int] = set()

        def add(m):
            if m and m.bit_count() <= MAX_TABLE and m not in seen:
                seen.add(m)
                opts.append(m)

        if n <= MAX_TABLE:
            add(A)
        for kk in range(min(MAX_TABLE, n), 0, -1):
            add(mask_of(cards[:kk]))
        if n > MAX_TABLE:
            add(mask_of(cards[-1:] + cards[:5]))
            add(mask_of(cards[-2:] + cards[:4]))
            add(mask_of(cards[-6:]))
        non_trump = [c for c in cards if not (1 << c) & self.trump_mask]
        add(mask_of(non_trump[:MAX_TABLE]))
        for r in range(9):
            add(A & RANK_MASK[r])
        for c in cards[:limit_singles]:
            add(1 << c)
        if n <= MAX_TABLE:
            for c in cards:
                add(A & ~(1 << c))
        return opts

    def add_options(self, A: int, Ta: int) -> list[int]:
        room = MAX_TABLE - Ta.bit_count()
        if room <= 0 or not A:
            return []
        addable = sorted(bits(A & ranks_mask(Ta)), key=self.val.__getitem__)
        if not addable:
            return []
        opts = [mask_of(addable[:room])]
        if len(addable) > 1:
            opts.append(1 << addable[0])
        nt = [c for c in addable if not (1 << c) & self.trump_mask][:room]
        if nt:
            opts.append(mask_of(nt))
        return list(dict.fromkeys(opts))


# --------------------------------------------------------------------------- #
#  Perfect-information search for one determinised deal                       #
# --------------------------------------------------------------------------- #


class Solver:
    """Alpha-beta over the exact DurakGame rules.  Values are for player 0 (us)."""

    COVER_K = 3

    def __init__(self, ctx: Ctx, deck: list[int], partial: tuple[bool, bool],
                 budget: int, max_rounds: int = 8, deadline: float = float("inf")) -> None:
        self.deadline = deadline
        self.out = self.timed_out = False
        self.ctx = ctx
        self.deck = deck
        self.L = len(deck)
        self.partial = partial
        self.budget = budget
        self.max_rounds = max_rounds
        self.nodes = 0
        self.memo: dict = {}

    # -- helpers ----------------------------------------------------------- #
    def _fill(self, hand: int, p: int):
        deck, L = self.deck, self.L
        while p < L and hand.bit_count() < 6:
            hand |= 1 << deck[p]
            p += 1
        return hand, p

    def _tick(self) -> bool:
        """Count a node; True when the search must stop expanding."""
        self.nodes += 1
        if not self.out:
            if self.nodes > self.budget:
                self.out = True
            elif not self.nodes & 63 and time.perf_counter() > self.deadline:
                self.out = self.timed_out = True
        return self.out

    def _hands(self, hA, hD, att):
        return (hA, hD) if att == 0 else (hD, hA)

    def evaluate(self, h0, h1, att, p) -> float:
        ctx = self.ctx
        n0, n1 = h0.bit_count(), h1.bit_count()
        tv0 = sum(ctx.val[c] for c in bits(h0 & ctx.trump_mask))
        tv1 = sum(ctx.val[c] for c in bits(h1 & ctx.trump_mask))
        s = 0.07 * (n1 - n0) + 0.01 * (tv0 - tv1) + (0.2 if att == 0 else -0.2)
        return max(-0.9, min(0.9, s))

    # -- round start ------------------------------------------------------- #
    def round_start(self, h0, h1, att, p, depth, alpha=-2.0, beta=2.0) -> float:
        if p >= self.L:
            if not h0 and not h1:
                return HANG
            if not h0:
                return WIN
            if not h1:
                return LOSS
            A, D = (h0, h1) if att == 0 else (h1, h0)
            nA = A.bit_count()
            if nA <= MAX_TABLE and (D.bit_count() != nA or not self.ctx.can_cover(D, bits(A))):
                return WIN if att == 0 else LOSS
        if depth <= 0 or self._tick():
            return self.evaluate(h0, h1, att, p)
        key = (h0, h1, att, p)
        ent = self.memo.get(key)
        if ent is not None:
            v, flag = ent
            if flag == 0 or (flag == 1 and v >= beta) or (flag == -1 and v <= alpha):
                return v
        a0, b0 = alpha, beta
        A, D = (h0, h1) if att == 0 else (h1, h0)
        maxi = att == 0
        best = -2.0 if maxi else 2.0
        for S in self.ctx.attack_options(A):
            v = self.defend(A & ~S, D, att, p, S, 0, S, depth, alpha, beta)
            if maxi:
                if v > best:
                    best = v
                alpha = max(alpha, v)
            else:
                if v < best:
                    best = v
                beta = min(beta, v)
            if alpha >= beta:
                break
        flag = -1 if best <= a0 else (1 if best >= b0 else 0)
        self.memo[key] = (best, flag)
        return best

    def end_round(self, hA, hD, att, p, next_att, depth, alpha, beta) -> float:
        hA, p = self._fill(hA, p)
        hD, p = self._fill(hD, p)
        h0, h1 = self._hands(hA, hD, att)
        return self.round_start(h0, h1, next_att, p, depth - 1, alpha, beta)

    # -- defender ---------------------------------------------------------- #
    def defend_children(self, hA, hD, att, p, Ta, Td, U, k=None):
        """Yield (label, thunk-args) describing defender options."""
        ctx = self.ctx
        out = [("take", None)]
        for cost, used, pairs in ctx.covers(hD, bits(U), k or self.COVER_K):
            out.append(("cover", (used, pairs)))
        if self.partial[1 - att]:
            for used, beaten, pairs in ctx.partial_options(hD, U):
                if beaten != U:
                    out.append(("partial", (used, beaten, pairs)))
        return out

    def defend_value(self, opt, hA, hD, att, p, Ta, Td, U, depth, alpha, beta):
        kind, data = opt
        if kind == "take":
            return self.end_round(hA, hD | Ta | Td, att, p, att, depth, alpha, beta)
        if kind == "cover":
            used, _ = data
            hD2 = hD & ~used
            if self.can_add(hA, Ta):
                return self.add_phase(hA, hD2, att, p, Ta, Td | used, depth, alpha, beta)
            return self.end_round(hA, hD2, att, p, 1 - att, depth, alpha, beta)
        used, beaten, _ = data
        hD2 = (hD & ~used) | (U & ~beaten)
        return self.end_round(hA, hD2, att, p, 1 - att, depth, alpha, beta)

    def defend(self, hA, hD, att, p, Ta, Td, U, depth, alpha, beta) -> float:
        if self._tick():
            return self.evaluate(*self._hands(hA, hD | U, att), att, p)
        maxi = att == 1  # defender is us when attacker is the opponent
        best = -2.0 if maxi else 2.0
        for opt in self.defend_children(hA, hD, att, p, Ta, Td, U):
            v = self.defend_value(opt, hA, hD, att, p, Ta, Td, U, depth, alpha, beta)
            if maxi:
                best = max(best, v)
                alpha = max(alpha, v)
            else:
                best = min(best, v)
                beta = min(beta, v)
            if alpha >= beta:
                break
        return best

    # -- attacker adding --------------------------------------------------- #
    @staticmethod
    def can_add(hA, Ta) -> bool:
        return Ta.bit_count() < MAX_TABLE and bool(hA & ranks_mask(Ta))

    def add_phase(self, hA, hD, att, p, Ta, Td, depth, alpha, beta) -> float:
        if self._tick():
            return self.evaluate(*self._hands(hA, hD, att), 1 - att, p)
        maxi = att == 0
        best = -2.0 if maxi else 2.0
        opts = [0] + self.ctx.add_options(hA, Ta)
        for S in opts:
            if S == 0:
                v = self.end_round(hA, hD, att, p, 1 - att, depth, alpha, beta)
            else:
                v = self.defend(hA & ~S, hD, att, p, Ta | S, Td, S, depth, alpha, beta)
            if maxi:
                best = max(best, v)
                alpha = max(alpha, v)
            else:
                best = min(best, v)
                beta = min(beta, v)
            if alpha >= beta:
                break
        return best


# --------------------------------------------------------------------------- #
#  The bot                                                                    #
# --------------------------------------------------------------------------- #


class StrategistBot(DurakBot):
    # Use the engine's unenforced partial defence?  The DefendMove docstring
    # says partial defence is not allowed, so this is OFF by default.
    USE_PARTIAL_DEFENSE = False

    SEARCH_DECK = 12         # use search when deck_size <= this
    SAMPLES = 32             # determinisations per search decision
    NODE_BUDGET = 3000       # search nodes per determinisation
    TIME_LIMIT = 0.4         # seconds per decision (soft cap)
    JUNK_VAL = 7             # open with non-trumps up to this rank index (7 = K)
    ADD_VAL = 7              # throw in matching cards up to this value
    COVER_MAX_VAL = 20       # always cover if no card above this value is needed
    COVER_TRUMPS_FREE = 9    # ...or if at most this many trumps are needed
    TAKE_AVOID_CARDS = 3     # ...or if taking would mean picking up this many cards

    def __init__(self) -> None:
        self.rng = random.Random(20261130)
        self.fallbacks = 0
        self._reset(None, ())

    def get_name(self) -> str:
        return "Strategist"

    # -- lifecycle --------------------------------------------------------- #
    def _reset(self, trump_suit, hand) -> None:
        self.ctx = Ctx(SUITS.index(trump_suit)) if trump_suit in SUITS else None
        self.my = to_mask(hand) if hand else 0
        self.gone = 0
        self.opp_known = 0
        self.opp_partial = False
        self.pending = None

    def on_game_start(self, trump_suit: str, hand: tuple[Card, ...]) -> None:
        self._reset(trump_suit, hand)

    # -- main entry -------------------------------------------------------- #
    def make_move(self, state: GameState):
        try:
            new_game = self.pending is not None and state.round_number < self.pending["round"]
            if new_game or self.ctx is None or SUITS[self.ctx.t] != state.trump_suit:
                self._reset(state.trump_suit, state.hand)
            self._observe(state)
            move, record = self._decide(state)
            self.pending = record
            return move
        except Exception:  # never crash: fall back to something legal
            self.fallbacks += 1
            self.pending = None
            return self._safe_move(state)

    @staticmethod
    def _safe_move(state: GameState):
        hand = sorted(state.hand)
        if state.is_attacking:
            if not state.table:
                return AttackMove(cards=(hand[0],)) if hand else PassMove()
            return PassMove()
        return TakeMove()

    # -- knowledge tracking -------------------------------------------------- #
    def _observe(self, st: GameState) -> None:
        my = to_mask(st.hand)
        Ta = to_mask(a for a, _ in st.table)
        Td = to_mask(d for _, d in st.table if d is not None)
        P = self.pending
        if P is not None and P["round"] != st.round_number:
            self._resolve(P, st, my, Ta)
            self.pending = None
        table = Ta | Td
        self.opp_known &= ~(table | my)
        self.gone &= ~(table | my)
        self.my = my
        if self.opp_known.bit_count() > st.opponent_card_count:
            self.opp_known = 0  # inconsistent knowledge: forget it

    def _forget_possible_defenders(self, U: int) -> None:
        beaters = 0
        for a in bits(U):
            beaters |= self.ctx.beat[a]
        self.opp_known &= ~beaters

    def _resolve(self, P: dict, st: GameState, my_now: int, Ta_now: int) -> None:
        if P["role"] == "def":
            if P["move"] != "take":
                self.gone |= (P["Ta"] | P["Td"]) & ~my_now
            return
        if P["move"] == "pass":
            self.gone |= P["Ta"] | P["Td"]
            return
        if st.is_attacking:  # defender took everything
            self.opp_known |= P["Ta"] | P["Td"]
            return
        # Defender beat everything, or used a partial defence.
        U = P["U"]
        u = U.bit_count()
        self.gone |= P["Td"] | (P["Ta"] & ~U)
        opp_post = st.opponent_card_count + Ta_now.bit_count()
        my_draw = my_now.bit_count() - P["my_after"].bit_count()
        opp_draw = (P["deck"] - st.deck_size) - my_draw
        opp_pre = opp_post - opp_draw
        if opp_pre == P["opp_count"] - u:
            self.gone |= U
        else:
            self.opp_partial = True
        self._forget_possible_defenders(U)

    def _pool(self, st: GameState, table: int) -> tuple[int, int]:
        pool = ALL_MASK & ~(self.my | self.gone | self.opp_known | table)
        n_unknown = max(0, st.opponent_card_count - self.opp_known.bit_count())
        return pool, n_unknown

    def _sample(self, pool_list, n_unknown, deck_size):
        self.rng.shuffle(pool_list)
        opp = self.opp_known | mask_of(pool_list[:n_unknown])
        deck = pool_list[n_unknown:n_unknown + deck_size]
        return opp, deck

    # -- decisions ----------------------------------------------------------- #
    def _decide(self, st: GameState):
        ctx = self.ctx
        my = self.my
        Ta = to_mask(a for a, _ in st.table)
        Td = to_mask(d for _, d in st.table if d is not None)
        U = to_mask(a for a, d in st.table if d is None)
        base = dict(round=st.round_number, opp_count=st.opponent_card_count,
                    deck=st.deck_size)

        if not my:  # only in degenerate engine states
            if st.is_attacking:
                return PassMove(), None
            return TakeMove(), None

        options = self._root_options(st, my, Ta, Td, U)
        if len(options) == 1:
            choice = options[0]
        elif st.deck_size <= self.SEARCH_DECK:
            choice = self._search_choice(st, options, my, Ta, Td, U)
        else:
            choice = self._heuristic_choice(st, options, my, Ta, Td, U)
        return self._make(choice, st, my, Ta, Td, U, base)

    def _root_options(self, st, my, Ta, Td, U):
        ctx = self.ctx
        if st.is_attacking:
            if not st.table:
                return [("attack", S) for S in ctx.attack_options(my, limit_singles=9)]
            return [("pass", 0)] + [("add", S) for S in ctx.add_options(my, Ta)]
        opts = [("take", None)]
        for cost, used, pairs in ctx.covers(my, bits(U), k=6):
            opts.append(("cover", (used, pairs)))
        if self.USE_PARTIAL_DEFENSE:
            for used, beaten, pairs in ctx.partial_options(my, U):
                if beaten != U:
                    opts.append(("partial", (used, beaten, pairs)))
        return opts

    def _make(self, choice, st, my, Ta, Td, U, base):
        kind, data = choice
        rec = dict(base)
        if kind in ("attack", "add"):
            S = data
            move = AttackMove(cards=tuple(CARDS[i] for i in sorted(bits(S))))
            rec.update(role="att", move="attack", Ta=Ta | S, Td=Td, U=U | S, my_after=my & ~S)
        elif kind == "pass":
            move = PassMove()
            rec.update(role="att", move="pass", Ta=Ta, Td=Td, U=U, my_after=my)
        elif kind == "take":
            move = TakeMove()
            rec.update(role="def", move="take", Ta=Ta, Td=Td, U=U, my_after=my | Ta | Td)
        elif kind == "cover":
            used, pairs = data
            move = DefendMove(beats=tuple((CARDS[a], CARDS[d]) for a, d in pairs))
            rec.update(role="def", move="defend", Ta=Ta, Td=Td | used, U=0, my_after=my & ~used)
        else:  # partial
            used, beaten, pairs = data
            if pairs:
                beats = tuple((CARDS[a], CARDS[d]) for a, d in pairs)
            else:  # a no-op beat: the engine ignores it and we take the attack cards
                a = bits(U)[0]
                beats = ((CARDS[a], CARDS[a]),)
            move = DefendMove(beats=beats)
            rec.update(role="def", move="defend", Ta=Ta, Td=Td | used, U=0,
                       my_after=(my & ~used) | (U & ~beaten))
        return move, rec

    # -- heuristic play (large deck) --------------------------------------- #
    def _heuristic_choice(self, st, options, my, Ta, Td, U):
        ctx = self.ctx
        val = ctx.val
        kinds = {k for k, _ in options}
        if "attack" in kinds:
            cards = sorted(bits(my), key=val.__getitem__)
            junk = [c for c in cards if val[c] <= self.JUNK_VAL]
            if junk:
                return ("attack", mask_of(junk[:MAX_TABLE]))
            low = cards[0]
            same = [c for c in cards if (c >> 2) == (low >> 2) and val[c] <= self.ADD_VAL]
            return ("attack", mask_of(same) | (1 << low))
        if "pass" in kinds:
            room = MAX_TABLE - Ta.bit_count()
            addable = [c for c in sorted(bits(my & ranks_mask(Ta)), key=val.__getitem__)
                       if val[c] <= self.ADD_VAL][:room]
            return ("add", mask_of(addable)) if addable else ("pass", 0)
        covers = [o for o in options if o[0] == "cover"]
        if covers:
            used = covers[0][1][0]
            top = max(val[c] for c in bits(used))
            n_trumps = (used & ctx.trump_mask).bit_count()
            if top <= self.COVER_MAX_VAL or n_trumps <= self.COVER_TRUMPS_FREE \
                    or U.bit_count() + Td.bit_count() >= self.TAKE_AVOID_CARDS:
                return covers[0]
        partials = [o for o in options if o[0] == "partial"]
        if partials:
            return max(partials, key=lambda o: o[1][1].bit_count())
        return ("take", None)

    # -- search play (small deck) ------------------------------------------ #
    def _search_choice(self, st, options, my, Ta, Td, U):
        ctx = self.ctx
        pool, n_unknown = self._pool(st, Ta | Td)
        pool_list = bits(pool)
        exact = st.deck_size == 0 and len(pool_list) == n_unknown
        n_samples = 1 if exact else self.SAMPLES
        budget = self.NODE_BUDGET * (5 if exact else 1)
        partial = (self.USE_PARTIAL_DEFENSE, self.opp_partial)
        pref = self._heuristic_choice(st, options, my, Ta, Td, U)
        if pref not in options:
            options = options + [pref]
        totals = [0.0] * len(options)
        t0 = time.perf_counter()
        deadline = t0 + self.TIME_LIMIT
        done = 0
        for _ in range(n_samples):
            opp, deck = self._sample(pool_list, n_unknown, st.deck_size)
            solver = Solver(ctx, deck, partial, budget, deadline=deadline)
            vals = [self._root_value(solver, opt, st, my, opp, Ta, Td, U) for opt in options]
            if solver.timed_out and done:
                break  # incomplete sample: drop it
            totals = [t + v for t, v in zip(totals, vals)]
            done += 1
            if time.perf_counter() > deadline:
                break
        # Tie-break towards the heuristic's preference.
        best_i = max(range(len(options)),
                     key=lambda i: (round(totals[i] / done, 6), options[i] == pref))
        return options[best_i]

    def _root_value(self, solver: Solver, opt, st, my, opp, Ta, Td, U) -> float:
        kind, data = opt
        depth = solver.max_rounds
        if kind == "attack":
            return solver.defend(my & ~data, opp, 0, 0, data, 0, data, depth, -2.0, 2.0)
        if kind == "add":
            return solver.defend(my & ~data, opp, 0, 0, Ta | data, Td, data, depth, -2.0, 2.0)
        if kind == "pass":
            return solver.end_round(my, opp, 0, 0, 1, depth, -2.0, 2.0)
        # We are the defender (player 0), the opponent attacks (att = 1).
        return solver.defend_value(opt, opp, my, 1, 0, Ta, Td, U, depth, -2.0, 2.0)
