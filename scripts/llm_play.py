"""Turn-by-turn LLM play harness for Silent A0 runs.

Each invocation applies at most ONE action and prints the next decision
point in a compact form, so an LLM can play the whole run by reading the
summary and issuing `--action N --kind combat|strategy`.

Session state is stored as a replayable action history (seeded env, so the
replay is deterministic — same mechanism as StrategicEnv.fork()).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


def _sts2_root():
    """Locate the main sts2-hrl-agent repo (sim + sts2_hrl + vendor).

    Priority: $STS2_HRL_ROOT > sibling directory ../sts2-hrl-agent.
    Run with the MAIN repo's venv so sts2_env/torch/sb3 resolve.
    """
    env = os.environ.get('STS2_HRL_ROOT')
    candidates = [Path(env)] if env else []
    here = Path(__file__).resolve().parent  # .../sts2-llm-play/scripts
    candidates.append(here.parent.parent / 'sts2-hrl-agent')
    for c in candidates:
        if (c / 'sts2_hrl').is_dir():
            return c.resolve()
    raise SystemExit(
        'Cannot locate sts2-hrl-agent repo. Set STS2_HRL_ROOT to its path '
        '(and run with its .venv python so sts2_env/torch/sb3 resolve).')


_ROOT = _sts2_root()
sys.path.insert(0, str(_ROOT))

from sts2_env.core.constants import ACTION_END_TURN, MAX_ENEMIES, MAX_HAND_SIZE
from sts2_env.gym_env.action_space import get_action_mask

from sts2_hrl.env import StrategicEnv

MAX_STEPS = 4000


class NeedInput(Exception):
    pass


class InteractiveStub:
    """Combat model that stops the loop and asks the LLM for a decision."""

    def __init__(self, recorder):
        self.recorder = recorder
        self.potion_uses = 0

    def predict(self, obs, action_masks, deterministic=True):
        self.recorder.append(('combat', int(np.flatnonzero(action_masks)[-1])))
        raise NeedInput()


def compact_combat(env):
    combat = env.mgr.get_combat_state()
    p = combat.player
    lines = [f"hp {p.current_hp}/{p.max_hp} block {p.block} energy "
             f"{combat.energy}/{combat.max_energy} round {combat.round_number}"]
    for i, c in enumerate(combat.hand[:MAX_HAND_SIZE]):
        ref_stats = f"dmg {c.base_damage or 0} blk {c.base_block or 0}" if (
            c.base_damage or c.base_block) else ""
        lines.append(f"  hand[{i}] {c.card_id.name} cost{c.cost} "
                     f"{c.card_type.name} {ref_stats}")
    for j, e in enumerate(combat.enemies):
        if not e.is_alive:
            continue
        ai = combat.enemy_ais.get(e.combat_id)
        intents = []
        if ai is not None and ai.current_move is not None:
            for it in ai.current_move.intents[:3]:
                intents.append(f"{it.intent_type.name}:{it.damage}x{it.hits}")
        pw = {str(k).split('.')[-1]: v for k, v in e.powers.items()
              if v} if e.powers else {}
        lines.append(f"  enemy[{j}] {e.combat_id} hp {e.current_hp}/{e.max_hp} "
                     f"block {e.block} intent {intents} status {pw}")
    valid = [int(i) for i in np.flatnonzero(get_action_mask(combat))]
    lines.append(f"valid combat actions: {valid}")
    return '\n'.join(lines)


def compact_strategy(env):
    actions = env.choices()
    rs = env.mgr.run_state
    deck_ids = ' '.join(f"{c.card_id.name}{'+*' if c.upgraded else ''}"
                        for c in rs.player.deck)
    lines = [f"phase {env.mgr.phase} act {rs.current_act_index + 1} "
             f"floor {rs.total_floor} "
             f"hp {rs.player.current_hp}/{rs.player.max_hp} "
             f"gold {rs.player.gold} deck[{len(rs.player.deck)}]: {deck_ids}"]
    for i, a in enumerate(actions[:MAX_ENEMIES * 20]):
        brief = {k: v for k, v in a.items()
                 if k in ('action', 'index', 'card_id', 'rarity', 'upgraded',
                          'name', 'coords', 'choice', 'relic_id', 'potion_id',
                          'service', 'price')}
        lines.append(f"  [{i}] {json.dumps(brief, default=str)[:140]}")
    if env.mgr.phase == 'MAP_CHOICE' and rs.map:
        pts = sorted(rs.map.all_points(), key=lambda q: (q.col, q.row))
        lines.append('MAP ' + ' '.join(
            f"{p.col},{p.row}:{p.point_type.name.split('.')[-1]}"
            for p in pts if p.col >= 0))
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=4000000)
    parser.add_argument('--session', required=True)
    parser.add_argument('--action', type=int, default=None)
    parser.add_argument('--kind', choices=('combat', 'strategy'), default=None)
    parser.add_argument('--new', action='store_true', help='start a fresh session')
    args = parser.parse_args()

    sess_path = Path(args.session)
    session = dict(seed=args.seed, history=[])
    if sess_path.exists() and not args.new:
        session = json.loads(sess_path.read_text(encoding='utf-8'))
    elif args.new or not sess_path.exists():
        sess_path.write_text(json.dumps(session), encoding='utf-8')

    history = [tuple(h) for h in session['history']]
    combat_queue = [a for k, a in history if k == 'combat']
    qi = 0

    class ReplayStub:
        def predict(self, obs, action_masks, deterministic=True):
            nonlocal qi
            if qi < len(combat_queue):
                a = combat_queue[qi]
                qi += 1
                return a, None
            raise IndexError('need input')

    stub = ReplayStub()
    env = StrategicEnv(stub, acts=1, character='Silent', ascension=0)
    env.reset(seed=session['seed'])

    term = trunc = False
    for i, (kind, action) in enumerate(history):
        try:
            if kind == 'combat':
                env._combat_step(action)
            else:
                env.step(action)
        except IndexError:
            break  # auto-advance ran past the replayed history: caught up
        if env.ended:
            break

    applied = False
    if args.action is not None and args.kind:
        history.append((args.kind, int(args.action)))
        session['history'] = [list(h) for h in history]
        sess_path.write_text(json.dumps(session), encoding='utf-8')
        try:
            if args.kind == 'combat':
                env._combat_step(int(args.action))
            else:
                env.step(int(args.action))
            applied = True
        except IndexError:
            applied = True  # action applied; the next decision needs input
        if env.ended:
            info = env.info()
            print(json.dumps(dict(done=True, **info), default=str))
            return

    # print the next decision point
    if env.mgr.phase == 'COMBAT':
        print(compact_combat(env))
        print(f"KIND combat | applied={applied} | history_len={len(history)}")
    else:
        print(compact_strategy(env))
        print(f"KIND strategy | applied={applied} | history_len={len(history)}")


if __name__ == '__main__':
    main()
