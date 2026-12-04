"""Build the Silent combat BC dataset from MCP recordings.

For every pair of consecutive combat states within the same battle, infer the
human action (card played + target, potion used, or end turn) and emit
(observation, action_index, action_mask) triples in the simulator's exact
formats:

  observation — encode_observation layout (217) + SILENT_EXTRA poison block
  (6) = 223 dims, matching sts2_hrl.combat.combat_observation('Silent').
  action — sts2_env action indices: 0 end turn, 1+i self/all card play,
  1+MAX_HAND_SIZE+i*MAX_ENEMIES+j targeted play, POTION_ACTION_START+... potion.

Hand card damage/block/cost come from the sim's reference cards (the JSON
carries ids + upgraded only); intent damage comes from the label field
("8" or "8x2").
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

import os
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / os.environ.get('STS2_HRL_ROOT', '../sts2-hrl-agent')))
from sts2_env.cards.factory import create_reference_card
from sts2_env.core.constants import (
    ACTION_END_TURN, MAX_ENEMIES, MAX_HAND_SIZE, MAX_POTION_SLOTS,
    POTION_ACTION_SIZE, POTION_ACTION_START, POTION_TARGET_OPTIONS)
from sts2_env.core.enums import CardId, CardType, IntentType, PowerId

CARD_IDS = list(CardId)
NUM_CARD_IDS = len(CARD_IDS)
CARD_ID_TO_IDX = {cid: i for i, cid in enumerate(CARD_IDS)}
PLAYER_POWERS = [PowerId.STRENGTH, PowerId.DEXTERITY, PowerId.VULNERABLE,
                 PowerId.WEAK, PowerId.FRAIL, PowerId.ARTIFACT]
INTENT_TYPES = [IntentType.ATTACK, IntentType.MULTI_ATTACK, IntentType.DEFEND,
                IntentType.BUFF, IntentType.DEBUFF, IntentType.HEAL]
MAX_INTENTS_PER_MOVE = 3
INTENT_SLOT_FEATURES = 8
ENEMY_FEATURES = 30
OBS_SIZE = 217
SILENT_EXTRA = MAX_ENEMIES + 1
OBS_SILENT = OBS_SIZE + SILENT_EXTRA
ACTION_SPACE = 1 + MAX_HAND_SIZE + MAX_HAND_SIZE * MAX_ENEMIES + POTION_ACTION_SIZE

_STATUS_TO_POWER = {
    'WEAK_POWER': PowerId.WEAK, 'VULNERABLE_POWER': PowerId.VULNERABLE,
    'STRENGTH_POWER': PowerId.STRENGTH, 'DEXTERITY_POWER': PowerId.DEXTERITY,
    'FRAIL_POWER': PowerId.FRAIL, 'ARTIFACT_POWER': PowerId.ARTIFACT,
    'POISON_POWER': PowerId.POISON,
}

_ref_cache = {}


def ref_card(name, upgraded):
    key = (name, bool(upgraded))
    if key not in _ref_cache:
        try:
            _ref_cache[key] = create_reference_card(
                CardId[name], upgraded=bool(upgraded), allow_generation=True)
        except Exception:
            _ref_cache[key] = None
    return _ref_cache[key]


def hand_obs_slot(card, slot):
    """5 features of one hand card at its slot (idx*CARD slots handled by caller)."""
    feats = [0.0] * 5
    ref = ref_card(card.get('id'), card.get('upgraded'))
    if card.get('id') in CARD_ID_TO_IDX:
        feats[0] = (CARD_ID_TO_IDX[CardId[card['id']]] + 1) / (NUM_CARD_IDS + 1)
    if ref is not None:
        cost = card.get('cost')
        try:
            cost = int(cost) if cost is not None else (ref.cost or 0)
        except (TypeError, ValueError):
            cost = ref.cost or 0  # "X" or other non-numeric labels
        feats[1] = max(0, cost) / 5
        feats[2] = (ref.base_damage or 0) / 50
        feats[3] = (ref.base_block or 0) / 50
        feats[4] = 1.0 if ref.card_type == CardType.ATTACK else 0.0
    return feats


def norm_tt(x):
    return (x or '').replace('_', '').replace(' ', '').upper()


def status_amount(status_list, power_id):
    want = str(power_id).split('.')[-1] + '_POWER'
    for st in status_list or []:
        if st.get('id') == want:
            return st.get('amount') or 0
    return 0


def encode_state(st):
    """Recorded combat state -> 223-dim sim observation (Silent)."""
    obs = np.zeros(OBS_SIZE + SILENT_EXTRA, np.float32)
    p = st['player']
    obs[0] = p['hp'] / max(1, p['max_hp'])
    obs[1] = p.get('block', 0) / 50
    obs[2] = p.get('energy', 0) / 10
    obs[3] = p.get('max_energy', 3) / 10
    # stars unknown from the bridge; kept 0 (only affects Stars-gated cards)
    idx = 5
    for pid in PLAYER_POWERS:
        obs[idx] = status_amount(p.get('status'), pid) / 20
        idx += 1
    for i in range(MAX_HAND_SIZE):
        hand = p.get('hand') or []
        if i < len(hand):
            obs[idx:idx + 5] = hand_obs_slot(hand[i], i)
        idx += 5
    obs[idx] = p.get('draw_pile_count', 0) / 20
    obs[idx + 1] = p.get('discard_pile_count', 0) / 20
    obs[idx + 2] = p.get('exhaust_pile_count', 0) / 20
    idx += 6
    for i, e in enumerate(st['battle']['enemies'][:MAX_ENEMIES]):
        base = idx + i * ENEMY_FEATURES
        obs[base] = 1.0 if e.get('hp', 0) > 0 else 0.0
        obs[base + 1] = e['hp'] / max(1, e['max_hp'])
        obs[base + 2] = e.get('block', 0) / 50
        intents = e.get('intents') or []
        for k, it in enumerate(intents[:MAX_INTENTS_PER_MOVE]):
            off = base + [3, 13, 20][k]
            tname = (it.get('type') or '').upper()
            for j, et in enumerate(INTENT_TYPES):
                if et.name == tname or et.name == tname.replace('MULTI', '') and False:
                    obs[off + j] = 1.0
            m = re.search(r'(\d+)(?:x(\d+))?', str(it.get('label') or ''))
            if m:
                obs[off + 6] = int(m.group(1)) / 30
                obs[off + 7] = (int(m.group(2)) if m.group(2) else 1) / 5
        for pid, slot in ((PowerId.VULNERABLE, 0), (PowerId.WEAK, 1),
                          (PowerId.STRENGTH, 2)):
            obs[base + 10 + slot] = status_amount(e.get('status'), pid) / 10
        obs[base + 13:base + 20] = 0  # overflow intent slots: bridge omits them
    # SILENT_EXTRA: enemy poison + player poison
    for i, e in enumerate(st['battle']['enemies'][:MAX_ENEMIES]):
        obs[OBS_SIZE + i] = status_amount(e.get('status'), PowerId.POISON) / 20
    obs[OBS_SIZE + MAX_ENEMIES] = status_amount(p.get('status'), PowerId.POISON) / 20
    return obs


def build_mask(hand, enemies, potions=None):
    """Action mask from can_play flags, alive enemies and belt potions
    (sim masking rules: can_use_in_combat + target type)."""
    mask = np.zeros(ACTION_SPACE, np.float32)
    mask[ACTION_END_TURN] = 1
    alive = [j for j, e in enumerate(enemies) if e.get('hp', 0) > 0]
    for c in hand:
        if not c.get('can_play'):
            continue
        i = c.get('index', 0)
        tt = norm_tt(c.get('target_type'))
        if tt in ('SELF', 'NONE', 'ALLENEMIES', 'ALLALLIES'):
            mask[1 + i] = 1
        elif tt == 'ANYENEMY':
            for j in alive[:MAX_ENEMIES]:
                mask[1 + MAX_HAND_SIZE + i * MAX_ENEMIES + j] = 1
    for p in potions or []:
        if not p.get('can_use_in_combat'):
            continue
        base = POTION_ACTION_START + p.get('slot', 0) * POTION_TARGET_OPTIONS
        tt = norm_tt(p.get('target_type'))
        if tt in ('SELF', 'ANYPLAYER', 'ALLENEMIES'):
            mask[base] = 1
        elif tt == 'ANYENEMY':
            for j in alive[:MAX_ENEMIES]:
                mask[base + 1 + j] = 1
    return mask, alive


def potion_action(slot, target_slot=None):
    base = POTION_ACTION_START + slot * POTION_TARGET_OPTIONS
    return base if target_slot is None else base + 1 + target_slot


def infer_transitions(entries):
    """Yield (obs, action, mask, meta) for usable consecutive combat pairs."""
    out = []
    combats = [e for e in entries if 'battle' in e['state']]
    stats = {}
    for a, b in zip(combats, combats[1:]):
        sa, sb = a['state'], b['state']
        if sa['battle']['turn'] != 'player':
            continue
        ids_a = {e['entity_id'] for e in sa['battle']['enemies']}
        ids_b = {e['entity_id'] for e in sb['battle']['enemies']}
        if not (ids_a & ids_b):
            stats['new_battle'] = stats.get('new_battle', 0) + 1
            continue
        obs = encode_state(sa)
        hand = sa['player']['hand']
        belt = sa['player'].get('potions') or []
        mask, alive = build_mask(hand, sa['battle']['enemies'], belt)
        played = [c for c in hand if c['id'] not in
                  {x['id'] for x in sb['player']['hand']}]
        potion_delta = (len(sa['player']['potions'] or [])
                        - len(sb['player']['potions'] or []))
        hp_a = {e['entity_id']: e['hp'] for e in sa['battle']['enemies']}
        hp_b = {e['entity_id']: e['hp'] for e in sb['battle']['enemies']}
        hurt = [(k, hp_a[k] - hp_b[k]) for k in hp_b
                if k in hp_a and hp_b[k] < hp_a[k]]

        if potion_delta > 0:
            # potion belt diff: find the missing potion's slot
            belt_a = {p.get('slot', i): p for i, p in
                      enumerate(sa['player']['potions'] or [])}
            belt_b = {p.get('slot', i): p['id'] for i, p in
                      enumerate(sb['player']['potions'] or [])}
            slot = next(s for s in belt_a if belt_a.get(s, {}).get('id')
                        != belt_b.get(s))
            pdict = belt_a.get(slot, {})
            tt = norm_tt(pdict.get('target_type'))
            tslot = None
            for j, e in enumerate(sa['battle']['enemies'][:MAX_ENEMIES]):
                if e.get('hp', 0) > 0 and hp_b.get(e['entity_id'], 0) < hp_a.get(e['entity_id'], 0):
                    tslot = j
                    break
            if tt == 'ANYENEMY' and tslot is not None:
                action = potion_action(slot, tslot)
            else:
                action = potion_action(slot)  # self / player-targeted
            if not mask[action]:
                stats['mask_blocked'] = stats.get('mask_blocked', 0) + 1
                continue
            stats['potion'] = stats.get('potion', 0) + 1
        elif len(played) == 1:
            card = played[0]
            i = card.get('index', 0)
            tt = (card.get('target_type') or '').upper()
            if tt in ('SELF', 'NONE', 'ALL_ENEMIES', 'ALL_ALLIES'):
                action = 1 + i
            else:
                # target: enemy that lost hp (largest drop), else first alive
                if hurt:
                    target_id = max(hurt, key=lambda x: x[1])[0]
                    slot_ids = [e['entity_id'] for e in sa['battle']['enemies']]
                    j = slot_ids.index(target_id)
                elif alive:
                    j = alive[0]
                else:
                    continue
                action = 1 + MAX_HAND_SIZE + i * MAX_ENEMIES + j
            if not mask[action]:
                stats['mask_blocked'] = stats.get('mask_blocked', 0) + 1
                continue
            stats['play_card'] = stats.get('play_card', 0) + 1
        elif sa['battle']['turn'] == 'player' and sb['battle']['turn'] == 'enemy':
            action = ACTION_END_TURN
            stats['end_turn'] = stats.get('end_turn', 0) + 1
        else:
            stats['multi_or_ambiguous'] = stats.get('multi_or_ambiguous', 0) + 1
            continue
        out.append((obs, action, mask, dict(seed=a['state'].get('run', {}).get('floor'),
                                            t=a['t'])))
    return out, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recordings', nargs='+', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    entries = []
    for path in args.recordings:
        entries.extend(json.loads(l) for l in open(path, encoding='utf-8'))
    entries.sort(key=lambda e: e['t'])
    pairs, stats = infer_transitions(entries)
    print('inference stats:', stats)
    if pairs:
        obs = np.stack([p[0] for p in pairs])
        act = np.array([p[1] for p in pairs], np.int64)
        masks = np.stack([p[2] for p in pairs])
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, obs=obs, act=act, masks=masks)
        print(f'dataset: {len(pairs)} transitions, obs {obs.shape}, '
              f'actions used: {sorted(set(act.tolist()))}')
        print(f'saved -> {out}')


if __name__ == '__main__':
    main()
