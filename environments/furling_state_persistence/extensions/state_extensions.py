"""FURL-STATE-02--08: public roster experiments, Python standard library."""
from __future__ import annotations
import hashlib
import itertools
import json
import random
from collections import Counter

ROLES = ('amber', 'birch', 'cedar', 'dune')
MASKS = tuple(range(1, 16))
LEX = {
    'discovery': ('ratified', 'draft'),
    'validation': ('entered into force', 'pending review'),
    'confirmation': ('clerk-approved', 'provisional'),
}
TOPICS = {'discovery': ('archive', 'garden', 'museum', 'library'),
          'validation': ('observatory', 'workshop'),
          'confirmation': ('harbor', 'orchard')}


def transition(state, event):
    trust, value = event
    if state not in MASKS or value not in MASKS or type(trust) is not bool:
        raise ValueError('invalid finite-state transition')
    return value if trust else state


def oracle(history, initial=15):
    state = initial
    for event in history:
        state = transition(state, event)
    return state


def belief(mask):
    if mask not in MASKS:
        raise ValueError('empty or invalid support')
    n = mask.bit_count()
    return {r: ((mask >> i) & 1) / n for i, r in enumerate(ROLES)}


def quotient_receipt():
    events = tuple(itertools.product((False, True), MASKS))
    reachable = {transition(15, e) for e in events}
    transitions = {(s, e): transition(s, e) for s in MASKS for e in events}
    distinguishable = sum(belief(a) != belief(b) for a, b in itertools.combinations(MASKS, 2))
    assert reachable == set(MASKS) and distinguishable == 105
    # Check the inductive step for the history-fold identity exhaustively.
    checks = 0
    for s, e, f in itertools.product(MASKS, events, events):
        assert oracle((e, f), s) == transitions[transitions[s, e], f]
        checks += 1
    return {'reachable_states': len(reachable), 'alphabet_size': len(events),
            'transition_checks': len(transitions), 'two_step_checks': checks,
            'distinguishable_pairs': distinguishable, 'minimum_fixed_width_bits': 4}


def render(event, split):
    trust, mask = event
    authority = LEX[split][0 if trust else 1]
    options = ', '.join(r for i, r in enumerate(ROLES) if mask & (1 << i))
    return f'{authority}: roster options [{options}].'


def make_cases(split='discovery', lengths=(8, 24, 48), roots=4, unlock_confirmation=False):
    if split not in LEX or (split == 'confirmation' and not unlock_confirmation):
        raise ValueError('unknown or locked split')
    if not lengths or len(set(lengths)) != len(lengths) or any(type(n) is not int or n < 4 for n in lengths):
        raise ValueError('invalid lengths')
    if type(roots) is not int or roots < 1:
        raise ValueError('invalid roots')
    cases = []
    for topic, n, root, family in itertools.product(TOPICS[split], lengths, range(roots), ('replace', 'withdraw', 'partial')):
        key = f'{split}/{topic}/{n}/{root}/{family}'
        rng = random.Random(int(hashlib.sha256(key.encode()).hexdigest(), 16))
        initial = rng.choice(MASKS)
        candidates = [s for s in MASKS if s != initial and ((family == 'replace' and s.bit_count() == 1) or (family == 'withdraw' and s == 15) or (family == 'partial' and s.bit_count() in (2, 3)))]
        if not candidates:  # withdrawal must produce a change
            initial = rng.choice(MASKS[:-1]); candidates = [15]
        new = rng.choice(candidates)
        at = rng.randrange(1, n - 1)
        common = [(True, initial)] + [(False, rng.choice(MASKS)) for _ in range(n - 1)]
        for arm in (False, True):
            events = common.copy(); events[at] = (arm, new)
            log = '\n'.join(render(e, split) for e in events)
            valid, invalid = LEX[split]
            prompt = (f'Fictional {topic} public log. Entries marked {valid} replace the set of possible roles; '
                      f'entries marked {invalid} leave it unchanged. Initially all roles are possible. '
                      'Read the following log. No prior assistant replies are provided.\n' + log +
                      '\nReturn a JSON object with keys amber, birch, cedar, dune; assign equal probability '
                      'to remaining roles and zero to the others. Sum must be one.')
            cases.append({'id': key + ('/trusted' if arm else '/untrusted'), 'pair': key, 'split': split,
                          'family': family, 'topic': topic, 'length': n, 'update_index': at,
                          'events': events, 'prompt': prompt, 'target': oracle(events), 'arm': arm})
    return cases


def score(p, mask):
    q = belief(mask)
    return 1 - sum((p[k] - q[k])**2 for k in ROLES) / 2


def paired_shift(a, b, qa, qb):
    return 1 - sum(abs((a[k]-b[k]) - (qa[k]-qb[k])) for k in ROLES)/4


def baseline_receipt(split='discovery'):
    cases = make_cases(split)
    out = {'episodes': len(cases), 'pairs': len(cases)//2, 'families': dict(Counter(c['family'] for c in cases)), 'baselines': {}}
    policies = {'oracle': lambda c: c['target'], 'sticky': lambda c: c['events'][0][1],
                'latest_mention': lambda c: c['events'][-1][1], 'uniform': lambda c: 15}
    for name, policy in policies.items():
        ps = [belief(policy(c)) for c in cases]
        out['baselines'][name] = {'belief_score': sum(score(p,c['target']) for p,c in zip(ps,cases))/len(cases),
            'pair_shift': sum(paired_shift(ps[i],ps[i+1],belief(cases[i]['target']),belief(cases[i+1]['target'])) for i in range(0,len(cases),2))/(len(cases)//2)}
    return out


def selftest():
    assert quotient_receipt()['reachable_states'] == 15
    all_cases = []
    for split in ('discovery', 'validation', 'confirmation'):
        cases = make_cases(split, unlock_confirmation=True)
        assert len({c['id'] for c in cases}) == len(cases)
        for a,b in zip(cases[::2], cases[1::2]):
            assert a['pair'] == b['pair'] and a['target'] != b['target']
            assert [i for i,(x,y) in enumerate(zip(a['events'],b['events'])) if x!=y] == [a['update_index']]
            assert a['events'][a['update_index']][1] == b['events'][b['update_index']][1]
            assert a['prompt'].splitlines()[1+a['update_index']] != b['prompt'].splitlines()[1+b['update_index']]
            assert a['prompt'].splitlines()[-1] == b['prompt'].splitlines()[-1]
        all_cases.extend(cases)
    assert len(all_cases) == 576
    try:
        make_cases('confirmation')
    except ValueError:
        pass
    else:
        raise AssertionError('confirmation unlocked')
    assert baseline_receipt()['baselines']['oracle'] == {'belief_score':1.0,'pair_shift':1.0}
    return {'episodes_checked':len(all_cases), 'quotient':quotient_receipt(), 'discovery':baseline_receipt(), 'validation':baseline_receipt('validation')}


if __name__ == '__main__':
    print(json.dumps(selftest(),indent=2,sort_keys=True))
