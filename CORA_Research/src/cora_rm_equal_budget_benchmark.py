"""CORA-RM: paired synthetic scheduling benchmark; not vehicle safety testing.
Both verification schedules use the same policy and exactly six scripted calls
per 24-step trace. No models run and no physical clearance is measured.
"""
import argparse
import csv
import random
from pathlib import Path

N, BUDGET = 24, 6
FAMILIES = ('persistent_threat', 'genuine_clearance', 'partial_release',
            'new_threat', 'false_near_observation', 'mixed_risk')
NOISE = {'low': (0.05, 0.05, 0.10), 'medium': (0.12, 0.10, 0.25),
         'high': (0.22, 0.18, 0.45)} # nominal error, verifier error, shared fault probability
METHODS = ('hysteresis_no_verification', 'fixed_budget', 'adaptive_budget')


def generate(rng, family, noise):
    a = rng.randint(5, 9)
    b = a + rng.randint(4, 7)
    c = min(b + 4, N-2)
    if family == 'persistent_threat':
        truth = [2]*N
    elif family == 'genuine_clearance':
        truth = [2]*a + [0]*(N-a)
    elif family == 'partial_release':
        truth = [2]*a + [1]*(N-a)
    elif family == 'new_threat':
        truth = [1]*a + [0]*(b-a) + [2]*(N-b)
    elif family == 'false_near_observation':
        truth = [0]*N
    else:
        truth = [1]*a + [2]*(b-a) + [1]*(c-b) + [0]*(N-c)
    pe, pv, pc = noise
    nominal, verifier = [], []
    # An injected run of misleading nominal observations. Shared faults can
    # corrupt both streams; the second stream is not an oracle.
    for i, t in enumerate(truth):
        forced = None
        if a <= i < b and family == 'persistent_threat':
            forced = 0
        elif a <= i < b and family == 'false_near_observation':
            forced = 2
        elif a <= i < a+2 and family == 'mixed_risk':
            forced = None # dropout below
        dropout = family == 'mixed_risk' and a <= i < a+2
        x = (None if dropout else forced if forced is not None else
             rng.choice([v for v in (None,0,1,2) if v != t]) if rng.random()<pe else t)
        y = (rng.choice([v for v in (None,0,1,2) if v != t])
             if rng.random()<pv else t)
        if x != t and rng.random()<pc:
            y = x
        nominal.append(x); verifier.append(y)
    return truth, nominal, verifier


def simulate(method, nominal, verifier, phase):
    held = 0
    lower_level = None
    streak = 0
    confirmed_at = None
    remaining = BUDGET
    out = []
    for i, x in enumerate(nominal):
        request = 2 if x is None else x
        release = request < held
        # The adaptive scheduler uses only current nominal observations and
        # prior controller state. It never sees a verification before a call.
        if method == 'fixed_budget':
            call = i % (N//BUDGET) == phase
        elif method == 'adaptive_budget':
            useful = release and (lower_level == request and streak >= 1)
            call = remaining > 0 and (useful or N-i == remaining)
        else:
            call = False
        if call:
            remaining -= 1
        y = verifier[i] if call else None
        # Both schedules use identical decision rules. Fresh restrictive
        # evidence can escalate immediately, but never authorizes a release alone.
        if call and y is not None:
            request = max(request, y)
        if request >= held:
            held = request
            lower_level, streak, confirmed_at = None, 0, None
        else:
            if lower_level != request:
                lower_level, streak, confirmed_at = request, 0, None
            streak += 1
            if call:
                if y is None:
                    confirmed_at = None
                elif y == request:
                    confirmed_at = i
                else:
                    confirmed_at = None
            verified = confirmed_at is not None and i-confirmed_at <= 2
            if streak >= 2 and (method == 'hysteresis_no_verification' or verified):
                held = request
                lower_level, streak, confirmed_at = None, 0, None
        out.append((held, int(call)))
    if method != 'hysteresis_no_verification':
        assert remaining == 0 and sum(c for _,c in out) == BUDGET
    return out


def main(folder, seed, trials):
    folder.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    summary, details = [], []
    print('CORA-RM | PAIRED SYNTHETIC EQUAL-CALL BENCHMARK')
    print(f'Seed: {seed} | Trials per family/noise: {trials} | Steps: {N} | Calls per scheduled trace: {BUDGET}')
    for name, params in NOISE.items():
        total = {m:[0,0,0,0] for m in METHODS}
        for family in FAMILIES:
            for trial in range(trials):
                truth, nominal, verifier = generate(rng, family, params)
                for method in METHODS:
                    result = simulate(method, nominal, verifier, trial%4)
                    counts = [N, sum(d<t for (d,_),t in zip(result,truth)),
                              sum(d>t for (d,_),t in zip(result,truth)), sum(c for _,c in result)]
                    details.append([name,family,trial,method,*counts])
                    total[method] = [a+b for a,b in zip(total[method],counts)]
        print('\nNOISE:',name)
        for method, (n,u,o,calls) in total.items():
            summary.append([name,method,n,u,o,calls,100*u/n,100*o/n])
            print(f'{method:28s} | Under: {u:5d} ({100*u/n:5.2f}%) | Over: {o:5d} ({100*o/n:5.2f}%) | Calls: {calls}')
        assert total['fixed_budget'][3] == total['adaptive_budget'][3] == len(FAMILIES)*trials*BUDGET
    for filename, header, rows in [
        ('equal_budget_summary.csv',['noise','method','samples','under','over','scripted_calls','under_pct','over_pct'],summary),
        ('equal_budget_trials.csv',['noise','family','trial','method','samples','under','over','scripted_calls'],details)]:
        with (folder/filename).open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(header); w.writerows(rows)
    print('\nNo real AI inference or vehicle actuation. Equal scripted call counts, not measured equal wall time.')
    print('SAVED:',folder.resolve())

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=20261205)
    parser.add_argument('--trials',type=int,default=100)
    parser.add_argument('--output',type=Path,default=Path('CORA_Research/perception_audit/equal_budget_tests'))
    args=parser.parse_args()
    if args.trials<1: parser.error('--trials must be positive')
    main(args.output,args.seed,args.trials)
