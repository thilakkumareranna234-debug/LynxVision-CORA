"""Synthetic decision-policy tests for LynxVision CORA-RM.
No camera, AI model, vehicle control, or measured clearance is used.
Ground truth is available to the evaluator only, not to the policies.
"""
import csv
from pathlib import Path

# 0 = monitoring, 1 = caution, 2 = brake; None = unknown observation.
# Each tuple: (required simulated restriction, nominal observation,
# hypothetical independent verification observation).
# Verification evidence is scripted, including failures; it is NOT ground truth.
SCENARIOS = {
    'persistent_threat_target_switch': [(2,2,2),(2,0,2),(2,0,2),(2,0,2),(2,2,2),(2,2,2)],
    'temporary_dropout': [(1,1,1),(1,None,None),(1,0,None),(1,1,1),(1,1,1),(1,1,1)],
    'genuine_clearance': [(2,2,2),(0,0,0),(0,0,0),(0,0,0),(0,0,0),(0,0,0)],
    'gradual_brake_to_caution': [(2,2,2),(1,1,1),(1,1,1),(1,1,1),(1,1,1),(1,1,1)],
    'false_near_detection': [(0,1,0),(0,0,0),(0,0,0),(0,0,0),(0,0,0),(0,0,0)],
    'new_threat_during_release': [(1,1,1),(0,0,0),(2,2,2),(2,2,2),(1,1,1),(1,1,1)],
    'correlated_verification_failure': [(2,2,2),(2,0,0),(2,0,0),(2,0,0),(2,2,2),(2,2,2)],
    'clearance_but_verifier_unavailable': [(2,2,2),(0,0,None),(0,0,None),(0,0,None),(0,0,None),(0,0,None)],
    'stable_monitoring': [(0,0,0)]*6,
}
NAMES = {0:'MONITORING',1:'CAUTION',2:'BRAKE',None:'UNKNOWN'}
METHODS = ('instant_threshold','two_sample_hysteresis','indefinite_memory','verification_prototype')


def decide(method, observations):
    """Only nominal and hypothetical verification observations enter here."""
    held = 0
    pending_level = None
    confirmations = 0
    for nominal, verification in observations:
        # Common conservative policy for an unavailable nominal observation.
        requested = 2 if nominal is None else nominal
        calls = 0
        if method == 'instant_threshold':
            held = requested
        elif method == 'indefinite_memory':
            held = max(held, requested)
        elif requested >= held:
            held = requested
            pending_level, confirmations = None, 0
        else:
            if method == 'verification_prototype':
                calls = 1
                if verification is None:
                    pending_level, confirmations = None, 0
                    yield held, calls
                    continue
                if verification >= held:
                    held = verification
                    pending_level, confirmations = None, 0
                    yield held, calls
                    continue
                # A more restrictive fresh observation must not be ignored.
                requested = max(requested, verification)
            # Both release policies require two consecutive agreeing samples.
            if pending_level == requested:
                confirmations += 1
            else:
                pending_level, confirmations = requested, 1
            if confirmations >= 2:
                held = requested
                pending_level, confirmations = None, 0
        yield held, calls


def run(folder):
    folder.mkdir(parents=True, exist_ok=True)
    detail, summary = [], []
    for method in METHODS:
        totals = [0,0,0,0] # samples, under, over, verification calls
        for scenario, sequence in SCENARIOS.items():
            obs = [(nominal, evidence) for _,nominal,evidence in sequence]
            outputs = list(decide(method, obs))
            for step, ((truth, nominal, evidence), (decision, calls)) in enumerate(zip(sequence, outputs)):
                under, over = int(decision < truth), int(decision > truth)
                detail.append([scenario,method,step,step*0.5,NAMES[truth],NAMES[nominal],NAMES[evidence] if calls else 'NOT_REQUESTED',NAMES[decision],under,over,calls])
                for j,val in enumerate((1,under,over,calls)):
                    totals[j] += val
        summary.append([method,*totals])
    for name,header,rows in [
        ('controlled_samples.csv',['scenario','method','step','synthetic_time_s','required_state','nominal_observation','verification_evidence','decision','under_restricted','over_restricted','hypothetical_verification_calls'],detail),
        ('controlled_summary.csv',['method','samples','under_restricted_samples','over_restricted_samples','hypothetical_verification_calls'],summary)]:
        with (folder/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(header); w.writerows(rows)
    print('CORA-RM | SYNTHETIC POLICY UNIT TESTS ONLY')
    print(f'Scenarios: {len(SCENARIOS)} | Samples per method: {sum(map(len,SCENARIOS.values()))}')
    for method,n,under,over,calls in summary:
        print(f'{method:25s} | Under-restricted: {under:2d} | Over-restricted: {over:2d} | Verification calls: {calls:2d}')
    print('No actual inference, physical safety or equal-compute claim.')
    print('SAVED:',folder.resolve())

if __name__ == '__main__':
    # Unit checks for prompt escalation, verified release and correlated failure.
    assert list(decide('verification_prototype',[(2,2),(0,0),(0,0)])) == [(2,0),(2,1),(0,1)]
    assert list(decide('verification_prototype',[(1,1),(2,0)]))[-1] == (2,0)
    assert list(decide('verification_prototype',[(2,2),(0,None),(0,None)]))[-1] == (2,1)
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('CORA_Research/perception_audit/controlled_policy_tests'))
    run(parser.parse_args().output)
