"""Shelf labels, expected stock and the audit report. No ROS imports.

Every rack bay has two shelf levels, and every label is a QR code that
holds a SKU string. `EXPECTED` is what the warehouse system believes is on
each shelf; `DISCREPANCIES` is what is physically there when it differs
(wrong item, or the label is missing). The audit robot has to find them.
"""
import os
import random

from my_localization import warehouse as wh

LEVEL_Z = (0.95, 1.30)               # height of the label on each level (m)
LABEL_SIZE = 0.22                    # side of the square QR label (m)
LABEL_THICKNESS = 0.004
FACE_NORMAL = {'S': (0.0, -1.0), 'N': (0.0, 1.0)}   # pointing into the aisle


def all_slots():
    """Pick-slot names in a fixed order: R0-S1 .. R2-N4."""
    return [f'R{r}-{f}{b}' for r in range(len(wh.RACKS))
            for f in 'SN' for b in range(1, len(wh.BAY_X) + 1)]


def label_key(slot, level):
    return f'{slot}-L{level + 1}'


def all_keys():
    return [label_key(s, lv) for s in all_slots()
            for lv in range(len(LEVEL_Z))]


EXPECTED = {k: f'SKU-{1000 + 7 * i}' for i, k in enumerate(all_keys())}

# physical truth where it differs from EXPECTED (None = no label on shelf)
DISCREPANCIES = {
    'R0-N2-L1': 'SKU-4711',
    'R1-S3-L2': 'SKU-0815',
    'R2-N4-L1': 'SKU-2468',
    'R1-N1-L2': None,
    'R0-S4-L2': None,
    'R2-S2-L1': None,
}

# Short audit: one stop per aisle position, includes every discrepancy
QUICK_SLOTS = ['R0-S4', 'R0-N2', 'R1-N1', 'R1-S3', 'R2-S2', 'R2-N4']


def scenario(seed):
    """A random layout: 3 wrong items and 3 missing labels, 6 pick slots."""
    rng = random.Random(seed)
    slots = rng.sample(all_slots(), 6)
    wrong = {s: f'SKU-{rng.randrange(5000, 9999)}' for s in slots[:3]}
    changes = {label_key(s, rng.randrange(len(LEVEL_Z))): wrong.get(s)
               for s in slots}
    return changes, slots


# set by the benchmark; without it the layout above is used
if os.environ.get('AUDIT_SEED'):
    DISCREPANCIES, QUICK_SLOTS = scenario(int(os.environ['AUDIT_SEED']))


def actual_sku(key):
    """SKU physically on the shelf, or None when the label is missing."""
    return DISCREPANCIES.get(key, EXPECTED[key])


def slot_parts(slot):
    """('R1-N3') -> (rack 1, face 'N', bay index 2)."""
    rack, rest = slot.split('-')
    return int(rack[1:]), rest[0], int(rest[1:]) - 1


def label_pose(slot, level):
    """((x, y, z), (nx, ny)) of a label: its centre and outward normal."""
    r, face, b = slot_parts(slot)
    xmin, xmax, ymin, ymax = wh.RACKS[r]
    n = FACE_NORMAL[face]
    y = (ymin if face == 'S' else ymax) + n[1] * LABEL_THICKNESS
    return (wh.BAY_X[b], y, LEVEL_Z[level]), n


def stop_node(slot):
    """Aisle node the robot parks at to scan a slot."""
    return wh.node_of(slot)


def group_by_stop(slots):
    """{node: [slots]} (two racks can share one aisle stop)."""
    stops = {}
    for s in slots:
        stops.setdefault(stop_node(s), []).append(s)
    return stops


def classify(key, read):
    """Audit verdict for one label given what the camera read (or None)."""
    if read is None:
        return 'NO_LABEL'
    return 'OK' if read == EXPECTED[key] else 'WRONG_ITEM'


def truth_verdict(key):
    return classify(key, actual_sku(key))


def build_report(reads):
    """Summarise an audit. `reads` maps label key -> SKU read (or None)."""
    rows = []
    for key, read in reads.items():
        verdict = classify(key, read)
        truth = truth_verdict(key)
        rows.append({'label': key, 'expected': EXPECTED[key],
                     'read': read or '', 'verdict': verdict,
                     'truth': truth, 'correct': verdict == truth})
    n = len(rows)
    present = [r for r in rows if r['truth'] != 'NO_LABEL']
    found_ok = [r for r in present if r['read'] == actual_sku(r['label'])]
    problems = [r for r in rows if r['truth'] != 'OK']
    caught = [r for r in problems if r['correct']]
    return {
        'rows': rows,
        'scanned': n,
        'verdicts_correct': sum(r['correct'] for r in rows),
        'labels_present': len(present),
        'labels_read_correctly': len(found_ok),
        'discrepancies_in_scope': len(problems),
        'discrepancies_found': len(caught),
        'false_alarms': sum(1 for r in rows
                            if r['truth'] == 'OK' and r['verdict'] != 'OK'),
    }
