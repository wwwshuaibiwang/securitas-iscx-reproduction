"""Transfer validated first-packet position edits to a new policy's actions."""

import json

import numpy as np


def load_position_rules(path):
    selection = json.loads(path.read_text(encoding='utf-8'))
    edges = np.asarray(selection['edges'], dtype=np.int64)
    if edges.ndim != 1 or not np.all(np.diff(edges) > 0):
        raise ValueError('First-packet thresholds must be strictly increasing')
    order = selection['template_order']
    templates = selection['templates']

    def bank(method):
        indices = selection['chosen'][method]['policy']
        actions = np.asarray([templates[order[index]] for index in indices])
        if (actions.shape != (len(edges) + 1, 204) or actions.dtype.kind not in 'iu'
                or np.any(actions < 0) or np.any(actions > 11)):
            raise ValueError(f'Invalid action templates for {method}')
        return actions

    parent = bank('parent_size_router')
    selected = bank('position_windows')
    changed = selected != parent
    if not changed.any():
        raise ValueError('Position selection has no edits to transfer')
    return edges, changed, selected


def apply_position_rules(actions, first_packet_bytes, rules):
    edges, changed, selected = rules
    groups = np.searchsorted(edges, first_packet_bytes, side='right')
    return np.where(changed[groups], selected[groups], actions)
