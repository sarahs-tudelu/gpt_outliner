"""Checks for scaled calibration and shared drawing spans."""
from collections import defaultdict
import re


CALIBRATION_QUALIFIER = re.compile(
    r'\b(?:APPROX(?:IMATE(?:LY)?)?|VARIES|N\s*\.?\s*T\s*\.?\s*S|NOT\s+TO\s+SCALE)\b|±|\+\s*/\s*-',
    re.I,
)
TYPICAL = re.compile(r'\bTYP(?:ICAL)?\b', re.I)
QUANTITY = re.compile(r'\b(?:QTY|QUANTITY)\.?\s*[:=]?\s*(\d+)\b', re.I)


def citation_key(citation):
    box = (citation or {}).get('box') or {}
    if not citation or not citation.get('page') or not citation.get('text') or not box:
        return None
    return citation['page'], citation['text'], *(box.get(k) for k in ('x0', 'y0', 'x1', 'y1'))


def shared_span_warnings(systems):
    """Index advisory warnings by system and measurement without changing saved evidence."""
    groups = defaultdict(list)
    for system in systems:
        for index, measurement in enumerate(system.get('measurements', [])):
            citation = citation_key(measurement.get('citation'))
            start, end = measurement.get('start'), measurement.get('end')
            if measurement.get('method') != 'scaled' or not (citation and start and end):
                continue
            span = tuple(sorted(((start['x'], start['y']), (end['x'], end['y']))))
            groups[(citation, span)].append((system['id'], index, measurement.get('shared_scope')))

    warnings = defaultdict(dict)
    for group in groups.values():
        count = len({system_id for system_id, _, _ in group})
        if count < 2:
            continue
        scopes = {citation_key(scope) for _, _, scope in group}
        if len(scopes) == 1 and None not in scopes:
            text = next(iter(scopes))[1]
            quantity = QUANTITY.search(text)
            if TYPICAL.search(text) or (quantity and int(quantity.group(1)) >= count):
                continue
        warning = dict(code='shared_scaled_span', system_count=count,
                       message='Identical scaled endpoints and citation are shared across multiple systems without a verified common typical or quantity note.')
        for system_id, index, _ in group:
            warnings[system_id][index] = warning
    return warnings


def measurements_with_warnings(system, warnings):
    related = warnings.get(system['id'], {})
    return [dict(m, warnings=[*(m.get('warnings') or []), related[i]]) if i in related else m
            for i, m in enumerate(system.get('measurements', []))]