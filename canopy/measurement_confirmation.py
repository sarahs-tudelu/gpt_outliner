"""Explicit acceptance of complete design inputs, separate from source verification."""
import hashlib
import json
import math
from fastapi import HTTPException
from .db import now


def evidence_key(system):
    return hashlib.sha256(json.dumps({k: v for k, v in system.items() if k != 'user_confirmation'}, sort_keys=True).encode()).hexdigest()


def confirmation_blockers(system):
    blockers = []
    if system.get('status') != 'confirmed':
        blockers.append('Physical canopy identity is unresolved.')
    for axis in ('width', 'fascia', 'projection'):
        value = (system.get('dimensions') or {}).get(axis) or {}
        mm = value.get('value_mm')
        if not isinstance(mm, (int, float)) or not math.isfinite(mm) or mm <= 0 or value.get('status') != 'measured':
            blockers.append(f'{axis.capitalize()} needs a complete source measurement.')
        elif not value.get('page') or not value.get('basis'):
            blockers.append(f'{axis.capitalize()} has no source evidence.')
    return blockers


def confirmation_state(system):
    key = evidence_key(system)
    saved = system.get('user_confirmation') or {}
    blockers = confirmation_blockers(system)
    accepted = saved.get('evidence_key') == key and not blockers
    return dict(evidence_key=key, eligible=not blockers, blockers=blockers,
                accepted=accepted, accepted_at=saved.get('at') if accepted else None)


def save_confirmation(ledger, pid, sid, body):
    # One transaction binds the user's decision to the exact displayed evidence.
    with ledger.connection() as db:
        db.execute('BEGIN IMMEDIATE')
        project_row = db.execute('SELECT body FROM projects WHERE id=?', (pid,)).fetchone()
        row = db.execute('SELECT body FROM systems WHERE project=? AND id=?', (pid, sid)).fetchone()
        if not project_row or not row:
            raise HTTPException(404, 'Canopy system not found')
        project, system = json.loads(project_row[0]), json.loads(row[0])
        if project['status'] in ('running', 'indexing') or system.get('run_id') != project.get('run_id'):
            raise HTTPException(409, 'Wait for the current measurements to finish, then reopen the review.')
        review = confirmation_state(system)
        if body.get('evidence_key') != review['evidence_key']:
            raise HTTPException(409, 'The source measurements changed. Reopen the review before confirming.')
        action = body.get('action')
        if action == 'confirm':
            if not review['eligible']:
                raise HTTPException(409, ' '.join(review['blockers']))
            if body.get('acknowledged_issues') is not True:
                raise HTTPException(400, 'Review the source notes and acknowledge them before accepting measurements.')
            system['user_confirmation'] = dict(evidence_key=review['evidence_key'], at=now(),
                                               basis='user_confirmed_design_inputs', acknowledged_issues=True)
        elif action == 'revoke':
            system.pop('user_confirmation', None)
        else:
            raise HTTPException(400, 'Choose confirm or revoke.')
        db.execute('UPDATE systems SET body=? WHERE project=? AND id=?', (json.dumps(system), pid, sid))
        db.execute('INSERT INTO events(project,at,kind,body) VALUES (?,?,?,?)',
                   (pid, now(), 'measurement-review', json.dumps(dict(system_id=sid, action=action, evidence_key=review['evidence_key']))))
    return confirmation_state(system)
