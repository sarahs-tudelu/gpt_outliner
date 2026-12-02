"""Source-grounded completion of existing physical systems, with atomic per-system commits."""
import asyncio
from copy import deepcopy
import json
from uuid import uuid4

from .agents import Agents, safe_error
from .config import settings
from .db import now
from .measurement_confirmation import confirmation_blockers, evidence_key
from .schemas import FeatureCompletion
from .takeoff import systems_from
from .takeoff import run_completion as run_takeoff


def completion_candidate(original, result, pages):
    """Only independently checked dimensions and explicitly resolved conflicts become drawable."""
    result = deepcopy(result)
    canopy = result['canopy']
    checked = systems_from(dict(canopies=[canopy]), pages, (settings.takeoff_review_model or settings.takeoff_model))[0]
    blockers = list(checked['issues']) + list(result['remaining_blockers'])
    if result['system_id'] != original['id']:
        blockers.append('The model returned a different physical system ID.')
    if not result['identity_confirmed'] or not result['identity_basis'].strip():
        blockers.append('Physical canopy identity remains unresolved.')
    if canopy['product'] != original.get('product', 'canopy'):
        blockers.append('The product identity changed and requires source review.')
    original_pages = {v['page'] for v in original.get('occurrences', [])}
    views = canopy['views']
    if not any(v['page'] in original_pages for v in views):
        blockers.append('The proposed canopy has no view linked to its saved identity.')
    for view in views:
        box = view['box']
        if view['page'] not in pages or box['x0'] >= box['x1'] or box['y0'] >= box['y1']:
            blockers.append('A canopy view has invalid source bounds.')
    if not any(v['kind'] == 'elevation' for v in views):
        blockers.append('An elevation is required to confirm the canopy face.')
    for axis in ('width', 'projection', 'fascia'):
        dim = canopy[axis]
        if dim and dim['method'] == 'levels':
            blockers.append(f'{axis.capitalize()} cannot be inferred from mounting levels.')
        if dim and not dim['basis'].strip():
            blockers.append(f'{axis.capitalize()} has no measurement basis.')
    findings = {}
    for finding in result['issue_resolutions']:
        if finding['index'] in findings:
            blockers.append('Conflicting decisions were returned for a source issue.')
        findings[finding['index']] = finding
    for index, issue in enumerate(original.get('issues', [])):
        finding = findings.get(index)
        if not finding or finding['disposition'] == 'unresolved':
            blockers.append(issue)
        elif not finding['reason'].strip() or not finding['pages'] or any(p not in pages for p in finding['pages']):
            blockers.append(f'Source support is missing for review note: {issue}')
    # Preserve the ledger identity and detailed outlines; new citations do not
    # replace precise source geometry with the conversation adapter's boxes.
    candidate = deepcopy(original)
    for field in ('canopy_type', 'tag', 'mounting', 'support', 'post_count', 'posts'):
        candidate[field] = checked.get(field)
    candidate['dimensions'] = checked['dimensions']
    candidate['measurements'] = original.get('measurements', []) + checked['measurements']
    segment_depths = [m['value_mm'] for m in original.get('measurements', []) if m.get('kind') == 'projection'
                      and m.get('axis_role') == 'segment' and m.get('status') == 'measured' and m.get('value_mm')]
    if segment_depths and max(segment_depths) > min(segment_depths)*1.025:
        candidate['dimensions']['projection'] = None
        blockers.append('Variable projection: the identified footprint needs segment drawings, not a single rectangular projection.')
    existing = {(o['page'], o['kind'], json.dumps(o.get('bounds'), sort_keys=True)) for o in candidate.get('occurrences', [])}
    for occurrence in checked['occurrences']:
        signature = (occurrence['page'], occurrence['kind'], json.dumps(occurrence.get('bounds'), sort_keys=True))
        if signature not in existing:
            occurrence['observation_id'] = f"{original['id']}:completion-v{len(candidate.get('occurrences', []))+1}"
            candidate.setdefault('occurrences', []).append(occurrence)
            existing.add(signature)
    # A null or rejected replacement is not evidence that the saved value was
    # false. Retain it for inspection, while the blocker prevents confirmation.
    for axis, previous in original.get('dimensions', {}).items():
        proposed = candidate['dimensions'].get(axis)
        if previous and previous.get('status') == 'measured' and (not proposed or proposed.get('status') != 'measured'):
            candidate['dimensions'][axis] = previous
    candidate['status'] = 'confirmed' if result['identity_confirmed'] else original.get('status', 'unresolved')
    blockers.extend(confirmation_blockers(candidate))
    candidate['issues'] = list(dict.fromkeys(blockers))
    candidate['review_status'] = 'needs_review' if candidate['issues'] else 'ready'
    candidate.pop('user_confirmation', None)
    candidate['feature_review'] = dict(status='confirmed' if not candidate['issues'] else 'needs_review',
        model=(settings.takeoff_review_model or settings.takeoff_model), effort=settings.takeoff_review_effort, at=now(),
        prior_issues=original.get('issues', []), findings=result['issue_resolutions'],
        identity_basis=result['identity_basis'], source_features=canopy, blockers=candidate['issues'])
    return candidate


def commit_candidate(db, pid, original, candidate):
    with db.connection() as connection:
        connection.execute('BEGIN IMMEDIATE')
        row = connection.execute('SELECT body FROM systems WHERE project=? AND id=?', (pid, original['id'])).fetchone()
        project = connection.execute('SELECT body FROM projects WHERE id=?', (pid,)).fetchone()
        current = json.loads(row[0]) if row else None
        if not current or evidence_key(current) != evidence_key(original) or not project or json.loads(project[0]).get('run_id') != original.get('run_id'):
            return False
        connection.execute('UPDATE systems SET body=? WHERE project=? AND id=?', (json.dumps(candidate), pid, original['id']))
        connection.execute('INSERT INTO events(project,at,kind,body) VALUES (?,?,?,?)', (pid, now(), 'feature_completion',
            json.dumps(dict(system_id=original['id'], message=f"{original['id']}: {candidate['review_status']}", status=candidate['review_status']))))
    return True


class FeatureCompleter:
    def __init__(self, ledger, pid, target='', agents=None):
        self.db, self.pid, self.target = ledger, pid, target
        self.project = ledger.project(pid)
        self.agents = agents or Agents(ledger, pid)

    async def run(self):
        project = self.project
        systems = [s for s in self.db.rows('systems', self.pid) if s.get('run_id') == project.get('run_id')]
        selected = [s for s in systems if (not self.target or self.target.casefold() in (s['id'].casefold(), s['name'].casefold()))
                    and (s.get('review_status') != 'ready' or confirmation_blockers(s))]
        review_id = uuid4().hex
        self.db.update(self.pid, status='running', stage=f'Checking source features for {len(selected)} identified canopies',
                       feature_completion=dict(id=review_id, status='running', systems=[s['id'] for s in selected]))
        try:
            if selected:
                folder = self.db.root / self.pid
                folder.mkdir(parents=True, exist_ok=True)
                (folder/f'feature-review-{review_id}.json').write_text(json.dumps(dict(project=project, systems=systems)), encoding='utf-8')
                pages = self.db.rows('pages', self.pid)
                page_map = {p['number']: p for p in pages}
                originals = {s['id']: s for s in selected}

                def validate(result):
                    problems = []
                    seen = set()
                    for item in result.systems:
                        if item.system_id not in originals or item.system_id in seen:
                            problems.append(f'Unexpected or duplicate system ID: {item.system_id}')
                            continue
                        seen.add(item.system_id)
                        candidate = completion_candidate(originals[item.system_id], item.model_dump(), page_map)
                        # Unresolved source evidence is a valid outcome; retry
                        # only a claimed confirmation that failed local checks.
                        if not item.remaining_blockers and candidate['issues']:
                            problems.append(dict(system_id=item.system_id, issues=candidate['issues']))
                    problems.extend(f'Missing system ID: {sid}' for sid in originals.keys()-seen)
                    return problems

                fields = ('id', 'name', 'product', 'location', 'status', 'canopy_type', 'dimensions', 'occurrences', 'issues', 'tag', 'support', 'match_basis')
                result = await run_takeoff(self.agents, self.db, self.pid, folder/'source.pdf', pages, project.get('digest'),
                    schema=FeatureCompletion, role='feature_completion', validate=validate,
                    context=dict(saved_systems=[dict({k: s.get(k) for k in fields},
                        projection_segments=[m for m in s.get('measurements', []) if m.get('kind') == 'projection' and m.get('axis_role') == 'segment']) for s in selected]))
                seen = set()
                for item in result.systems:
                    if item.system_id not in originals or item.system_id in seen:
                        raise ValueError('Unexpected or duplicate system identity')
                    seen.add(item.system_id)
                if seen != originals.keys():
                    raise ValueError('The model omitted an identified system')
                for item in result.systems:
                    original = originals[item.system_id]
                    candidate = completion_candidate(original, item.model_dump(), page_map)
                    if not commit_candidate(self.db, self.pid, original, candidate):
                        raise ValueError('Saved evidence changed during completion; retry against current evidence')
            current = [s for s in self.db.rows('systems', self.pid) if s.get('run_id') == project.get('run_id')]
            ready = sum(s.get('review_status') == 'ready' and not confirmation_blockers(s) for s in current)
            status = 'complete' if ready == len(current) and project.get('status') not in ('failed', 'interrupted', 'cancelled') else 'partial'
            self.db.update(self.pid, status=status, stage=f'{ready} of {len(current)} canopies confirmed for drawings',
                feature_completion=dict(id=review_id, status='completed', confirmed=ready, total=len(current), at=now()))
        except asyncio.CancelledError:
            self.db.update(self.pid, status='cancelled', stage='Automatic measurement completion stopped; saved evidence retained',
                feature_completion=dict(id=review_id, status='cancelled', at=now()))
            raise
        except Exception as exc:
            error = safe_error(exc)
            self.db.update(self.pid, status='partial', stage='Automatic measurement completion needs a retry',
                feature_completion=dict(id=review_id, status='failed', error=error, at=now()))
            self.db.event(self.pid, 'error', dict(message=f'Feature completion failed: {error}'))
        finally:
            await self.agents.close()
