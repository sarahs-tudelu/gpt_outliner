"""Adapt the Atlas ledger to Tudelu's durable drawing/history contract."""
import hashlib
import json
from .measurement_confirmation import confirmation_state
from .scaled_evidence import measurements_with_warnings, shared_span_warnings


def canopy_record(system, pid, span_warnings=None):
    dimensions = {}
    for axis, value in system.get('dimensions', {}).items():
        if not value:
            dimensions[axis] = None
            continue
        # Conversation-mode printed and schedule values carry a cited text location instead of measured endpoints.
        drawn = bool(value.get('start') and value.get('end'))
        dimensions[axis] = dict(
            feet=value['value_ft'], inches=value['value_mm']/25.4, mm=value['value_mm'],
            is_estimate=False, source='plan_measured' if axis == 'projection' and drawn else value['method'],
            page_number=value['page'], sheet_code=value['sheet_code'], evidence=value['basis'],
            line=dict(start=value['start'], end=value['end'], x1=value['start']['x'], y1=value['start']['y'],
                      x2=value['end']['x'], y2=value['end']['y'], coordinate_space='normalized',
                      page_number=value['page'], page_number_domain='source_pdf',
                      source='plan_projection' if axis == 'projection' else 'source_measurement') if drawn else None,
            citation=value.get('citation'), scale=value.get('scale'), method=value['method'])
    verified = system.get('review_status') == 'ready'
    confirmation = confirmation_state(system)
    accepted = confirmation['accepted']
    key = hashlib.sha256(json.dumps(system, sort_keys=True).encode()).hexdigest()
    return dict(id=system['id'], name=system['id'], description=system['name'],
                extraction_id=pid, provider='canopy-atlas', product=system.get('product', 'canopy'), canopy_type=system['canopy_type'],
                scope=system.get('scope', 'unknown'),
                post_count=system.get('post_count'), posts=system.get('posts'),
                location=system['location'], orientation=system['orientation'], dimensions=dimensions,
                page_number=next((o['page'] for o in system.get('occurrences', []) if o['kind']=='elevation'),
                                 next((o['page'] for o in system.get('outlines', [])), None)),
                completed=verified or accepted, render_ready=verified or accepted,
                measurement_review=confirmation,
                feature_review={k: v for k, v in system.get('feature_review', {}).items() if k != 'source_features'},
                audit_review=dict(status='verified' if verified else 'user_confirmed' if accepted else 'needs_review', evidence_key=key),
                issues=system.get('issues', []), occurrences=system.get('occurrences', []),
                outlines=system.get('outlines', []), measurements=measurements_with_warnings(system, span_warnings or {}),
                aliases=system.get('aliases', []))


def snapshot(db, pid):
    project = db.project(pid)
    if not project:
        return None
    found = [s for s in db.rows('systems', pid) if s.get('run_id')==project.get('run_id')]
    # A canopy project receives canopies and a pergola project pergolas, so a trellis never becomes a canopy drawing.
    product = project.get('project_type', 'canopy')
    systems = [s for s in found if product not in ('canopy', 'pergola') or s.get('product', 'canopy') == product]
    other_products = {}
    for s in found:
        if s not in systems:
            other_products[s.get('product', 'canopy')] = other_products.get(s.get('product', 'canopy'), 0) + 1
    pages = db.rows('pages', pid)
    span_warnings = shared_span_warnings(found)
    rows = [canopy_record(s, pid, span_warnings) for s in systems]
    active = project['status'] in ('running', 'indexing')
    ended = project['status'] in ('complete', 'partial')
    warnings = project.get('warnings', [])
    inspection_errors = [w for w in warnings if 'classification failed (' in w or 'evidence analysis failed (' in w]
    failed = project['status']=='failed' or (ended and bool(inspection_errors))
    coverage_incomplete = failed or project['status'] in ('cancelled','interrupted')
    verified = sum(s.get('review_status')=='ready' for s in systems)
    finished = sum(s.get('review_status')!='analyzing' for s in systems)
    audit = dict(provider='canopy-atlas', run_id=project.get('run_id'),
                 status='running' if active else 'failed' if failed else 'completed' if ended else 'stopped_partial' if project.get('run_id') else 'idle',
                 complete=project['status']=='complete' and not coverage_incomplete and verified==len(systems), finished=ended and not failed,
                 outcome='incomplete' if coverage_incomplete else 'needs_review' if project['status']=='partial' or ended and verified<len(systems) else 'completed' if ended else None,
                 stage=project['stage'], step=finished, error='; '.join(warnings), source_status=project['status'],
                 summary=dict(total=len(systems), verified=verified, reviewed=finished, other_products=other_products,
                              render_ready=sum(row['render_ready'] for row in rows),
                              user_confirmed=sum(row['audit_review']['status']=='user_confirmed' for row in rows),
                              coverage_incomplete=coverage_incomplete, inspection_failures=len(inspection_errors)),
                 evidence=dict(measured_canopies=rows, selected_canopies=rows))
    live = dict(provider='canopy-atlas', active=active, run_id=project.get('run_id'),
                stage=project['stage'], evidence=audit['evidence'], frame_available=False)
    return dict(provider='canopy-atlas', extraction_id=pid, original_filename=project['name'],
                vision=project.get('vision'), vision_options=project.get('vision_options'),
                feature_completion=project.get('feature_completion'),
                project_type=project.get('project_type', 'canopy'), source_pdf_ready=True,
                status='succeeded', source_page_count=len(pages), page_count=len(pages),
                selected_page_numbers=[p['number'] for p in pages if p['architectural'] is not False],
                outliner_status='running' if active else 'failed' if failed else 'succeeded',
                outliner_progress=dict(phase=project['stage'],completed=finished,percent=finished/max(1,len(systems))*100),
                measured_canopies=rows, browser_audit=audit, browser_audit_live=live,
                sheet_index=[dict(page_number=p['number'],sheet_code=p['sheet_code'],view_kinds=p['view_kinds']) for p in pages])


def summary_answer(state):
    rows = state['measured_canopies']
    product = 'pergola' if state.get('project_type') == 'pergola' else 'canopy'
    incomplete = state['browser_audit']['summary'].get('coverage_incomplete', False)
    heading = (f"Canopy Atlas could not complete the source inspection. {len(rows)} partial {product} records are retained; "
               "this is not a verified canopy count. " + state['browser_audit'].get('error', '').split('; ')[0]) if incomplete else (
               f"Canopy Atlas identified {len(rows)} physical {product} systems in {state['original_filename']}.")
    lines = [heading,
             '', '| System | Width (ft) | Fascia (in) | Projection (ft) | Review |',
             '|---|---:|---:|---:|---|']
    for row in rows:
        dims=row['dimensions']
        values=[f"{dims[k][unit]:.2f}" if dims.get(k) else 'Unresolved / see segments'
                for k,unit in [('width','feet'),('fascia','inches'),('projection','feet')]]
        review = 'User-confirmed' if row['audit_review']['status'] == 'user_confirmed' else 'Verified' if row['render_ready'] else 'Needs review'
        lines.append('| '+' | '.join([row['id'],*values,review])+' |')
    lines.extend(['', 'Each ID follows one physical canopy across its plan, elevation and supporting views. '
                  'Open its source views for measurement endpoints, local scales, variable projection segments and review notes.'])
    if not state['browser_audit']['complete']:
        lines.append('Analysis finished with exceptions; unresolved measurements and source conflicts remain visible.')
    citations=list({o['page']:dict(extraction_id=state['extraction_id'],page_number=o['page'],sheet_title=o['sheet_code'])
                    for row in rows for o in row['occurrences']}.values())
    return dict(provider='canopy-atlas', answer='\n'.join(lines), citations=citations, audit_complete=state['browser_audit']['complete'],
                selected_canopies=rows, extraction_id=state['extraction_id'],
                confidence='medium' if rows else 'low', coverage='Architectural sheets selected by Canopy Atlas; see the ledger for exclusions and exceptions.')
