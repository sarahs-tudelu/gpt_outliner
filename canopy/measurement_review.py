"""Report the outcome of automatic, source-validated measurement completion."""
from .tudelu_presenter import summary_answer


def measurement_review_answer(states, target=''):
    answers = [summary_answer(state) for state in states]
    rows = [row for answer in answers for row in answer['selected_canopies']]
    if target:
        rows = [row for row in rows if target.casefold() in (row['id'].casefold(), row['name'].casefold())]
    verified = [row for row in rows if row['render_ready']]
    accepted = sum(row['audit_review']['status'] == 'user_confirmed' for row in verified)
    pending = [row for row in rows if not row['render_ready']]
    finished = all((state.get('feature_completion') or {}).get('status') == 'completed' for state in states)
    lines = [f"Measurement completion: {len(verified)} of {len(rows)} systems are ready for drawings ({accepted} user-confirmed)."]
    if not rows:
        lines.append('No matching measured systems are available yet. Open Canopy Atlas LIVE to check the saved audit.')
    elif pending:
        lines.append(('The model checked the identified canopies against their source evidence. ' if finished else 'Automatic source completion has not finished. ') +
                     'Confirmed systems can proceed to drawings automatically; the following systems still have unresolved source evidence.')
    else:
        lines.append('The source-checked measurements are ready. Their canopy drawings can now be created automatically.')
    for row in pending:
        blockers = row.get('issues') or row.get('measurement_review', {}).get('blockers', [])
        if blockers:
            lines.append(f"- **{row['id']}**: " + ' '.join(blockers))
    lines.extend(['', 'Open **Measurement details** to inspect the source evidence. Missing values and unsupported variable footprints remain blocked.'])
    for state in states:
        completion = state.get('feature_completion') or {}
        if completion.get('status') == 'failed':
            lines.append('Automatic completion could not finish: ' + completion.get('error', 'Please retry.') + '. Saved evidence was retained.')
    return dict(provider='canopy-atlas', review_kind='measurements', answer='\n'.join(lines),
                selected_canopies=rows, citations=[c for a in answers for c in a['citations']],
                audit_complete=all(a['audit_complete'] for a in answers),
                confidence='medium', coverage='Identified canopy source completion; numeric values checked against PDF citations and calibrated geometry.')
