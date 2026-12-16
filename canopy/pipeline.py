"""One analysis job: the take-off conversation, then a backup review of the values the server could not accept."""
import asyncio
import json
from uuid import uuid4

from .agents import Agents, safe_error
from .config import settings
from .takeoff import expand_repeats, flagged, merge_depictions, mark_reviewed, merge_review, run_review, run_takeoff, systems_from
from .vision import run_vision

MODEL_NAMES = {'gpt-6.1-sol': 'Sol', 'gpt-6-astra': 'Astra', 'gpt-6-luna': 'Luna', 'claude-opus-5-5': 'Claude Opus', 'claude-sonnet-5-5': 'Claude Sonnet'}


def model_name(model):
    return MODEL_NAMES.get(model, model)


class Pipeline:
    def __init__(self, ledger, pid, agents=None):
        self.db, self.pid = ledger, pid
        self.path = ledger.root / pid / 'source.pdf'
        self.agents = agents or Agents(ledger, pid)
        self.run_id = uuid4().hex
        self.previous_project = ledger.project(pid)
        # Saved results of the previous run, including evidence rows from runs of the removed staged pipeline.
        self.previous_evidence = [e for e in ledger.rows('evidence', pid) if e.get('run_id') == self.previous_project.get('run_id')]
        self.previous_systems = [s for s in ledger.rows('systems', pid) if s.get('run_id') == self.previous_project.get('run_id')]

    def stage(self, message, **fields):
        self.db.update(self.pid, stage=message, **fields)
        self.db.event(self.pid, 'stage', dict(message=message))

    async def takeoff(self):
        """One conversation reads the set and cites every value; a backup reviewer then works only on the values the
        server could not accept."""
        self.stage(f'{model_name(settings.takeoff_model)} is reading the drawing set and citing every canopy dimension', status='running',
                   run_id=self.run_id, warnings=[])
        pages = self.db.rows('pages', self.pid)
        by_number, digest = {p['number']: p for p in pages}, self.db.project(self.pid).get('digest')
        result = await run_takeoff(self.agents, self.db, self.pid, self.path, pages, digest)
        takeoff, warnings = merge_depictions(expand_repeats(result.model_dump())), list(result.warnings)
        systems = systems_from(takeoff, by_number, settings.takeoff_model)
        open_items = flagged(systems)
        if open_items and settings.takeoff_review_model:
            reviewer = model_name(settings.takeoff_review_model)
            self.stage(f'{reviewer} is reviewing the {len(open_items)} canopies the first pass could not confirm', status='running')
            try:
                review = await run_review(self.agents, self.db, self.pid, self.path, pages, digest, takeoff, systems)
                takeoff, accepted, rejected = merge_review(takeoff, review.model_dump(), by_number)
                systems = systems_from(takeoff, by_number, settings.takeoff_model)
                mark_reviewed(systems, accepted, settings.takeoff_review_model)
                self.db.event(self.pid, 'takeoff_review', dict(
                    message=f'{reviewer} review: {len(accepted)} values resolved and checked, {len(rejected)} not accepted',
                    model=settings.takeoff_review_model, reviewed=[n for n, _ in open_items], accepted=accepted, rejected=rejected,
                    notes=review.notes))
            except Exception as exc:  # the review is a backup: a failure keeps the first pass's checked values
                warnings.append(f'The {reviewer} review did not finish ({safe_error(exc)}); the first pass\'s values are shown.')
                self.db.event(self.pid, 'takeoff_review', dict(message=f'{reviewer} review failed: {safe_error(exc)}', model=settings.takeoff_review_model))
        self.db.clear_systems(self.pid)
        for system in systems:
            self.db.put('systems', self.pid, system['id'], dict(system, run_id=self.run_id))
        checked = sum(m['status'] == 'measured' for s in systems for m in s['measurements'])
        total = sum(len(s['measurements']) for s in systems)
        self.db.update(self.pid, takeoff_exclusions=[e.model_dump() for e in result.excluded], takeoff_warnings=warnings)
        self.db.event(self.pid, 'reconciliation', dict(message=f'Found {len(systems)} canopies; {checked} of {total} values '
                                                               f'checked against the PDF, {len(systems)*3-total} not found'))
        self.stage('Review ready', status='complete')

    async def run(self):
        try:
            if self.previous_systems:
                # Systems are replaced on every run: keep the previous run's results beside the source PDF.
                snapshot = self.db.root / self.pid / f"snapshot-{self.previous_project.get('run_id','legacy')}.json"
                if not snapshot.exists():
                    snapshot.write_text(json.dumps(dict(project=self.previous_project,evidence=self.previous_evidence,systems=self.previous_systems)),encoding='utf-8')
            await run_vision(self.db, self.pid, self.stage)
            await self.takeoff()
        except asyncio.CancelledError:
            self.stage('Analysis cancelled; committed evidence retained', status='cancelled')
            raise
        except Exception as exc:
            self.stage('Analysis stopped', status='failed', warnings=[safe_error(exc)])
            self.db.event(self.pid, 'error', dict(message=safe_error(exc)))
        finally:
            await self.agents.close()
