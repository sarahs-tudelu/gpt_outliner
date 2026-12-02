"""The analysis job: one take-off per run, with clear terminal states when it is cancelled or fails."""
import asyncio
import json

from canopy.agents import AgentError
from canopy.db import Ledger
from canopy.pdf import index_pdf
from canopy.pipeline import Pipeline
from scripts.create_demo import create


def setup(tmp_path):
    db=Ledger(tmp_path/'data');p=db.create('fixture.pdf','digest');folder=db.root/p['id'];folder.mkdir()
    path=create(folder/'source.pdf')
    for page in index_pdf(path):db.put('pages',p['id'],page['number'],page)
    return db,p['id']


class Agents:
    """Stands in for the model clients; `request` answers the take-off conversation's requests."""
    def __init__(self, request):
        self.request = request
        self.closed = False

    async def connect(self):
        return None

    async def close(self):
        self.closed = True


def test_cancel_leaves_a_terminal_status_and_closes_the_clients(tmp_path):
    db, pid = setup(tmp_path)
    async def slow(role, **params):
        await asyncio.sleep(10)
    agents = Agents(slow)
    async def scenario():
        task = asyncio.create_task(Pipeline(db, pid, agents).run())
        await asyncio.sleep(.05)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    asyncio.run(scenario())
    assert db.project(pid)['status'] == 'cancelled' and agents.closed


def test_a_failed_take_off_is_reported_not_silent(tmp_path):
    db, pid = setup(tmp_path)
    async def fail(role, **params):
        raise AgentError('takeoff: incomplete output; no result accepted')
    asyncio.run(Pipeline(db, pid, Agents(fail)).run())
    project = db.project(pid)
    assert project['status'] == 'failed' and project['warnings'] == ['takeoff: incomplete output; no result accepted']
    assert any(e['kind'] == 'error' for e in db.events(pid)) and not db.rows('systems', pid)


def test_a_rerun_keeps_the_previous_results_beside_the_source(tmp_path):
    # Sets analyzed by the removed staged pipeline keep their page evidence and systems when they are run again.
    db, pid = setup(tmp_path)
    db.update(pid, run_id='old')
    db.put('evidence', pid, 1, dict(page=1, run_id='old', views=[], observations=[]))
    db.put('systems', pid, 'C-01', dict(id='C-01', run_id='old', name='Entry canopy'))
    async def fail(role, **params):
        raise AgentError('stopped after the snapshot')
    asyncio.run(Pipeline(db, pid, Agents(fail)).run())
    saved = json.loads((db.root/pid/'snapshot-old.json').read_text(encoding='utf-8'))
    assert saved['systems'][0]['name'] == 'Entry canopy' and saved['evidence'][0]['page'] == 1
