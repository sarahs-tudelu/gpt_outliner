"""Cancellable PDF work in a separate process: MuPDF/OCR must not stall HTTP."""
import asyncio
import json
import logging
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import weakref

_slots = weakref.WeakKeyDictionary()
_PREFIX = 'ATLAS_PDF_EVENT '


async def run_pdf(function, *args, progress=None, timeout=180):
    loop = asyncio.get_running_loop()
    slots = _slots.setdefault(loop, {'index': asyncio.Semaphore(1), 'view': asyncio.Semaphore(2)})
    lane = 'index' if function.__name__ == 'index_pdf' else 'view'
    async with slots[lane]:
        with tempfile.TemporaryDirectory(prefix='atlas-pdf-') as directory:
            request = Path(directory)/'request.pickle'
            result = Path(directory)/'result.pickle'
            request.write_bytes(pickle.dumps((function, args, progress is not None)))
            env = dict(os.environ)
            env.setdefault('OMP_THREAD_LIMIT', '1')
            process = None
            try:
                async with asyncio.timeout(timeout):
                    with (Path(directory)/'stderr.log').open('wb') as errors:
                        process = await asyncio.create_subprocess_exec(
                            sys.executable, '-m', 'canopy.pdf_worker', str(request), str(result),
                            stdout=asyncio.subprocess.PIPE, stderr=errors, env=env,
                            limit=32*1024*1024,
                            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                        while line := await process.stdout.readline():
                            if progress and line.startswith(_PREFIX.encode()):
                                progress(json.loads(line[len(_PREFIX):]))
                        await process.wait()
                    if process.returncode or not result.exists():
                        logging.getLogger(__name__).error('PDF worker %s exited with status %s', function.__name__, process.returncode)
                        raise ValueError('PDF processing could not finish')
                    ok, value = await asyncio.to_thread(_read_result, result)
                    if not ok:
                        logging.getLogger(__name__).error('PDF worker %s failed (%s)', function.__name__, value)
                        raise ValueError('PDF could not be opened or processed')
                    return value
            finally:
                if process is not None and process.returncode is None:
                    process.kill()
                    await process.wait()


def _read_result(path):
    with path.open('rb') as stream:
        return pickle.load(stream)


def _main():
    request, result = map(Path, sys.argv[1:3])
    with request.open('rb') as stream:
        function, args, report_progress = pickle.load(stream)

    def emit(event):
        print(_PREFIX+json.dumps(event, separators=(',', ':')), flush=True)

    try:
        value = function(*args, **({'progress': emit} if report_progress else {}))
        response = (True, value)
    except Exception as exc:
        response = (False, type(exc).__name__)
    with result.open('wb') as stream:
        pickle.dump(response, stream)


if __name__ == '__main__':
    _main()
