import asyncio
import re
from pydantic import Field
from .agents import Agents
from .pdf import image_content, render
from .pdf_worker import run_pdf
from .schemas import Record
from .tudelu_presenter import snapshot


class Citation(Record):
    extraction_id: str
    page_number: int = Field(ge=1)
    sheet_title: str


class DrawingAnswer(Record):
    answer: str
    citations: list[Citation]
    unresolved: list[str]


async def answer_question(db, ids, question, conversation):
    terms=set(re.findall(r'[a-z0-9][a-z0-9-]{2,}', question.lower()))-{
        'the','and','are','what','this','that','these','there','canopy','canopies','drawing','drawings','please','from','with'}
    candidates=[]
    documents=[]
    systems=[]
    for pid in ids:
        state=snapshot(db,pid)
        systems.extend(state['measured_canopies'])
        pages=db.rows('pages',pid)
        preferred={o['page'] for s in state['measured_canopies'] if s['id'].lower() in question.lower() for o in s['occurrences']}
        documents.append(dict(extraction_id=pid,name=state['original_filename'],status=db.project(pid)['stage'],
                              sheets=state['sheet_index'],total_pages=len(pages)))
        for page in pages:
            source=page['text'].lower()
            score=sum(min(source.count(term),8) for term in terms)+30*(page['number'] in preferred)
            score+=10*bool(page['sheet_code'] and page['sheet_code'].lower() in question.lower())
            score+=2*bool(page['canopy_hits'])
            candidates.append((score,pid,page))
    candidates.sort(key=lambda v:(-v[0],v[1],v[2]['number']))
    selected=candidates[:10]
    inspected={(pid,page['number']) for _,pid,page in selected}
    evidence=[dict(extraction_id=pid,page_number=p['number'],sheet_title=p['sheet_code'],text=p['text'][:22000]) for _,pid,p in selected]
    images=[]
    for _,pid,p in selected:
        images.append(dict(type='input_text',text=f"Source {pid}, original PDF page {p['number']}, sheet {p['sheet_code']}"))
        images.append(image_content(await run_pdf(render,db.root/pid/'source.pdf',p['number'],2000)))
    agents=Agents(db,ids[0])
    try:
        result=await agents.call('question',DrawingAnswer,dict(question=question,conversation=conversation[-12:],
            documents=documents,systems=systems,source_pages=evidence),images)
    finally:
        await agents.close()
    if any((c.extraction_id,c.page_number) not in inspected for c in result.citations):
        raise ValueError('Answer cited an uninspected source')
    return dict(provider='canopy-atlas',**result.model_dump(),selected_canopies=systems,
                confidence='low' if result.unresolved else 'medium',
                coverage=f'Inspected {len(selected)} source pages for this question; saved project-wide canopy evidence is also supplied.')
