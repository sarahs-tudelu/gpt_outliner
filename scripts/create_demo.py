"""Create a small synthetic acceptance drawing. Not a real construction project."""
from pathlib import Path
import fitz


def text(page,x,y,value,size=11):
    page.insert_text((x,y),value,fontsize=size,color=(.15,.2,.17))


def line(page,a,b,width=.8):
    page.draw_line(a,b,color=(.2,.25,.2),width=width)


def horizontal_dim(page,x1,x2,y,label):
    line(page,(x1,y),(x2,y))
    for x in (x1,x2):line(page,(x-3,y-4),(x+3,y+4))
    text(page,(x1+x2)/2-22,y-7,label,10)


def vertical_dim(page,x,y1,y2,label):
    line(page,(x,y1),(x,y2))
    for y in (y1,y2):line(page,(x-3,y-4),(x+3,y+4))
    text(page,x+7,(y1+y2)/2+3,label,10)


def base(doc,code,title):
    p=doc.new_page(width=792,height=612)
    p.draw_rect((25,25,767,587),color=(.55,.6,.55),width=.6)
    line(p,(25,520),(767,520))
    text(p,44,547,'CANOPY ATLAS | SYNTHETIC ACCEPTANCE DRAWING',13)
    text(p,44,568,'Single physical canopy. Test data only - not for construction.',9)
    text(p,44,60,title,17)
    text(p,658,569,code,27)
    return p


def create(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with fitz.open() as doc:
        p=base(doc,'A-201','NORTH ELEVATION')
        p.draw_rect((120,190,660,430),color=(.55,.58,.55),width=1)
        # Width 20ft, fascia 1ft at 1/4 inch = 1 foot.
        p.draw_rect((180,280,540,298),color=(0,0,0),width=1.5)
        for x in (210,510):line(p,(x,280),(x,220),1)
        p.draw_rect((300,298,408,430),color=(.3,.3,.3),width=.8)
        text(p,320,385,'ENTRY 101',10)
        horizontal_dim(p,180,540,260,'20\'-0"')
        vertical_dim(p,570,280,298,'1\'-0"')
        text(p,180,166,'C-1 HANGER ROD SUPPORTED CANOPY',12)
        text(p,180,182,'GRID A / 2-3 | NORTH ENTRY 101 | SEE A101',10)
        for x,label in [(180,'2'),(540,'3')]:
            line(p,(x,200),(x,460),.3);p.draw_circle((x,475),10,color=(.2,.3,.2));text(p,x-3,479,label,10)
        text(p,70,495,'1 / NORTH ELEVATION    SCALE: 1/4" = 1\'-0"',12)
        p=base(doc,'A101','FLOOR PLAN - NORTH ENTRY')
        # North is page-up in THIS labelled fixture only.
        line(p,(680,155),(680,90),1.5);line(p,(680,90),(673,104),1);line(p,(680,90),(687,104),1);text(p,675,79,'N',14)
        p.draw_rect((120,310,660,445),color=(.4,.45,.4),width=1.2)
        p.draw_rect((180,202,540,310),color=(0,0,0),width=1.5)
        text(p,260,252,'C-1 CANOPY ABOVE',13)
        text(p,260,270,'SEE NORTH ELEVATION A-201',10)
        text(p,300,357,'ENTRY 101',11)
        horizontal_dim(p,180,540,180,'20\'-0"')
        vertical_dim(p,570,202,310,'6\'-0"')
        text(p,200,330,'ATTACHMENT WALL - GRID A',10)
        for x,label in [(180,'2'),(540,'3')]:
            line(p,(x,160),(x,450),.3);p.draw_circle((x,465),10,color=(.2,.3,.2));text(p,x-3,469,label,10)
        text(p,70,495,'1 / FLOOR PLAN    SCALE: 1/4" = 1\'-0"',12)
        p=base(doc,'M101','MECHANICAL PLAN')
        text(p,80,130,'Coordinate duct route with architectural canopy. See A-201.',12)
        text(p,80,160,'This non-architectural sheet must not be selected by its A-sheet reference.',11)
        doc.save(path)
    return path


if __name__=='__main__':
    print(create(Path(__file__).resolve().parents[1]/'examples'/'canopy-demo.pdf'))
