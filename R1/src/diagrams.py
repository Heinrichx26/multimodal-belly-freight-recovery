"""Rebuild the editable operating and separation diagrams."""
from pathlib import Path
from xml.etree import ElementTree as et
import argparse
import subprocess

parser=argparse.ArgumentParser()
parser.add_argument('out',type=Path)
parser.add_argument('--drawio',default='draw.io')
parser.add_argument('--inkscape',default='inkscape')
args=parser.parse_args()
args.out.mkdir(exist_ok=True,parents=True)


def layout(name):
    chart=et.Element('mxfile',host='app.diagrams.net')
    diagram=et.SubElement(chart,'diagram',id=name,name=name)
    model=et.SubElement(diagram,'mxGraphModel',pageWidth='1000',pageHeight='440',math='0')
    root=et.SubElement(model,'root')
    et.SubElement(root,'mxCell',id='0')
    et.SubElement(root,'mxCell',id='1',parent='0')
    return chart,root


def box(key,x,y,w,h,words,fill='#e9f2f5',border='#294e64',size=20):
    style=f'rounded=0;html=0;whiteSpace=wrap;fillColor={fill};strokeColor={border};strokeWidth=1.8;fontSize={size};fontFamily=Times New Roman;fontColor=#102e40;'
    shape=et.SubElement(root,'mxCell',id=key,value=words,style=style,vertex='1',parent='1')
    et.SubElement(shape,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),attrib={'as':'geometry'})


def arrow(*points,dash=False,tip='block',color='#385769',width=2):
    style=f'endArrow={tip};endFill=1;strokeColor={color};strokeWidth={width};html=0;'+('dashed=1;' if dash else '')
    edge=et.SubElement(root,'mxCell',id='arrow'+str(len(root)),style=style,edge='1',parent='1')
    geo=et.SubElement(edge,'mxGeometry',relative='1',attrib={'as':'geometry'})
    for label,(x,y) in [('sourcePoint',points[0]),('targetPoint',points[-1])]:
        et.SubElement(geo,'mxPoint',x=str(x),y=str(y),attrib={'as':label})
    if len(points)>2:
        arr=et.SubElement(geo,'Array',attrib={'as':'points'})
        for x,y in points[1:-1]:
            et.SubElement(arr,'mxPoint',x=str(x),y=str(y))


def export(name):
    src=args.out/(name+'.drawio')
    et.indent(chart)
    et.ElementTree(chart).write(src,encoding='utf-8',xml_declaration=True)
    subprocess.run([args.drawio,'--no-sandbox','--export','--format','svg','--crop','--output',str(src.with_suffix('.svg')),str(src)],check=True)
    # Convert diagrams.net HTML labels to native SVG text for editable LaTeX overlays.
    svg=src.with_suffix('.svg')
    tree=et.parse(svg)
    ns='{http://www.w3.org/2000/svg}'
    et.register_namespace('',ns[1:-1])
    for group in tree.iter(ns+'g'):
        cell=root.find("mxCell[@id='%s']" % group.get('data-cell-id',''))
        if cell is None or not cell.get('value'):
            continue
        image=group.find('.//'+ns+'image')
        if image is None:
            continue
        x=float(image.get('x'))+float(image.get('width'))/2
        y=float(image.get('y'))+float(image.get('height'))/2
        for node in list(group):
            if node.find('.//'+ns+'foreignObject') is not None:
                group.remove(node)
        lines=cell.get('value').splitlines()
        for i,line in enumerate(lines):
            label=et.SubElement(group,ns+'text',x=str(x),y=str(y+6+(i-(len(lines)-1)/2)*24),
                 style='font-size:20px;text-anchor:middle;fill:#102e40;font-family:serif')
            label.text=line
    for node in list(tree.getroot()):
        if node.tag==ns+'switch':
            tree.getroot().remove(node)
    tree.write(svg,encoding='utf-8')
    subprocess.run([args.inkscape,str(src.with_suffix('.svg')),'--export-area-drawing','--export-latex','--export-filename='+str(src.with_suffix('.pdf'))],check=True)


ink='#163f5c'
teal='#147565'
rust='#a64728'


def text(key,x,y,w,words):
    box(key,x-w/2,y-16,w,32,words,'none','none')


chart,root=layout('recovery')
# Spacing denotes event order, not elapsed time.
box('day',0,0,387,39,'Austin   /   Day of cancellation','#e7eef3','none')
box('night',393,0,593,39,'Dallas–Fort Worth   /   Next day','#e1f1ed','none')
for x,w,top,bottom,key in [(62,122,'Cancelled','05:00','one'),(194,132,'Cancelled','09:00','two'),
                            (322,120,'Booking','20:36','close'),(464,128,'Truck','02:05','road'),
                            (610,140,'First due','05:00','due1'),(770,128,'Flight','08:15','air'),
                            (915,142,'Second due','09:00','due2')]:
    text(key,x,67,w,top)
    text(key+'time',x,94,w,bottom)
    arrow((x,115),(x,238),dash=True,tip='none',color='#97aab3',width=1.5)
for y,x0,x1,code in [(145,62,610,'a'),(211,194,915,'b')]:
    arrow((x0,y),(x1,y),tip='none',color=ink,width=5)
    box('release'+code,x0-7,y-7,14,14,'',ink,ink)
    arrow((x1,y-18),(x1,y+18),color=ink,tip='none',width=5)
    box('truck'+code,455,y-9,18,18,'',teal,teal)
arrow((610,145),(751,145),dash=True,tip='none',color=rust)
arrow((760,135),(780,155),tip='none',color=rust,width=4)
arrow((760,155),(780,135),tip='none',color=rust,width=4)
text('late',865,145,144,'Too late')
box('flight',761,202,18,18,'',teal,teal)
text('second',85,211,162,'Second load')
text('first',126,166,122,'First load')
box('book',0,263,292,54,'Activate and reserve','#e7eef3',ink)
box('state',352,263,284,54,'Observe loads and space','#fbf0e8',rust)
box('move',696,263,290,54,'Dispatch by deadline','#e1f1ed',teal)
arrow((292,290),(352,290))
arrow((636,290),(696,290))
export('recovery')

chart,root=layout('separation')
box('pre',0,0,246,68,'Certify deletions\nBuild the master')
box('master',335,0,299,68,'Solve the master\nUpdate the lower bound')
box('state',723,0,263,68,'Solve dispatch\nfor each state')
arrow((246,34),(335,34))
arrow((634,34),(723,34))
box('def',723,109,263,84,'Service deficit\nCollect feasibility cut','#fbf0e8',rust)
box('opt',723,193,263,84,'Cost underestimated\nCollect optimality cut','#fbf0e8',rust)
arrow((854,68),(854,109))
box('inc',335,109,299,69,'Update best cost only if\nall states are feasible')
arrow((723,143),(634,143))
box('check',335,211,299,66,'Global gap within\ntolerance?','#e1f1ed',teal)
arrow((484,178),(484,211))
box('end',0,211,246,66,'Return the best\nfeasible booking','#e1f1ed',teal)
arrow((335,244),(246,244))
text('yes',289,224,77,'Yes')
box('add',0,109,246,63,'Add all new cuts\nto the master','#fbf0e8',rust)
arrow((381,211),(381,193),(123,193),(123,172))
text('no',288,171,68,'No')
arrow((123,109),(123,89),(381,89),(381,68))
export('separation')
