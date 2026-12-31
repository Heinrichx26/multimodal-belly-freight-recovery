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


def arrow(*points,dash=False):
    style='endArrow=block;endFill=1;strokeColor=#385769;strokeWidth=2.0;html=0;'+('dashed=1;' if dash else '')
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


chart,root=layout('recovery')
box('a',5,6,194,62,'Cancelled flight 1\nEarlier deadline','#f8ecdc','#91652d')
box('b',5,104,194,62,'Cancelled flight 2\nLater deadline','#f8ecdc','#91652d')
box('hold',254,50,134,73,'Freight held\nat origin')
box('flight',446,0,249,68,'Later passenger flight\nShared belly capacity')
box('road',446,106,249,66,'Truck transfer\nLoading and travel')
box('delivered',748,50,233,73,'Arrival by each\noriginal deadline','#e5f0e9','#3e7163')
arrow((199,37),(227,37),(227,69),(254,69))
arrow((199,135),(227,135),(227,104),(254,104))
arrow((388,70),(415,70),(415,34),(446,34))
arrow((388,104),(415,104),(415,139),(446,139))
arrow((695,34),(722,34),(722,70),(748,70))
arrow((695,139),(722,139),(722,104),(748,104))
box('book',5,219,298,66,'Activate services\nand reserve space')
box('state',345,219,298,66,'Observe freight volumes\nand usable capacity','#f8ecdc','#91652d')
box('move',684,219,297,66,'Assign flows to\ntimely movements','#e5f0e9','#3e7163')
arrow((303,252),(345,252))
arrow((643,252),(684,252))
export('recovery')
chart,root=layout('separation')
box('pre',10,0,245,71,'Certify path deletion\nBuild the master')
box('master',330,0,284,71,'Optimize preparation\nUpdate the lower bound')
box('rec',687,0,290,71,'Check every state\nat this preparation')
box('def',687,121,290,73,'Service deficit\nAdd a feasibility cut','#f8ecdc','#91652d')
box('opt',687,242,290,73,'Cost underestimate\nAdd an optimality cut','#f8ecdc','#91652d')
box('test',330,242,284,73,'Update the incumbent\nCheck the global gap')
box('end',10,242,245,73,'Gap closed\nReturn the best plan','#e5f0e9','#3e7163')
arrow((255,36),(330,36))
arrow((614,36),(687,36))
arrow((831,71),(831,121))
arrow((977,36),(1008,36),(1008,279),(977,279))
arrow((687,158),(578,158),(578,71))
arrow((687,279),(649,279),(649,183),(513,183),(513,71))
arrow((729,71),(729,94),(382,94),(382,242),dash=True)
arrow((330,279),(255,279))
box('accept',158,138,208,50,'All states feasible','none','none')
export('separation')
