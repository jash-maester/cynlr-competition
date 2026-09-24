import sys, xml.etree.ElementTree as ET
sys.path.insert(0,'tools'); from bdgraph import text_of_label
root = ET.parse(sys.argv[1]).getroot()
STRUCT = {'whileLoop','forLoop','select','caseSel','eventStruct','seq','flatSequence','timedLoop','sequence','simpleLoop','lpDiag','diag'}
INTEREST = {'iUse','propNode','invokeNode','fPTerm','sRN','prim','bDConstDCO','eventDataNode','lCnt','lSR','rSR'}
def walk(e, depth):
    c = e.get('class')
    if c in ('whileLoop','forLoop','select','eventStruct','seq','flatSequence','timedLoop','sequence'):
        print('  '*depth + f'[{c} {e.get("uid")}] ' + (text_of_label(e) or ''))
        # case names
        for sl in e.iter():
            if sl.get('class')=='selLabel':
                t = sl.find('textRec/text')
                if t is not None: print('  '*depth+'  case-labels: '+t.text[:200]); break
        depth += 1
    elif c == 'diag' and depth>0:
        print('  '*depth + f'<frame {e.get("uid")}>'); depth+=1
    elif c in ('iUse','propNode','invokeNode'):
        lab = text_of_label(e)
        props = [t.text for t in e.iter('text')][:6] if c!='iUse' else []
        print('  '*depth + f'{c}: {lab or ""} {props if props else ""}')
    elif c in ('fPTerm',):
        pass
    for ch in e:
        walk(ch, depth)
walk(root, 0)
