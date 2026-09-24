"""Rebuild LabVIEW block-diagram wiring graph from pylabview BDHb XML."""
import sys, re, xml.etree.ElementTree as ET
from collections import defaultdict

NODE_CLASSES = None  # anything owning a termList that isn't a term/signal

def text_of_label(el):
    # first direct label part text
    pl = el.find('partsList')
    if pl is None: return None
    for p in pl:
        if p.get('class') in ('label','multiLabel'):
            t = p.find('textRec/text')
            if t is not None and t.text: return t.text.strip('"')
    return None

def load(path):
    tree = ET.parse(path)
    root = tree.getroot()
    parent = {}
    for p in root.iter():
        for c in p: parent[c] = p
    byuid = {}
    for e in root.iter():
        u = e.get('uid')
        if u and e.get('class'): byuid[u] = e
    return root, parent, byuid

def owner_node(term, parent):
    # term -> nearest ancestor that has class and is not termList/term/dco
    e = parent.get(term)
    while e is not None:
        c = e.get('class')
        if c and c not in ('term',) and e.tag != 'termList' and e.find('termList') is not None:
            return e
        e = parent.get(e)
    return None

def describe(node):
    if node is None: return '?'
    c = node.get('class'); lab = text_of_label(node)
    # dco label for controls/indicators/constants
    extra = ''
    if lab is None:
        ddo = node.find('.//ddo')
        if ddo is not None:
            lab = text_of_label(ddo)
    pi = node.find('termList/SL__arrayElement/dco/primIndex')
    if pi is not None: extra = f' prim#{pi.text}'
    return f'{c}[{node.get("uid")}]' + (f' "{lab}"' if lab else '') + extra

if __name__ == '__main__':
    root, parent, byuid = load(sys.argv[1])
    sigs = [e for e in root.iter() if e.get('class') == 'signal']
    edges = []
    for s in sigs:
        terms = [t.get('uid') for t in s.find('termList')]
        owners = []
        for tu in terms:
            t = byuid.get(tu)
            owners.append(describe(owner_node(t, parent)) if t is not None else f'?term{tu}')
        edges.append(owners)
    import json
    json.dump(edges, open(sys.argv[2], 'w'), indent=0)
    print(len(sigs), 'signals')
