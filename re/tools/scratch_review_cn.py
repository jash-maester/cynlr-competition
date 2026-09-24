"""Review scratch: dump the diagram-disable/comment structure 15298 and cpdArith flags."""
import sys, xml.etree.ElementTree as ET
sys.path.insert(0, 're/tools')
from looptrace import Diagram, label_text
d = Diagram('re/extracted/vis/mp/MP')
cn = [e for e in d.bd.iter() if e.get('uid') == '15298' and e.get('class') == 'commentNode'][0]
print('commentNode children:', [(c.tag, c.get('class'), (c.text or '').strip()[:40]) for c in cn if c.tag not in ('termList',)])
dl = cn.find('diagramList')
if dl is not None:
    for i, dg in enumerate(dl):
        print(f'-- frame {i} diag[{dg.get("uid")}] label={label_text(dg)!r}')
        d._dump_diag(dg, 2, 99, sys.stdout)
# where is whileLoop 16257?
wl = [e for e in d.bd.iter() if e.get('uid') == '16257' and e.get('class') == 'whileLoop']
if wl:
    e = wl[0]; chain = []
    while e is not None:
        if e.get('class'): chain.append(f'{e.get("class")}[{e.get("uid")}]')
        e = d.parent.get(e)
    print('whileLoop[16257] ancestry:', ' < '.join(chain))
for uid in ('5717', '5289', '9551', '9638'):
    ca = [e for e in d.bd.iter() if e.get('uid') == uid and e.get('class') == 'cpdArith'][0]
    print('cpdArith', uid, [(c.tag, (c.text or '').strip()[:30]) for c in ca if c.tag not in ('termList', 'bounds')])
    for t in ca.find('termList'):
        dco = t.find('dco')
        print('   term', t.get('uid'), 'flags', t.findtext('objFlags'), [(c.tag, (c.text or '').strip()[:20]) for c in dco if c.tag not in ('bounds', 'typeDesc')] if dco is not None else None)
