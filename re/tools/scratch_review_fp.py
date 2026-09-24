"""Review scratch: FP defaults (dot sizes, Auto?, sliders) and Error-cluster field order."""
import sys, re, xml.etree.ElementTree as ET
sys.path.insert(0, 're/tools')
from looptrace import Diagram, label_text
d = Diagram('re/extracted/vis/mp/MP')
fp = d.fp
for e in fp.iter():
    c = e.get('class')
    if c in ('stdBool', 'stdSlide', 'stdClust', 'pane') and e.get('uid'):
        name = label_text(e)
        if name in ('Boolean', 'Boolean 2', 'Auto?', 'Object Speed (Samples/s)', 'Object Size (%)', 'Error', 'Pane 2', 'Position Error'):
            print('FP', repr(name), c, 'uid', e.get('uid'), 'bounds', e.findtext('bounds'))
            pl = e.find('partsList')
            if pl is not None:
                for p in pl:
                    print('    part', p.get('class'), 'partID', p.findtext('partID'), 'bounds', p.findtext('bounds'))
            td = e.find('typeDesc')
            if td is not None and td.text:
                h = int(re.search(r'\d+', td.text).group())
                print('    type', d.types.short(h), 'fields', [(f.get('Type'), f.get('Label')) for f in d.types.info(h)[3]])
            for tag in ('defaultValue', 'ConstValue', 'value', 'min', 'max', 'incr', 'dfltVal'):
                for x in e.iter(tag):
                    print('    ', tag, (x.text or '').strip()[:60])
