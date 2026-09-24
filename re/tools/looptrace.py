"""Dump one LabVIEW block-diagram structure (while/for/case) from pylabview BDHb XML
as a readable node/terminal/wire listing.

    uv run python re/tools/looptrace.py re/extracted/vis/mp <loop-uid> [--depth N] [--frames]

Resolves: term direction (objFlags bit 0x8000 = sink), heap TypeID -> VCTP flat type
(name/label/enum labels) through the LIbd "Heap TypeID h = Consolidated TypeID c" map and the
VCTP TopLevel table, constant values (<ConstValue> hex, decoded by type), front-panel terminal
names (FPHb dco uid -> label), property-node item names and case-frame labels.
"""
import re
import struct
import sys
import xml.etree.ElementTree as ET

# primIndex -> name.  Filled from labelled/unambiguous nodes while tracing (see re/traces/*.md).
PRIMS = {
    # Evidence: labelled instances (Add/Multiply/Random/Not), terminal type labels, or semantics
    # in re/traces/L3.md, L4.md.  '?' = inferred, not label-confirmed.
    3: 'Equal To 0??', 6: 'Empty String/Path??', 13: 'Not A Refnum??', 14: 'Number To Decimal String?',
    18: 'Number To Fractional String?', 26: 'String Length?', 29: 'Not', 34: 'Increment?',
    37: 'Absolute Value??', 55: 'To I16?', 69: 'Boolean To (0,1)?', 94: 'And?', 95: 'Nand??',
    103: 'Add', 104: 'Subtract (p2 - p1)?', 105: 'Multiply', 106: 'Divide (p2 / p1)?',
    110: 'Greater? or >=??', 112: 'Not Equal??', 113: 'Greater? or >=??',
    118: 'In Range and Coerce (p2=lo,p3=x,p4=hi -> p0=in range?,p1=coerced)',
    119: 'String Subset (p3=str,p2=offset,p1=len -> p0)', 132: 'Get Date/Time In Seconds',
    135: 'Random Number (0-1)', 136: 'Select (p3=t,p2=s,p1=f -> p0)', 140: 'Get Date/Time String',
    160: 'Type Cast (p0=x,p1=type -> p2)', 165: 'Wait (ms)', 212: 'Or Array Elements?',
    313: 'TCP Wait On Listener', 314: 'TCP Close Connection', 315: 'TCP Write', 317: 'TCP Read',
    318: 'TCP Create Listener', 470: 'Obtain Notifier', 471: 'Release Notifier',
    473: 'Send Notification', 474: 'Wait On Notification', 479: 'Obtain Queue',
    481: 'Flush Queue', 483: 'Lossy Enqueue Element?',
}

STRUCTS = {'whileLoop', 'forLoop', 'select', 'sequence', 'eventStruct', 'timedLoop'}
NODES = STRUCTS | {'prim', 'iUse', 'propNode', 'invokeNode', 'fPTerm', 'sRN', 'commentNode',
                   'lCnt', 'bDConstDCO', 'seqNode'}


def label_text(el):
    """First label text found under el (label part / textRec)."""
    if el is None:
        return None
    for lab in el.iter():
        if lab.get('class') in ('label', 'multiLabel'):
            t = lab.find('textRec/text')
            if t is not None and t.text:
                return t.text.strip('"')
    return None


class Types:
    def __init__(self, mp_xml_path):
        raw = open(mp_xml_path, encoding='utf-8').read()
        self.heap2cons = {int(a): int(b) for a, b in
                          re.findall(r'Heap TypeID\s+(\d+) = Consolidated TypeID\s+(\d+)', raw)}
        root = ET.parse(mp_xml_path).getroot()
        vctp = root.find('VCTP')
        self.top = {int(t.get('Index')): int(t.get('FlatTypeID')) for t in vctp.find('.//TopLevel')}
        self.flats = [ch for ch in vctp.find('Section') if ch.tag == 'TypeDesc']

    def flat(self, heap_id):
        c = self.heap2cons.get(heap_id)
        f = self.top.get(c) if c is not None else None
        return self.flats[f] if f is not None else None

    def info(self, heap_id):
        """-> (base type name, label, enum labels, cluster field types)"""
        t = self.flat(heap_id)
        if t is None:
            return ('?', None, [], [])
        base = t
        while base.get('Type') == 'TypeDef':
            inner = base.find('TypeDesc')
            if inner is None:
                break
            base = inner
        label = t.get('Label') or base.get('Label')
        enums = [l.text for l in base.findall('EnumLabel')]
        fields = []
        if base.get('Type') == 'Cluster':
            for f in base.findall('TypeDesc'):
                if f.get('TypeID') is not None:
                    fields.append(self.flats[int(f.get('TypeID'))])
                else:
                    fields.append(f)
        return (base.get('Type'), label, enums, fields)

    def short(self, heap_id):
        ty, lab, enums, _ = self.info(heap_id)
        s = ty
        if lab:
            s += f' "{lab}"'
        if enums:
            s += ' {' + ','.join(enums) + '}'
        return s


def decode_const(ty, hexval, enums, fields, types):
    if hexval is None:
        return None
    b = bytes.fromhex(hexval)
    try:
        if ty == 'Boolean':
            return bool(b[0])
        if ty in ('NumInt32',):
            return struct.unpack('>i', b[:4])[0]
        if ty in ('NumUInt32',):
            return struct.unpack('>I', b[:4])[0]
        if ty in ('NumInt16',):
            return struct.unpack('>h', b[:2])[0]
        if ty in ('NumUInt16', 'UnitUInt16'):
            v = struct.unpack('>H', b[:2])[0]
            return f'{v}={enums[v]}' if enums and v < len(enums) else v
        if ty in ('NumInt8', 'NumUInt8'):
            return b[0]
        if ty == 'NumFloat64':
            return struct.unpack('>d', b[:8])[0]
        if ty == 'NumFloat32':
            return struct.unpack('>f', b[:4])[0]
        if ty == 'String':
            n = struct.unpack('>I', b[:4])[0]
            return repr(b[4:4 + n].decode('latin1'))
        if ty == 'Cluster':
            out = []
            off = 0
            for f in fields:
                ft = f.get('Type')
                while ft == 'TypeDef':
                    f = f.find('TypeDesc'); ft = f.get('Type')
                sz = {'NumInt32': 4, 'NumUInt32': 4, 'NumInt16': 2, 'NumUInt16': 2, 'Boolean': 1,
                      'NumFloat64': 8, 'UnitUInt16': 2}.get(ft)
                if sz is None:
                    return hexval
                out.append(decode_const(ft, b[off:off + sz].hex(), [], [], types))
                off += sz
            return tuple(out)
    except Exception:
        pass
    return hexval


class Diagram:
    def __init__(self, base):
        self.bd = ET.parse(f'{base}_BDHb.xml').getroot()
        self.fp = ET.parse(f'{base}_FPHb.xml').getroot()
        self.types = Types(f'{base}.xml')
        self.byuid = {e.get('uid'): e for e in self.bd.iter() if e.get('uid') and e.get('class')}
        self.fpuid = {e.get('uid'): e for e in self.fp.iter() if e.get('uid') and e.get('class')}
        self.parent = {c: p for p in self.bd.iter() for c in p}
        # signals: term uid -> (signal, index)
        self.term_sig = {}
        for s in self.bd.iter():
            if s.get('class') == 'signal':
                terms = [t.get('uid') for t in s.find('termList')]
                for i, t in enumerate(terms):
                    self.term_sig[t] = (s, terms)
        # term uid -> owning node element
        self.term_owner = {}
        self.term_dco = {}
        for t in self.bd.iter():
            if t.get('class') == 'term':
                self.term_owner[t.get('uid')] = self.owner_node(t)
                d = t.find('dco')
                if d is not None and d.get('class') is None:
                    d = self.byuid.get(d.get('uid'), d)
                self.term_dco[t.get('uid')] = d

    def owner_node(self, term):
        e = self.parent.get(term)
        while e is not None:
            c = e.get('class')
            if c in NODES or (c and c not in ('term', 'dco') and e.find('termList') is not None
                              and e.tag != 'termList'):
                return e
            e = self.parent.get(e)
        return None

    def enclosing_struct(self, el):
        e = self.parent.get(el)
        while e is not None:
            if e.get('class') in STRUCTS:
                return e
            e = self.parent.get(e)
        return None

    def enclosing_diag(self, el):
        e = self.parent.get(el)
        while e is not None:
            if e.get('class') == 'diag':
                return e
            e = self.parent.get(e)
        return None

    # ---- naming -------------------------------------------------------------
    def fp_name(self, dco_uid):
        e = self.fpuid.get(dco_uid)
        if e is None:
            return None
        return label_text(e)

    def const_value(self, dco):
        td = dco.find('typeDesc')
        h = int(re.search(r'\d+', td.text).group()) if td is not None else None
        ty, lab, enums, fields = self.types.info(h) if h else ('?', None, [], [])
        cv = dco.find('ConstValue')
        return lab, decode_const(ty, cv.text if cv is not None else None, enums, fields, self.types), ty

    def node_name(self, node):
        if node is None:
            return '?'
        c = node.get('class')
        uid = node.get('uid')
        if c == 'prim':
            pi = node.find('.//primIndex')
            pi = int(pi.text) if pi is not None else -1
            return f'prim#{pi}[{uid}] {PRIMS.get(pi, "")}'.rstrip()
        if c == 'iUse':
            return f'subVI[{uid}] "{label_text(node.find("label"))}"'
        if c in ('propNode', 'invokeNode'):
            ref = label_text(node.find('label'))
            props = [p.text.strip('"') for p in node.iter('PropItemName')]
            meth = [p.text.strip('"') for p in node.iter('MethodName')]
            return f'{c}[{uid}] ref="{ref}" props={props}{meth}'
        if c == 'fPTerm':
            d = node.find('dco')
            nm = self.fp_name(d.get('uid')) if d is not None else None
            return f'FP[{uid}] "{nm or label_text(node)}"'
        if c == 'sRN':
            return f'constants[{uid}]'
        if c in STRUCTS:
            return f'{c}[{uid}]'
        return f'{c}[{uid}]'

    def term_name(self, tuid):
        """Describe a wire endpoint: node + terminal."""
        node = self.term_owner.get(tuid)
        dco = self.term_dco.get(tuid)
        if node is None and dco is None:
            fp = self.byuid.get(tuid)
            if fp is not None and fp.get('class') == 'fPTerm':
                d = fp.find('dco')
                td = fp.find('typeDesc')
                h = int(re.search(r'\d+', td.text).group()) if td is not None and td.text else None
                return f'FP[{tuid}] "{self.fp_name(d.get("uid")) if d is not None else label_text(fp)}"' + (f' <{self.types.short(h)}>' if h else '')
        dc = dco.get('class') if dco is not None else None
        td = dco.find('typeDesc') if dco is not None else None
        h = int(re.search(r'\d+', td.text).group()) if td is not None and td.text else None
        tinfo = self.types.short(h) if h else '?'
        if dc == 'bDConstDCO':
            lab, val, ty = self.const_value(dco)
            return f'CONST[{dco.get("uid")}] {ty} "{lab}" = {val}'
        if dc == 'parm':
            pidx = dco.findtext('parmIndex') or '0'
            return f'{self.node_name(node)} .p{pidx} <{tinfo}>'
        if dc == 'propItem':
            names = [p.text.strip('"') for p in dco.iter('PropItemName')]
            return f'{self.node_name(node)} .{names} <{tinfo}>'
        if dc == 'hGrowCItem':
            return f'{self.node_name(node)} .ref/err <{tinfo}>'
        if dc == 'iUseDCO':
            return f'{self.node_name(node)} .conn <{tinfo}>'
        if dc in ('lpTun', 'selTun', 'seqTun', 'caseSel', 'lSR', 'rSR', 'lCnt', 'lTst', 'innerLpTun'):
            st = (self.enclosing_struct(dco) if self.enclosing_struct(dco) is not None else node)
            return f'{dc}[{dco.get("uid")}]@{st.get("class")}[{st.get("uid")}] <{tinfo}>'
        if dc == 'fpDCO' or (node is not None and node.get('class') == 'fPTerm'):
            return f'{self.node_name(node)} <{tinfo}>'
        return f'{self.node_name(node)} .{dc}[{dco.get("uid") if dco is not None else "?"}] <{tinfo}>'

    def term_dir(self, term):
        f = int(term.findtext('objFlags') or 0)
        return 'in' if f & 0x8000 else 'out'

    # ---- structure listing --------------------------------------------------
    def frame_labels(self, sel):
        """case structure -> list of frame labels (best effort)."""
        n = len(sel.find('diagramList'))
        labels = [''] * n
        cs = sel.find('caseSelDCO')
        csuid = cs.get('uid') if cs is not None else None
        sel_type = None
        if csuid and csuid in self.byuid:
            td = self.byuid[csuid].find('typeDesc')
            if td is not None:
                sel_type = self.types.info(int(re.search(r'\d+', td.text).group()))
        enums = sel_type[2] if sel_type else []
        strs = [s.text for s in sel.findall('SelectStringArray/SL__arrayElement')]
        ranges = sel.find('SelectRangeArray32')
        if ranges is not None:
            for r in ranges:
                di = int(r.findtext('diagramIdx'))
                a, b = int(r.findtext('start')), int(r.findtext('end'))
                srt, ert = int(r.findtext('startRangeType')), int(r.findtext('endRangeType'))
                if enums and 0 <= a < len(enums):
                    lab = enums[a] if a == b else f'{enums[a]}..{enums[b]}'
                elif sel_type and sel_type[0] == 'String' and strs:
                    lab = repr(strs[a]) if a < len(strs) else f'str#{a}'
                elif sel_type and sel_type[0] == 'Boolean':
                    lab = str(bool(a))
                else:
                    lab = f'{a}' if a == b else f'{a}..{b}'
                    if srt == 3:
                        lab = 'OTHER'
                labels[di] = (labels[di] + ',' if labels[di] else '') + lab
        dflt = sel.findtext('SelectDefaultCase')
        if dflt is not None:
            di = int(dflt, 16)
            if di < n:
                labels[di] += ',Default'
        ss = label_text(sel.find('selString'))
        return labels, ss, (sel_type[0], sel_type[1], enums) if sel_type else None

    def dump(self, uid, depth=99, out=sys.stdout):
        el = self.byuid[uid]
        self._dump_struct(el, 0, depth, out)

    def _dump_struct(self, el, ind, depth, out):
        c = el.get('class')
        pad = '  ' * ind
        hdr = f'{pad}== {c}[{el.get("uid")}]'
        if c == 'select':
            labels, ss, st = self.frame_labels(el)
            hdr += f' selector={st}  visible-label={ss!r}'
        print(hdr, file=out)
        # tunnels / shift registers / selector
        for t in (el.find("termList") if el.find("termList") is not None else []):
            d = self.term_dco.get(t.get('uid'))
            if d is None:
                continue
            print(f'{pad}   {self.term_dir(t):3} {self.term_name(t.get("uid"))}'
                  f'  {self.wire_desc(t.get("uid"))}', file=out)
        dl = el.find('diagramList')
        if dl is None:
            return
        labels = self.frame_labels(el)[0] if c == 'select' else None
        for i, d in enumerate(dl):
            lab = f' "{labels[i]}"' if labels else ''
            print(f'{pad}-- frame {i} diag[{d.get("uid")}]{lab}', file=out)
            self._dump_diag(d, ind + 1, depth, out)

    def _dump_diag(self, d, ind, depth, out):
        pad = '  ' * ind
        nl = d.find('nodeList')
        if nl is None:
            return
        for n in nl:
            node = n if n.get('class') else self.byuid.get(n.get('uid'))
            if node is None:
                continue
            c = node.get('class')
            if c in STRUCTS:
                if ind < depth:
                    self._dump_struct(node, ind, depth, out)
                else:
                    print(f'{pad}== {c}[{node.get("uid")}] (collapsed)', file=out)
                continue
            if c == 'sRN':
                # constants container: print each constant with its sinks
                for t in (node.find("termList") if node.find("termList") is not None else []):
                    dco = self.term_dco.get(t.get('uid'))
                    if dco is not None and dco.get('class') == 'bDConstDCO':
                        print(f'{pad}{self.term_name(t.get("uid"))}  {self.wire_desc(t.get("uid"))}', file=out)
                continue
            print(f'{pad}{self.node_name(node)}', file=out)
            if c == 'fPTerm' and node.get('uid') in self.term_sig:
                print(f'{pad}   {"in" if int(node.findtext("objFlags") or 0) & 0x8000 else "out":3} FP  {self.wire_desc(node.get("uid"))}', file=out)
            for t in (node.find("termList") if node.find("termList") is not None else []):
                tu = t.get('uid')
                if tu not in self.term_sig:
                    continue
                dco = self.term_dco.get(tu)
                dc = dco.get('class') if dco is not None else ''
                tn = self.term_name(tu)
                tn = tn[tn.find(' .') + 1:] if ' .' in tn else tn.split(' ', 1)[-1]
                print(f'{pad}   {self.term_dir(t):3} {tn}  {self.wire_desc(tu)}', file=out)

    def wire_desc(self, tuid):
        if tuid not in self.term_sig:
            return '(unwired)'
        s, terms = self.term_sig[tuid]
        src = terms[0]
        if src == tuid:
            sinks = [self.term_name(t) for t in terms[1:]]
            return '-> ' + ' | '.join(sinks)
        return '<- ' + self.term_name(src)


if __name__ == '__main__':
    base = sys.argv[1].rstrip('/')
    prefix = base.split('/')[-1].upper()
    d = Diagram(f'{base}/{prefix}')
    depth = 99
    if '--depth' in sys.argv:
        depth = int(sys.argv[sys.argv.index('--depth') + 1])
    for uid in [a for a in sys.argv[2:] if a.isdigit()]:
        d.dump(uid, depth)
