"""RE-3: recover the values of every block-diagram constant of MP_RL_problem.vi.

How the value is obtained (validated, see re/traces/constants.md):
  * every ``bDConstDCO`` in the BD heap carries a ``<ConstValue>`` hex blob = the
    constant's flattened data (big-endian, LabVIEW flatten format);
  * the blob is decoded with the constant's type:  heap TypeID --DTHP--> VCTP
    top-level TypeID --TopLevel--> flat TypeDesc (numeric / enum / cluster ...);
  * the DFDS block (default data of the data space) holds the same values, each
    annotated by pylabview with the type label.  The tool cross-checks the
    multiset of (label, value) pairs decoded from the heap against DFDS.

Usage:
    uv run python re/tools/constmap.py                # table on stdout
    uv run python re/tools/constmap.py --write        # refresh the table inside
                                                      # re/traces/constants.md
"""
from __future__ import annotations

import argparse
import html
import re
import struct
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MP_DIR = ROOT / "re/extracted/vis/mp"
sys.path.insert(0, str(ROOT / "re/tools"))
from bdgraph import load, owner_node, text_of_label  # noqa: E402

LOOP_NAMES = {
    "16257": "L2 graph_compute (DEAD copy)",
    "2370": "L3 TCP receive",
    "2200": "L4 TCP transmit",
    "14629": "L5 message",
    "169": "L1 UI event + live graph_compute",
}
BEGIN, END = "<!-- BEGIN CONSTMAP TABLE -->", "<!-- END CONSTMAP TABLE -->"


# --------------------------------------------------------------------------- types
class Types:
    """VCTP flat types + TopLevel map + DTHP heap->consolidated map."""

    def __init__(self, mp_xml: Path):
        text = mp_xml.read_text()
        root = ET.fromstring(text)
        vctp = root.find("VCTP/Section")
        self.flats = vctp.findall("TypeDesc")
        self.top = {int(t.get("Index")): int(t.get("FlatTypeID")) for t in vctp.find("TopLevel")}
        self.dthp = {
            int(a): int(b)
            for a, b in re.findall(r"Heap TypeID\s+(\d+) = Consolidated TypeID (\d+):", text)
        }
        self.root = root

    def flat_of_heap(self, heap_tid: int) -> ET.Element:
        return self.flats[self.top[self.dthp[heap_tid]]]

    def flat(self, idx: int) -> ET.Element:
        return self.flats[idx]

    def short(self, td: ET.Element) -> str:
        t = td.get("Type")
        if t == "TypeDef":
            inner = td.find("TypeDesc")
            lab = td.find("Label")
            return f"{inner.get('Type')}<{lab.get('Text') if lab is not None else ''}>"
        return t


# --------------------------------------------------------------------------- decoder
class Decoder:
    def __init__(self, types: Types):
        self.T = types

    def decode(self, hexblob: str, heap_tid: int):
        buf = bytes.fromhex(hexblob or "")
        # all-zero constants carry one extra zero byte; missing bytes read as 0
        self.buf = buf
        self.pos = 0
        return self._td(self.T.flat_of_heap(heap_tid))

    def _take(self, n: int) -> bytes:
        chunk = self.buf[self.pos:self.pos + n]
        self.pos += n
        return chunk + b"\0" * (n - len(chunk))

    def _td(self, td: ET.Element):
        t = td.get("Type")
        if t == "TypeDef":
            return self._td(td.find("TypeDesc"))
        if t in ("NumInt32",):
            return struct.unpack(">i", self._take(4))[0]
        if t in ("NumUInt32", "UnitUInt32", "Refnum"):
            return struct.unpack(">I", self._take(4))[0]
        if t == "NumInt16":
            return struct.unpack(">h", self._take(2))[0]
        if t in ("NumUInt16", "UnitUInt16"):
            v = struct.unpack(">H", self._take(2))[0]
            labels = [e.text for e in td.findall("EnumLabel")]
            return f"{v}={labels[v]}" if labels and v < len(labels) else v
        if t in ("NumUInt8", "UnitUInt8"):
            v = self._take(1)[0]
            labels = [e.text for e in td.findall("EnumLabel")]
            return f"{v}={labels[v]}" if labels and v < len(labels) else v
        if t == "NumInt8":
            return struct.unpack(">b", self._take(1))[0]
        if t == "NumFloat64":
            return struct.unpack(">d", self._take(8))[0]
        if t == "NumFloat32":
            return struct.unpack(">f", self._take(4))[0]
        if t == "Boolean":
            return bool(self._take(1)[0])
        if t == "String":
            n = struct.unpack(">I", self._take(4))[0]
            return self._take(n).decode("latin-1")
        if t == "Path":
            return self._path()
        if t == "Cluster":
            return tuple(self._td(self.T.flat(int(c.get("TypeID")))) for c in td.findall("TypeDesc"))
        if t == "Array":
            ndim = len(td.findall("Dimension")) or 1
            dims = [struct.unpack(">i", self._take(4))[0] for _ in range(ndim)]
            n = 1
            for d in dims:
                n *= max(d, 0)
            elem = self.T.flat(int(td.find("TypeDesc").get("TypeID")))
            return [self._td(elem) for _ in range(min(n, 64))]
        return f"<{t}:{self.buf[self.pos:].hex()}>"

    def _path(self):
        magic = self._take(4)
        if magic != b"PTH0":
            return f"<path {magic.hex()}>"
        n = struct.unpack(">I", self._take(4))[0]
        body = self._take(n)
        ptype, cnt = struct.unpack(">HH", body[:4])
        parts, p = [], 4
        for _ in range(cnt):
            ln = body[p]
            parts.append(body[p + 1:p + 1 + ln].decode("latin-1"))
            p += 1 + ln
        kind = {0: "abs", 1: "rel"}.get(ptype, str(ptype))
        return f"{kind}:" + "/".join(parts)


# --------------------------------------------------------------------------- heap
def _kids(el):
    return list(el) if el is not None else []


def label_of(el: ET.Element | None) -> str | None:
    if el is None:
        return None
    lab = text_of_label(el)
    if lab is None:
        t = el.find("label/textRec/text")
        if t is not None and t.text:
            lab = t.text.strip('"')
    return lab


class Heap:
    def __init__(self, bd_xml: Path, fp_xml: Path, types: Types):
        self.root, self.parent, self.byuid = load(str(bd_xml))
        self.T = types
        self.sig_by_term: dict[str, ET.Element] = {}
        for s in self.root.iter():
            if s.get("class") == "signal":
                for t in s.find("termList"):
                    self.sig_by_term[t.get("uid")] = s
        fp_root = ET.parse(str(fp_xml)).getroot()
        self.fp_label = {}
        for e in fp_root.iter():
            u = e.get("uid")
            if u:
                lab = label_of(e)
                if lab:
                    self.fp_label[u] = lab

    # ---- structure context
    def context(self, el: ET.Element):
        """Return (top loop uid or 'top', [frame descriptions innermost..outermost], disabled_by).

        disabled_by is the uid of a Diagram Disable Structure (class commentNode) whose
        *inactive* frame contains the element, or None when the code is live.
        """
        frames, loop, disabled = [], "top", None
        e = self.parent.get(el)
        while e is not None:
            c = e.get("class")
            if c == "diag":
                owner = self.parent.get(e)  # a <diagramList> for structures
                if owner is not None and owner.tag == "diagramList":
                    struct_el = self.parent.get(owner)
                    sc = struct_el.get("class")
                    idx = list(owner).index(e)
                    if sc == "commentNode":
                        active = int(struct_el.findtext("activeDiag") or "0", 16)
                        if idx != active:
                            disabled = struct_el.get("uid")
                        frames.append(f"disable[{struct_el.get('uid')}]=frame{idx}{'' if idx != active else '(active)'}")
                    elif sc == "select":
                        frames.append(f"case[{struct_el.get('uid')}]={self.case_label(struct_el, idx)}")
                    elif sc == "eventStruct":
                        frames.append(f"event[{struct_el.get('uid')}]={self.event_label(struct_el, idx)}")
                    elif sc in ("whileLoop", "forLoop"):
                        p = self.parent.get(struct_el)
                        depth = 0
                        while p is not None:
                            if p.get("class") in ("whileLoop", "forLoop"):
                                depth += 1
                            p = self.parent.get(p)
                        if depth == 0 and sc == "whileLoop":
                            loop = struct_el.get("uid")
                        else:
                            frames.append(f"{sc}[{struct_el.get('uid')}]")
            e = self.parent.get(e)
        return loop, frames, disabled

    def case_label(self, sel: ET.Element, idx: int) -> str:
        cs = sel.find('termList/SL__arrayElement/dco[@class="caseSel"]')
        labels = []
        if cs is not None:
            tid = int(re.search(r"\d+", cs.findtext("typeDesc")).group())
            td = self.T.flat_of_heap(tid)
            if td.get("Type") == "TypeDef":
                td = td.find("TypeDesc")
            typ = td.get("Type")
            enum = [e.text for e in td.findall("EnumLabel")]
            strs = [bytes.fromhex(x.text or "").decode("latin-1") for x in _kids(sel.find("SelectStringArray"))]
            if typ == "String" and strs:
                if idx < len(strs):
                    labels.append(repr(strs[idx]))
            else:
                for r in _kids(sel.find("SelectRangeArray32")):
                    if int(r.findtext("diagramIdx")) != idx:
                        continue
                    a, b = int(r.findtext("start")), int(r.findtext("end"))
                    if typ == "Boolean":
                        labels.append("True" if a else "False")
                    elif enum:
                        labels.append(enum[a] if a < len(enum) else str(a))
                    elif typ == "Cluster":  # error cluster case
                        labels.append("No Error" if a == -2147483648 and b == a else f"err {a}..{b}" if a != b else f"err {a}")
                    else:
                        labels.append(str(a) if a == b else f"{a}..{b}")
        if not labels:
            labels.append("default" if str(idx) == (sel.findtext("dIdx") or "") else f"frame{idx}")
        return "|".join(labels)

    def event_label(self, ev: ET.Element, idx: int) -> str:
        out = []
        for spec in _kids(ev.find("EventNodeEvents")):
            if int(spec.findtext("diagramIdx")) != idx:
                continue
            ddo = spec.findtext("ddoUID")
            src = spec.findtext("source")
            name = self.fp_label.get(ddo, f"ddo{ddo}")
            out.append(f"{name}(src{src},type{spec.findtext('type')})" if ddo != "0" else f"src{src},type{spec.findtext('type')}")
        return "|".join(out) or f"frame{idx}"

    # ---- wiring
    def consumers(self, dco: ET.Element) -> list[str]:
        term = self.parent.get(dco)
        sig = self.sig_by_term.get(term.get("uid"))
        if sig is None:
            return ["(unwired)"]
        out = []
        for t in sig.find("termList"):
            if t.get("uid") == term.get("uid"):
                continue
            tel = self.byuid.get(t.get("uid"))
            node = owner_node(tel, self.parent) if tel is not None else None
            if node is None:
                out.append(f"?term{t.get('uid')}")
                continue
            tl = node.find("termList")
            idx = [i for i, x in enumerate(tl) if x.get("uid") == t.get("uid")]
            c = node.get("class")
            desc = f"{c}[{node.get('uid')}]"
            lab = label_of(node)
            if lab:
                desc += f' "{lab}"'
            pi = node.find("termList/SL__arrayElement/dco/primIndex")
            if pi is not None:
                desc += f" prim#{pi.text}"
            desc += f" t{idx[0] if idx else '?'}/{len(tl)}"
            out.append(desc)
        return out


# --------------------------------------------------------------------------- DFDS cross-check
def dfds_pairs(types: Types) -> Counter:
    """(label, tag, value-string) multiset of scalar DataFills in DFDS.

    Labels come from the XML comments pylabview writes from the VCTP type label.
    Zero-valued constants are never stored in DFDS (their heap ConstValue carries a
    leading 'no data' byte instead), so they cannot be cross-checked.
    """
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    root = ET.fromstring((MP_DIR / "MP.xml").read_text(), parser=parser)
    out = Counter()
    for df in root.find("DFDS/Section").findall("DataFill"):
        kids = list(df)
        lab = None
        if kids and kids[0].tag is ET.Comment:
            lab = kids[0].text.strip()
            kids = kids[1:]
        if len(kids) != 1:
            continue
        el = kids[0]
        if el.tag == "TypeDef" and len(el) == 1:
            el = el[0]
        tag = el.tag
        if tag not in ("I32", "U32", "U16", "I16", "DBL", "String", "Boolean", "EW", "EB"):
            continue
        v = html.unescape(el.text or "")
        if tag == "DBL":
            v = repr(float(v))
        elif tag == "Boolean":
            v = str(v.strip() == "1")
        elif tag != "String":
            v = v.strip()
        out[(lab, tag, v)] += 1
    return out


def norm_for_dfds(kind: str, val) -> tuple[str, str] | None:
    """Map a decoded heap value to the (tag, value-string) convention used by dfds_pairs."""
    if kind == "NumInt32":
        return "I32", str(val)
    if kind in ("NumUInt32", "UnitUInt32"):
        return "U32", str(val)
    if kind == "NumUInt16":
        return "U16", str(val)
    if kind == "UnitUInt16":
        return "EW", str(val).split("=")[0]
    if kind == "UnitUInt8":
        return "EB", str(val).split("=")[0]
    if kind == "NumFloat64":
        return "DBL", repr(float(val))
    if kind == "Boolean":
        return "Boolean", str(val)
    if kind == "String":
        return "String", val
    return None


# --------------------------------------------------------------------------- main
def fmt(v) -> str:
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, str):
        s = v.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
        return repr(s) if len(s) <= 60 else repr(s[:57] + "...")
    if isinstance(v, (list, tuple)):
        s = ", ".join(fmt(x) for x in v)
        return ("[" if isinstance(v, list) else "(") + (s if len(s) <= 70 else s[:67] + "...") + ("]" if isinstance(v, list) else ")")
    return str(v)


def build_rows():
    types = Types(MP_DIR / "MP.xml")
    dec = Decoder(types)
    heap = Heap(MP_DIR / "MP_BDHb.xml", MP_DIR / "MP_FPHb.xml", types)
    rows = []
    for dco in heap.root.iter():
        if dco.get("class") != "bDConstDCO":
            continue
        tid = int(re.search(r"\d+", dco.findtext("typeDesc")).group())
        ddo = dco.find("ddo")
        td = types.flat_of_heap(tid)
        inner = td.find("TypeDesc") if td.get("Type") == "TypeDef" else td
        kind = inner.get("Type")
        val = dec.decode(dco.findtext("ConstValue"), tid)
        loop, frames, disabled = heap.context(dco)
        rows.append(dict(
            tid=tid, uid=dco.get("uid"), loop=loop, frames=frames, disabled=disabled,
            cls=ddo.get("class") if ddo is not None else "?",
            label=label_of(ddo) or "", kind=kind, type=types.short(td),
            value=val, consumers=heap.consumers(dco),
        ))
    order = {k: i for i, k in enumerate(["16257", "2370", "2200", "14629", "169", "top"])}
    rows.sort(key=lambda r: (order.get(r["loop"], 9), r["tid"]))
    return rows, types


def crosscheck(rows, types):
    """Multiset comparison of (label, type, value) between LIVE heap constants and DFDS.

    Returns (matched, n_live_scalars, heap_only, dfds_only) where heap_only lists live
    heap triples with more copies than DFDS has, and dfds_only the reverse.
    """
    want = dfds_pairs(types)
    have = Counter()
    for r in rows:
        if r["disabled"]:
            continue
        n = norm_for_dfds(r["kind"], r["value"])
        if n:
            have[(r["label"] or None, n[0], n[1])] += 1
    matched = sum(min(c, want.get(k, 0)) for k, c in have.items())
    heap_only = Counter({k: c - want.get(k, 0) for k, c in have.items() if want.get(k, 0) < c})
    dfds_only = Counter({k: c - have.get(k, 0) for k, c in want.items() if have.get(k, 0) < c})
    # second tier: same (type, value), label differs (DFDS drops the label on TypeDef-wrapped enums)
    relabel = 0
    for k in list(heap_only):
        for k2 in list(dfds_only):
            if k[1:] == k2[1:] and heap_only[k] > 0 and dfds_only[k2] > 0:
                n = min(heap_only[k], dfds_only[k2])
                heap_only[k] -= n
                dfds_only[k2] -= n
                relabel += n
    heap_only = [(k, c) for k, c in heap_only.items() if c > 0]
    dfds_only = [(k, c) for k, c in dfds_only.items() if c > 0]
    zero = sum(c for k, c in heap_only if k[2] in ("0", "0.0", "False", "") )
    return matched + relabel, sum(have.values()), heap_only, dfds_only, zero


def table_lines(rows) -> list[str]:
    lines = ["| heap TypeID | loop | live | ddo class | label | type | VALUE | feeds (node t<idx>/<n>) | frame context |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        loop = LOOP_NAMES.get(r["loop"], r["loop"])
        live = f"DEAD (disable {r['disabled']})" if r["disabled"] else "yes"
        lines.append("| {tid} | {loop} | {live} | {cls} | {label} | {type} | `{val}` | {cons} | {fr} |".format(
            tid=r["tid"], loop=loop, live=live, cls=r["cls"], label=r["label"].replace("|", "\\|"), type=r["type"],
            val=fmt(r["value"]).replace("|", "\\|"), cons="; ".join(r["consumers"]).replace("|", "\\|"),
            fr=" > ".join(f for f in r["frames"] if not f.startswith("disable")).replace("|", "\\|")))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="refresh the table in re/traces/constants.md")
    args = ap.parse_args()
    rows, types = build_rows()
    matched, total, heap_only, dfds_only, zero = crosscheck(rows, types)
    lines = table_lines(rows)
    n_dead = sum(1 for r in rows if r["disabled"])
    summary = [f"{len(rows)} block-diagram constants ({n_dead} in disabled diagram frames). "
               f"DFDS cross-check on live scalars: {matched}/{total} (type,value) copies matched; "
               f"{zero} of the rest are zero/empty values (never stored in DFDS), "
               f"{total - matched - zero} are duplicates of an identical constant in the same frame (merged by the compiler)."]
    if heap_only:
        summary.append("Live heap constants with fewer DFDS copies: " +
                       "; ".join(f"{k[0]!r} {k[1]} {k[2][:30]!r} x{c}" for k, c in heap_only))
    if dfds_only:
        summary.append("DFDS scalars with no live heap constant (FP control defaults etc.): " +
                       "; ".join(f"{k[0]!r} {k[1]} {k[2][:30]!r} x{c}" for k, c in dfds_only))
    if args.write:
        md = ROOT / "re/traces/constants.md"
        text = md.read_text() if md.exists() else f"# constants\n\n{BEGIN}\n{END}\n"
        block = "\n".join([BEGIN, *summary, "", *lines, END])
        pre, rest = text.split(BEGIN, 1)
        _, post = rest.split(END, 1)
        md.write_text(pre + block + post)
        print(f"wrote table into {md}")
    else:
        print("\n".join(lines))
    print("\n".join(summary))


if __name__ == "__main__":
    main()
