"""Netlist / structure-tree view of a pylabview BDHb block-diagram XML.

Usage (from repo root):
  uv run python re/tools/bdnet.py re/extracted/vis/mp/MP_BDHb.xml --fp re/extracted/vis/mp/MP_FPHb.xml --tree
  uv run python re/tools/bdnet.py ... --frame 315            # netlist of one diag frame (recursive)
  uv run python re/tools/bdnet.py ... --node 1563            # one node and its wires
  uv run python re/tools/bdnet.py ... --consts               # every diagram constant with its value
  uv run python re/tools/bdnet.py ... --check                # signal source/sink sanity report

Facts about the XML encoding this relies on (verified on MP_BDHb.xml):
  * Elements carrying a `class` attribute are objects; bare `<dco uid=.../>` are references.
  * A wire is class="signal"; its termList lists the term uids it joins.
  * A terminal is class="term" (or class="fPTerm" for a front-panel terminal). Its `dco` child says
    what it belongs to: parm (primitive), iUseDCO (subVI), propItem/hGrowCItem (property node),
    bDConstDCO (constant), lpTun/selTun/lSR/rSR/caseSel/lCnt/seqTun/commentTun (structure border).
  * dco objFlags bit0 set  => the terminal is an OUTPUT (data source).  termBounds=(top,left,bottom,right).
  * Constants keep their value inline in <ConstValue> (big-endian hex).
  * Structures: whileLoop / forLoop / select (case) / eventStruct / sequence / commentNode
    (= Diagram Disable or Conditional Disable structure).  Their sub-diagrams are the `diag` children
    of diagramList.  Nodes that were compiled carry <clumpNum>; nodes inside a *disabled* frame (or
    otherwise dead code) do not.  We use that as the liveness oracle.
"""
from __future__ import annotations

import argparse
import struct
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from prims import PRIMS  # primIndex -> name
except Exception:  # pragma: no cover
    PRIMS = {}

STRUCTS = {"whileLoop", "forLoop", "select", "eventStruct", "sequence", "commentNode"}
# every class that owns a termList and is a diagram node (not a structure-border dco, not sRN/signal)
NODES = STRUCTS | {
    "prim", "iUse", "propNode", "invokeNode", "aBuild", "aIndx", "concat", "cpdArith", "subset",
    "mux", "demux", "nMux", "mergeErrors", "ctlRefConst", "eventDataNode", "hiddenFBNode",
    "slaveFBInputNode", "sLoc",
}
# structure-border dcos.  value: how the OUTER terminal (owned by the structure) behaves:
#   'flag' -> outer is a source iff dco objFlags bit0 (output tunnel); inner terminals are the opposite
#   'sink' / 'src' -> fixed
TUNNEL_DCO = {"lpTun": "flag", "innerLpTun": "flag", "selTun": "flag", "commentTun": "flag", "seqTun": "flag",
              "eventDynDCO": "flag",
              # fixed (outer_dir, inner_dir): outer terminal is owned by the structure, inner by a frame's sRN
              "lSR": (0, 1), "rSR": (1, 0), "caseSel": (0, 1), "lCnt": (1, 1), "lMax": (0, 0), "lTst": (0, 0),
              "eventTimeOut": (0, 0)}
FEEDBACK_DIR = {"leftFeedback": 1, "initFeedback": 0, "rightFeedback": 0}  # feedback-node terminals by dco class
STATE_ENUM = ["init", "Exit", "Error", "event", "graph_compute"]  # from MP.xml EnumLabel (UInt16)


def _text(el):
    t = el.find("textRec/text")
    return t.text.strip('"') if t is not None and t.text else None


def label_of(el):
    """First label text on a node / structure / constant."""
    if el is None:
        return None
    lab = el.find("label")
    if lab is not None and lab.get("class") in ("label", "multiLabel"):
        t = _text(lab)
        if t:
            return t
    pl = el.find("partsList")
    if pl is not None:
        for p in pl:
            if p.get("class") in ("label", "multiLabel") and p.findtext("partID") == "16":
                t = _text(p)
                if t:
                    return t
    return None


class Model:
    def __init__(self, bd_path, fp_path=None):
        self.root = ET.parse(bd_path).getroot()
        self.parent = {}
        for p in self.root.iter():
            for c in p:
                self.parent[c] = p
        self.byuid = {e.get("uid"): e for e in self.root.iter() if e.get("uid") and e.get("class")}
        self.fp_names = {}
        self.fp_indicator = {}
        if fp_path:
            fp = ET.parse(fp_path).getroot()
            for e in fp.iter():
                if e.get("class") == "fPDCO":
                    ddo = e.find("ddo")
                    name = label_of(ddo) if ddo is not None else None
                    self.fp_names[e.get("uid")] = (name or "?", ddo.get("class") if ddo is not None else "?")
                    self.fp_indicator[e.get("uid")] = bool(int(e.findtext("objFlags") or 0) & 1)
        self._index_terms()
        self._index_signals()
        self._resolve_directions()

    # ---------- terms ----------
    def _index_terms(self):
        self.terms = {}          # term uid -> element
        self.term_owner = {}     # term uid -> owning node element (or None)
        self.term_dco = {}       # term uid -> dco element (the object, not the ref)
        self.tunnel_terms = defaultdict(list)  # tunnel dco uid -> [term uids]
        for e in self.root.iter():
            c = e.get("class")
            if c not in ("term", "fPTerm"):
                continue
            u = e.get("uid")
            self.terms[u] = e
            d = e.find("dco")
            dco = None
            if d is not None:
                dco = d if d.get("class") else self.byuid.get(d.get("uid"))
            self.term_dco[u] = dco
            if dco is not None and dco.get("class") in TUNNEL_DCO:
                self.tunnel_terms[dco.get("uid")].append(u)
            # owner
            p = self.parent.get(e)
            while p is not None and p.get("class") not in NODES and p.get("class") != "sRN":
                p = self.parent.get(p)
            self.term_owner[u] = p

    def _index_signals(self):
        self.signals = {}
        self.term_signals = defaultdict(list)
        for e in self.root.iter():
            if e.get("class") == "signal":
                ts = [t.get("uid") for t in e.find("termList")]
                self.signals[e.get("uid")] = ts
                for t in ts:
                    self.term_signals[t].append(e.get("uid"))

    def _resolve_directions(self):
        """1 = source (drives the wire), 0 = sink, None = unknown."""
        self.dir = {}
        for u, t in self.terms.items():
            dco = self.term_dco[u]
            c = dco.get("class") if dco is not None else None
            owner = self.term_owner.get(u)
            if t.get("class") == "fPTerm":
                ref = t.find("dco").get("uid")
                self.dir[u] = 0 if self.fp_indicator.get(ref, False) else 1
            elif c == "bDConstDCO":
                self.dir[u] = 1
            elif c in TUNNEL_DCO:
                rule = TUNNEL_DCO[c]
                fl = int(dco.findtext("objFlags") or 0)
                is_outer = owner is not None and owner.get("class") in STRUCTS
                if rule == "flag":
                    outer_is_src = fl & 1 == 1
                    self.dir[u] = 1 if (outer_is_src == is_outer) else 0
                else:
                    self.dir[u] = rule[0] if is_outer else rule[1]
            elif c in FEEDBACK_DIR:
                self.dir[u] = FEEDBACK_DIR[c]
            elif c == "nmxDCO":
                # Bundle/Unbundle (By Name), Event Data Node: here the TERM flag 0x8000 marks an input
                # (verified: constants feed the 0x8000 terminals of Bundle By Name; Unbundle elements lack it)
                self.dir[u] = 0 if int(t.findtext("objFlags") or 0) & 0x8000 else 1
            elif dco is not None:
                fl = int(dco.findtext("objFlags") or 0)
                self.dir[u] = 1 if fl & 1 else 0
            else:
                self.dir[u] = None
        # iterate: a signal has exactly one source
        changed = True
        while changed:
            changed = False
            for s, ts in self.signals.items():
                known_src = [t for t in ts if self.dir.get(t) == 1]
                unknown = [t for t in ts if self.dir.get(t) is None]
                if len(known_src) == 1 and unknown:
                    for t in unknown:
                        self.dir[t] = 0
                    changed = True
                elif not known_src and len(unknown) == 1:
                    self.dir[unknown[0]] = 1
                    changed = True
            # tunnel: a tunnel has exactly one sink side... (shift registers: lSR inner=src, outer=sink)
            for dco_uid, ts in self.tunnel_terms.items():
                d = [self.dir.get(t) for t in ts]
                if len(ts) == 2 and d.count(None) == 1 and d.count(1) + d.count(0) == 1:
                    i = d.index(None)
                    self.dir[ts[i]] = 0 if d[1 - i] == 1 else 1
                    changed = True

    # ---------- naming ----------
    def frame_of(self, el):
        p = self.parent.get(el)
        while p is not None and p.get("class") != "diag":
            p = self.parent.get(p)
        return p

    def struct_of(self, el):
        p = self.parent.get(el)
        while p is not None and p.get("class") not in STRUCTS:
            p = self.parent.get(p)
        return p

    def const_value(self, dco):
        ddo = dco.find("ddo")
        cv = dco.findtext("ConstValue")
        cls = ddo.get("class") if ddo is not None else "?"
        val = None
        if cv:
            raw = bytes.fromhex(cv)
            if cls == "stdNum":
                fmt = None
                for p in ddo.iter():
                    if p.get("class") == "numLabel":
                        fmt = p.findtext("format")
                if len(raw) == 8:
                    val = struct.unpack(">d", raw)[0]
                elif len(raw) == 4:
                    if fmt and "g" in fmt and "%.0f" not in fmt and "d" not in fmt:
                        val = struct.unpack(">f", raw)[0]
                    else:
                        val = struct.unpack(">i", raw)[0]
                elif len(raw) == 2:
                    val = struct.unpack(">h", raw)[0]
                elif len(raw) == 1:
                    val = raw[0]
                else:
                    val = cv
            elif cls == "stdBool":
                val = bool(raw[-1]) if raw else cv
            elif cls == "stdRing":
                val = f"ring#{int.from_bytes(raw, 'big')}"
            else:
                val = cv
        else:
            # strings / paths keep their text in a label part (partID 11) or in the ddo text parts
            texts = []
            if ddo is not None:
                for p in ddo.iter():
                    if p.get("class") in ("label", "multiLabel") and p.findtext("partID") != "16":
                        t = _text(p)
                        if t is not None:
                            texts.append(t)
            val = ("str:" + "|".join(texts)) if texts else f"<{cls}>"
        return cls, val

    def node_name(self, node):
        c = node.get("class")
        u = node.get("uid")
        if c == "prim":
            pi = node.findtext("termList/SL__arrayElement/dco/primIndex")
            name = PRIMS.get(int(pi), None) if pi else None
            lab = label_of(node)
            return f"prim#{pi}:{name or lab or '?'}[{u}]"
        if c == "iUse":
            return f"subVI:{label_of(node)}[{u}]"
        if c in ("propNode", "invokeNode"):
            props = [pi.findtext("PropItemName") or pi.findtext("MethodName") or "?" for pi in node.iter() if pi.get("class") in ("propItemInfo", "invokeItem")]
            return f"{c}:{label_of(node)}.{'/'.join(props)}[{u}]"
        if c in STRUCTS:
            return f"{c}[{u}]"
        lab = label_of(node)
        return f"{c}[{u}]" + (f'"{lab}"' if lab else "")

    def term_name(self, tu):
        """'Owner[uid].port' for a terminal."""
        t = self.terms[tu]
        dco = self.term_dco[tu]
        c = dco.get("class") if dco is not None else None
        if t.get("class") == "fPTerm":
            ref = t.find("dco").get("uid")
            name, cls = self.fp_names.get(ref, ("?", "?"))
            return f'FP:"{name}"({cls})[{tu}]'
        if c == "bDConstDCO":
            cls, val = self.const_value(dco)
            lab = label_of(dco.find("ddo")) or ""
            return f"const:{val}" + (f'"{lab}"' if lab else "") + f"[{dco.get('uid')}]"
        if c in TUNNEL_DCO:
            st = self.term_owner.get(tu)
            side = "in" if self.dir.get(tu) == 0 else "out" if self.dir.get(tu) == 1 else "?"
            return f"{c}[{dco.get('uid')}]@{st.get('class') if st is not None else '?'}[{st.get('uid') if st is not None else '?'}].{side}{tu}"
        owner = self.term_owner.get(tu)
        if owner is None:
            return f"?term[{tu}]"
        port = self.port_name(owner, tu)
        return f"{self.node_name(owner)}.{port}"

    def port_name(self, node, tu):
        dco = self.term_dco[tu]
        c = node.get("class")
        if c == "iUse":
            return f"p{dco.findtext('paramIdx') or '0'}"
        if c in ("propNode", "invokeNode"):
            if dco.get("class") in ("propItem", "invokeItem"):
                names = [pi.findtext("PropItemName") or pi.findtext("MethodName") or "?" for pi in dco.iter() if pi.get("class") in ("propItemInfo", "invokeItem")]
                return "/".join(names) + (".rd" if self.dir.get(tu) == 1 else ".wr")
            fl = int(dco.findtext("objFlags") or 0)
            tb = dco.findtext("termBounds") or ""
            top = int(tb.strip("()").split(",")[0]) if tb else 0
            return ("ref" if top < 0 else "err") + ("_out" if fl & 1 else "_in")
        if c == "eventDataNode":
            i = dco.findtext("i") or "0"
            return f"data{i}"
        if c in ("nMux", "mux", "demux") and dco is not None and dco.get("class") in ("nmxDCO", "mxDCO"):
            # Bundle/Unbundle (By Name): element terminals carry the cluster field index `i`
            i = dco.findtext("i")
            agg = node.find("dcoAgg")
            if agg is not None and agg.get("uid") == dco.get("uid"):
                return "cluster_in" if self.dir.get(tu) == 0 else "cluster_out"
            if i is not None:
                return f"f{i}"
        # generic: order by termBounds
        terms = [x for x in node.find("termList")] if node.find("termList") is not None else []
        ins, outs = [], []
        for x in terms:
            xu = x.get("uid")
            d = self.term_dco.get(xu)
            tb = (d.findtext("termBounds") if d is not None else None) or "(0,0,0,0)"
            top, left, *_ = [int(v) for v in tb.strip("()").split(",")]
            (outs if self.dir.get(xu) == 1 else ins).append((top, left, xu))
        ins.sort(); outs.sort()
        for i, (_, _, xu) in enumerate(ins):
            if xu == tu:
                return f"in{i}"
        for i, (_, _, xu) in enumerate(outs):
            if xu == tu:
                return f"out{i}"
        return f"t{tu}"

    # ---------- structure metadata ----------
    def frame_labels(self, st):
        """List of (frame uid, label) for a structure."""
        frames = [d for d in st.find("diagramList")] if st.find("diagramList") is not None else []
        c = st.get("class")
        labels = {}
        if c == "select":
            strs = [s.text.strip('"') if s.text else "" for s in st.findall("SelectStringArray/SL__arrayElement")]
            sel = st.find("caseSelDCO")
            seltype = None
            if sel is not None:
                seldco = self.byuid.get(sel.get("uid"))
            for r in st.findall("SelectRangeArray32/SL__arrayElement"):
                di = int(r.findtext("diagramIdx"))
                a, b = r.findtext("start"), r.findtext("end")
                labels.setdefault(di, []).append(a if a == b else f"{a}..{b}")
            for i, s in enumerate(strs):
                labels.setdefault(i, []).append(repr(s))
            shown = st.findtext("selString/textRec/text") or ""
            dIdx = st.findtext("dIdx")
        elif c == "eventStruct":
            for es in st.findall("EventNodeEvents/SL__arrayElement"):
                di = int(es.findtext("diagramIdx"))
                src = es.findtext("source")
                typ = int(es.findtext("type"))
                ddo = es.findtext("ddoUID")
                name = self.fp_names.get(ddo, ("?",))[0] if ddo and ddo != "0" else ""
                labels.setdefault(di, []).append(f"src{src}/type0x{typ & 0xffffffff:x}" + (f' "{name}"' if name else ""))
        elif c == "commentNode":
            for i, d in enumerate(frames):
                labels.setdefault(i, []).append("LIVE" if self.frame_live(d) else "dead")
            shown = st.findtext("selString/textRec/text")
            dIdx = st.findtext("dIdx") or st.findtext("activeDiag")
        out = []
        for i, d in enumerate(frames):
            out.append((d.get("uid"), ",".join(labels.get(i, ["?"]))))
        return out

    def frame_live(self, frame):
        """A frame is live if it contains at least one compiled node (clumpNum)."""
        n_with = n_without = 0
        for e in frame.iter():
            if e.get("class") in NODES:
                if e.find("clumpNum") is not None:
                    n_with += 1
                else:
                    n_without += 1
        return n_with > 0

    def tree(self, el=None, depth=0, out=None):
        out = [] if out is None else out
        el = self.root if el is None else el
        for e in el:
            c = e.get("class")
            if c in STRUCTS:
                live = "" if e.find("clumpNum") is not None or c == "commentNode" else "  (NO clumpNum => dead)"
                out.append("  " * depth + f"[{c} {e.get('uid')}] {label_of(e) or ''}{live}")
                for fu, lab in self.frame_labels(e):
                    out.append("  " * depth + f"  <frame {fu}> {lab}")
                    self.tree(self.byuid[fu], depth + 2, out)
            elif c == "diag":
                self.tree(e, depth, out)
            elif c in NODES:
                out.append("  " * depth + self.node_name(e))
                # do not descend
            else:
                self.tree(e, depth, out)
        return out

    # ---------- netlist ----------
    def node_terms(self, node):
        tl = node.find("termList")
        return [t.get("uid") for t in tl] if tl is not None else []

    def wire_desc(self, tu):
        """For a sink: 'port <- source'; for a source: 'port -> [sinks]'."""
        sigs = self.term_signals.get(tu, [])
        if not sigs:
            return None
        others = []
        for s in sigs:
            for x in self.signals[s]:
                if x != tu:
                    others.append(x)
        if self.dir.get(tu) == 1:
            return "-> " + ", ".join(self.term_name(x) for x in others)
        srcs = [x for x in others if self.dir.get(x) == 1]
        return "<- " + ", ".join(self.term_name(x) for x in (srcs or others))

    def node_lines(self, node, depth=0):
        out = ["  " * depth + self.node_name(node) + (" *dead*" if node.find("clumpNum") is None and node.get("class") not in STRUCTS | {"commentNode"} else "")]
        for tu in self.node_terms(node):
            w = self.wire_desc(tu)
            if w:
                out.append("  " * depth + f"    .{self.port_name(node, tu)} {w}")
        return out

    def frame_netlist(self, frame_uid, depth=0, out=None):
        out = [] if out is None else out
        frame = self.byuid[frame_uid]
        # constants / FP terminals live in nodeList/sRN
        for e in frame.iter():
            if e.get("class") == "sRN" and self.frame_of(e) is frame:
                for t in e.find("termList"):
                    tu = t.get("uid")
                    w = self.wire_desc(tu)
                    if w:
                        out.append("  " * depth + f"{self.term_name(tu)} {w}")
        zp = frame.find("zPlaneList")
        if zp is None:
            return out
        for e in zp:
            c = e.get("class")
            if c in STRUCTS:
                out.append("  " * depth + f"[{c} {e.get('uid')}] {label_of(e) or ''}")
                # border terminals
                for tu in self.node_terms(e):
                    w = self.wire_desc(tu)
                    if w:
                        out.append("  " * depth + f"    {self.term_name(tu)} {w}")
                for fu, lab in self.frame_labels(e):
                    out.append("  " * depth + f"  <frame {fu}> {lab}")
                    self.frame_netlist(fu, depth + 2, out)
            elif c in NODES:
                out.extend(self.node_lines(e, depth))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bd")
    ap.add_argument("--fp")
    ap.add_argument("--tree", action="store_true")
    ap.add_argument("--frame")
    ap.add_argument("--node")
    ap.add_argument("--shallow", help="netlist of a frame's direct nodes only (structures shown as a line)")
    ap.add_argument("--consts", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--prims", action="store_true")
    a = ap.parse_args()
    m = Model(a.bd, a.fp)
    if a.tree:
        print("\n".join(m.tree()))
    if a.frame:
        print("\n".join(m.frame_netlist(a.frame)))
    if a.node:
        print("\n".join(m.node_lines(m.byuid[a.node])))
    if a.shallow:
        frame = m.byuid[a.shallow]
        for e in frame.iter():
            if e.get("class") == "sRN" and m.frame_of(e) is frame:
                for t in e.find("termList"):
                    w = m.wire_desc(t.get("uid"))
                    if w:
                        print(f"{m.term_name(t.get('uid'))} {w}")
        for e in frame.find("zPlaneList"):
            if e.get("class") in STRUCTS:
                print(f"[{e.get('class')} {e.get('uid')}] (not expanded)")
                for tu in m.node_terms(e):
                    w = m.wire_desc(tu)
                    if w:
                        print(f"    {m.term_name(tu)} {w}")
            elif e.get("class") in NODES:
                print("\n".join(m.node_lines(e)))
    if a.consts:
        for e in m.root.iter():
            if e.get("class") == "bDConstDCO":
                cls, val = m.const_value(e)
                lab = label_of(e.find("ddo")) or ""
                fr = m.frame_of(e)
                print(f"{e.get('uid'):>6} {cls:10} {val!r:24} {lab!r:40} frame {fr.get('uid') if fr is not None else '?'}")
    if a.prims:
        # per primIndex: occurrences, labels, arity, and up to 2 wiring examples -> helps fill prims.py
        groups = defaultdict(list)
        for e in m.root.iter():
            if e.get("class") == "prim":
                pi = e.findtext("termList/SL__arrayElement/dco/primIndex")
                groups[int(pi) if pi else -1].append(e)
        for pi in sorted(groups):
            nodes = groups[pi]
            labs = sorted({label_of(n) for n in nodes if label_of(n)})
            n_in = sum(1 for t in m.node_terms(nodes[0]) if m.dir.get(t) == 0)
            n_out = sum(1 for t in m.node_terms(nodes[0]) if m.dir.get(t) == 1)
            print(f"prim#{pi}: x{len(nodes)} in={n_in} out={n_out} name={PRIMS.get(pi, '?')} labels={labs}")
            for n in nodes[:2]:
                for line in m.node_lines(n, 1)[1:]:
                    print(line)
    if a.check:
        bad = 0
        for s, ts in m.signals.items():
            n = sum(1 for t in ts if m.dir.get(t) == 1)
            unk = sum(1 for t in ts if m.dir.get(t) is None)
            if n != 1 or unk:
                bad += 1
                print(f"signal {s}: sources={n} unknown={unk}: " + " | ".join(m.term_name(t) + f"(d={m.dir.get(t)})" for t in ts))
        print(f"{len(m.signals)} signals, {bad} inconsistent")


if __name__ == "__main__":
    main()
