"""LabVIEW primitive-id (heap `primIndex`) -> function name, for MP_RL_problem.vi (LabVIEW 2023).

Built by RE-2 from (a) prims that still carry a label ("Add", "Multiply", "Random Number (0-1)", "Not"),
(b) the auto-generated labels of constants wired to them (LabVIEW names a constant after the terminal it
was created from: "milliseconds to wait", "return elements? (F)", "max queue size (-1, unlimited)", ...),
(c) terminal counts / positions and the wiring context (see re/traces/L2.md, L3.md, L4.md).

Confidence:  OK = certain (label or unambiguous terminal name),  P = probable (arity + context),
             ? = guess (alternatives listed).  Use `bdnet.py --prims` to list every prim with its wiring.
"""
PRIMS = {
    3:   "Greater Than 0?",              # P  1in/1out on Array Size; enables Load when nfiles>0 (alt: Not Equal To 0?)
    6:   "?1in1out (case selector, L3)",  # ?  L3 only
    13:  "?1in1out (L4)",                 # ?  feeds And with Equal?(state, Error)
    14:  "Number To Decimal String",     # P  (number,width)->string into Concatenate (L3/L4 messages)
    18:  "Number To Fractional String",  # ?  4 in / 1 out into Concatenate
    26:  "String Length",                # ?  string -> number before TCP Write (L4)
    29:  "Not",                          # OK label
    34:  "Increment",                    # OK field '++' <- Increment(field '++') every tick
    35:  "Decrement",                    # OK Array Size-1 = Array Subset length from index 1
    37:  "Absolute Value",               # P  |diff| -> Error Graph / compare with tolerance
    41:  "To Long Integer (DBL->I32)",   # P  Total Counts(DBL) -> Decrement -> compare with index (alt: Round To Nearest)
    55:  "To Long Integer",              # P  DBL -> I32 before bundling into Position/Bounds clusters
    69:  "Boolean To (0,1)",             # P  Position-Error bool -> number added to Err_cnt
    94:  "And",                          # OK loop-stop = element AND NOT timed-out; Load enable = Auto? AND nfiles>0
    95:  "And",                          # ?  both 'in range?' outputs of In Range and Coerce -> Select (L3); (94 vs 95: one may be And, other Or/Xor)
    96:  "Or",                           # P  end-of-path = (fwd AND idx>last) OR (NOT fwd AND idx==0)
    103: "Add",                          # OK label
    104: "Subtract",                     # OK x - y (const labels x/y; Speed-100, index-step)
    105: "Multiply",                     # OK label
    106: "Divide",                       # OK x / y (/400, /2.0, /2.5, Err_cnt / ticks)
    109: "Equal? (string)",              # P  Index Array elem == "Received"
    110: "Greater? (or >=)",             # P  idx vs last index; Error%/100 vs 0.01 -> red text.  > vs >= unresolved
    112: "Equal? / Not Equal? (enum)",   # ?  state vs 'Error' enum (L3/L4)
    113: "Greater? (or >=)",             # P  |diff| vs tolerance -> Position Error; elapsed vs 30000 ms (L4)
    118: "In Range and Coerce",          # OK (upper, x, lower) -> coerced, in range?
    119: "String Subset",                # OK (string, offset, "length (rest)")
    131: "Tick Count (ms)",              # OK 0 in / 1 out, feeds Subtract with stored tick
    132: "Get Date/Time In Seconds",     # OK feeds Get Date/Time String
    135: "Random Number (0-1)",          # OK label
    136: "Select",                       # OK (t, s, f) e.g. text colours by Error% > 1%
    139: "Array Size",                   # OK size of fit array / seed array / file list
    140: "Get Date/Time String",         # OK "want seconds? (F)"
    160: "Type Cast",                    # P  (string, type const 0 / 0.0) -> number  (alt: Unflatten From String)
    162: "Cluster To Array",             # ?  cluster of 2 bools -> Or Array Elements
    165: "Wait (ms)",                    # OK "milliseconds to wait" (30 ms, L4)
    166: "Wait (ms) / Wait Until Next ms Multiple",  # ?  "milliseconds to wait" (50 ms, message loop); different id from 165
    193: "Build Path",                   # OK (base path, "name or relative path")
    201: "Current VI's Path",            # P  0 in / 1 out into Build Path (dead frame)
    212: "Or Array Elements",            # ?  -> Position Error (bool)
    313: "Wait on Notification",         # OK "timeout ms (wait forever: -1)"
    314: "Cancel Notification / Get Notifier Status",  # ?  3 in / 2 out, error merged
    315: "TCP Write",                    # OK (conn, data, "timeout ms (25000)") -> bytes written
    317: "TCP Read",                     # OK ("bytes to read", "mode (standard)", timeout)
    318: "TCP Listen",                   # OK ("TCP port", 500 ms timeout)
    385: "Open/Create/Replace File",     # OK "operation (0:open)"
    386: "Read from Binary File",        # OK Load path -> data array -> Seed Positions
    387: "Close File",                   # OK
    411: "Write to Binary File",         # OK Save path <- Seed Positions
    452: "List Folder",                  # P  (data folder) -> out1 = file names[] -> Array Size
    470: "Obtain Notifier",              # OK (name, create if not found?=F)
    471: "Release Notifier",             # P  "force destroy? (F)"=T, 3 in / 3 out
    473: "Send Notification",            # OK (notifier, "notification")
    474: "Dequeue Element",              # OK "timeout in ms (-1)" = 5, outputs element / timed out?
    479: "Obtain Queue",                 # OK (name, "max queue size (-1, unlimited)", element type)
    480: "Release Queue",                # P  3 in / 3 out, errors merged
    481: "Get Queue Status",             # OK "return elements? (F)" -> elements -> All Paths Traced
    483: "Lossy Enqueue Element",        # P  (queue, element, error) on a 5-deep queue with no consumer -> must be lossy (plain Enqueue would block)
}
# prim with no primIndex (primResID 1113, uid 1736): 1 in / 1 out, index -> boolean into Compound Arithmetic
#   most likely "Equal To 0?" (idx == 0 for the backward end-of-path test).

if __name__ == "__main__":
    for k, v in sorted(PRIMS.items()):
        print(k, v)
