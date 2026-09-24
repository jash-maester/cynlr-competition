import random
import struct

import pytest

from chase import protocol as p


def test_lengths():
    assert len(p.encode_position(1, 2)) == p.POS_LEN
    assert len(p.encode_config(200, 10.0)) == p.CFG_LEN
    assert len(p.encode_observation(p.Observation(1, 2, 3, 4, True, False))) == p.OBS_LEN


def test_layout_matches_manual():
    f = p.encode_position(0x01020304, -1)
    assert f[:3] == b"P\r\n" and f[-2:] == b"\r\n"
    assert f[3:7] == bytes([1, 2, 3, 4])  # big-endian i32
    assert f[7:11] == b"\xff\xff\xff\xff"
    c = p.encode_config(500, 100.0)
    assert c[:3] == b"C\r\n" and c[3:7] == struct.pack(">I", 500) and c[7:15] == struct.pack(">d", 100.0)


@pytest.mark.parametrize("order", ["big", "little"])
def test_observation_roundtrip(order):
    rng = random.Random(0)
    for _ in range(500):
        o = p.Observation(*(rng.randint(-2**31, 2**31 - 1) for _ in range(4)), rng.random() < 0.5, rng.random() < 0.5)
        assert p.decode_observation(p.encode_observation(o, order), order) == o


@pytest.mark.parametrize("order", ["big", "little"])
def test_command_roundtrip(order):
    assert p.decode_command(p.encode_position(-7, 99, order), order) == ("P", (-7, 99))
    mode, (s, z) = p.decode_command(p.encode_config(123, 42.5, order), order)
    assert mode == "C" and s == 123 and z == 42.5


def test_config_range_checks():
    with pytest.raises(ValueError):
        p.encode_config(99, 50)
    with pytest.raises(ValueError):
        p.encode_config(200, 100.1)


def test_framer_handles_split_and_crlf_inside_ints():
    # 3338 = 0x0D0A: CRLF bytes inside an integer field must not confuse the framer
    o1 = p.Observation(3338, 0x0D0A0D0A, -1, 7, True, True)
    o2 = p.Observation(5, 6, 7, 8, False, False)
    stream = p.encode_observation(o1) + p.encode_observation(o2)
    fr = p.ObsFramer()
    got = []
    for i in range(0, len(stream), 7):  # feed in odd-sized chunks
        got += fr.feed(stream[i : i + 7])
    assert got == [o1, o2] and fr.pending == 0


def test_framer_latest_drains():
    fr = p.ObsFramer()
    stream = b"".join(p.encode_observation(p.Observation(i, i, i, i, False, False)) for i in range(5))
    assert fr.latest(stream).gx == 4


def test_bad_terminator_raises():
    bad = bytearray(p.encode_observation(p.Observation(1, 2, 3, 4, False, False)))
    bad[-1] = 0
    with pytest.raises(p.ProtocolError):
        p.decode_observation(bytes(bad))


def test_cmd_framer_mixed_stream():
    stream = p.encode_position(1, 2) + p.encode_config(300, 20.0) + p.encode_position(3, 4)
    fr = p.CmdFramer()
    got = []
    for i in range(0, len(stream), 5):
        got += fr.feed(stream[i : i + 5])
    assert got == [("P", (1, 2)), ("C", (300, 20.0)), ("P", (3, 4))]
