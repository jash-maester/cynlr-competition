"""SIM-4 tests: profile file loads, sampling stays within ranges, ideal is deterministic."""
from __future__ import annotations

from dataclasses import fields

import numpy as np
import pytest

from chase.sim.timing import (
    BOOL_FIELDS,
    FIELD_NAMES,
    PROFILE_EXTRA_KEYS,
    TimingParams,
    load_profiles,
    sample_timing,
    timing_to_arrays,
)

PROFILE_NAMES = ("ideal", "nominal", "vm", "harsh", "ood")


@pytest.fixture(scope="module")
def profiles():
    return load_profiles("configs/sim_profiles.yaml")


def test_profile_file_loads_all_profiles(profiles):
    assert set(PROFILE_NAMES) <= set(profiles)
    for name in PROFILE_NAMES:
        p = profiles[name]
        assert set(FIELD_NAMES) <= set(p), f"{name}: missing {set(FIELD_NAMES) - set(p)}"
        assert set(p) - set(FIELD_NAMES) <= PROFILE_EXTRA_KEYS
        tp = sample_timing(np.random.default_rng(0), p)
        assert isinstance(tp, TimingParams)
        assert isinstance(tp.junction_extra_ticks, int)
        for f in fields(TimingParams):
            v = getattr(tp, f.name)
            if f.name in BOOL_FIELDS:
                assert isinstance(v, bool)
            else:
                assert isinstance(v, (int, float))


@pytest.mark.parametrize("name", PROFILE_NAMES)
def test_sampling_stays_within_ranges(profiles, name):
    p = profiles[name]
    rng = np.random.default_rng(123)
    samples = [sample_timing(rng, p) for _ in range(300)]
    for key in FIELD_NAMES:
        spec = p[key]
        vals = [getattr(s, key) for s in samples]
        if key in BOOL_FIELDS:
            if isinstance(spec, bool):
                assert all(v is spec for v in vals)
            else:
                assert set(vals) == {True, False}, f"{name}.{key}: coin flip never produced both values"
        elif isinstance(spec, (int, float)):
            assert all(v == spec for v in vals)
        else:
            lo, hi = spec
            assert all(lo <= v <= hi for v in vals), f"{name}.{key} left [{lo}, {hi}]"
            if hi > lo:
                span = hi - lo
                assert max(vals) - min(vals) > 0.5 * span, f"{name}.{key}: samples do not spread over the range"
    for s in samples:
        assert s.stall_max >= s.stall_min


def test_ideal_is_deterministic(profiles):
    a = sample_timing(np.random.default_rng(1), profiles["ideal"])
    b = sample_timing(np.random.default_rng(999), profiles["ideal"])
    assert a == b
    assert a.ui_jitter_sigma == 0.0 and a.stall_prob == 0.0 and a.tx_jitter_sigma == 0.0
    assert a.net_one_way_log_sigma == 0.0 and a.obs_drop_p == 0.0 and a.obs_dup_p == 0.0


def test_nominal_matches_spec_nominal_column(profiles):
    """The nominal profile is the SPEC §8 nominal column (mirrored in configs/spec.yaml)."""
    import yaml

    with open("configs/spec.yaml") as f:
        spec = yaml.safe_load(f)
    t = spec["timing_ms"]
    tp = sample_timing(np.random.default_rng(0), profiles["nominal"])
    assert tp.ui_tick == t["ui_tick"]["value"]
    assert tp.ui_jitter_sigma == t["ui_tick"]["jitter_sigma"]
    assert tp.tx_period == t["tx_period"]["value"]
    assert tp.tx_snapshot_refresh == t["tx_snapshot_refresh"]["value"]
    assert tp.rx_apply_floor == t["rx_apply_floor"]["value"]
    assert tp.rx_idle_timeout == t["rx_idle_timeout"]["value"]
    assert tp.stall_prob == t["stall_prob"]["value"]
    assert [tp.stall_min, tp.stall_max] == t["stall_ms"]["value"]
    assert tp.net_one_way_median == t["net_one_way"]["value"]
    assert tp.client_compute == t["client_compute"]["value"]
    assert tp.junction_extra_ticks == t["junction_extra_ticks"]["value"]
    assert tp.strict_cmp == spec["scoring"]["strict"]["value"]
    assert tp.end_test_strict == spec["path"]["end_test_strict"]["value"]
    assert tp.tcp_speed_regenerates == spec["path"]["tcp_speed_regenerates_path"]["value"]
    assert tp.obs_abs_diff == (spec["protocol"]["obs_bytes_8_15"]["value"] == "abs_diff")


def test_same_seed_same_sample(profiles):
    a = sample_timing(np.random.default_rng(7), profiles["harsh"])
    b = sample_timing(np.random.default_rng(7), profiles["harsh"])
    assert a == b


def test_bad_profiles_rejected(profiles):
    good = dict(profiles["nominal"])
    with pytest.raises(KeyError):
        sample_timing(np.random.default_rng(0), {**good, "no_such_key": 1})
    missing = dict(good)
    del missing["ui_tick"]
    with pytest.raises(KeyError):
        sample_timing(np.random.default_rng(0), missing)
    with pytest.raises(ValueError):
        sample_timing(np.random.default_rng(0), {**good, "ui_tick": [9.0, 5.0]})
    with pytest.raises(ValueError):
        sample_timing(np.random.default_rng(0), {**good, "rx_idle_jump": 1.0})


def test_timing_to_arrays_dtypes(profiles):
    rng = np.random.default_rng(0)
    tps = [sample_timing(rng, profiles["harsh"]) for _ in range(5)]
    arr = timing_to_arrays(tps)
    assert set(arr) == set(FIELD_NAMES)
    assert arr["ui_tick"].dtype == np.float64 and arr["ui_tick"].shape == (5,)
    assert arr["junction_extra_ticks"].dtype == np.int64
    assert arr["strict_cmp"].dtype == bool
    assert arr["ui_tick"][3] == tps[3].ui_tick
