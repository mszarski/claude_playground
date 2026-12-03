"""The classifier's speed defaults, held at both levels and in both engines (audit 2026-12-03, item 6).

The audit read `ClassifyOptions{min_speed = 0.5}` (libs/live detections.hpp) against live.py's `classify.min_speed: 1.0` and
called it an engine mismatch hidden by Python always passing the value. It is not one: there are two levels, and each is
equal across the engines today.

- The live chain (what `sonar_live` and `LiveChain` run): C++ `ChainOptions::classify` (libs/live chain.hpp) is
  `{1.0, 1.0, ...}`, so a chain given no `classify_min_speed` classifies with min_speed = static_speed = 1.0 m/s; live.py's
  DEFAULTS["classify"] is 1.0 / 1.0. The owner's ruling ("use 1.0") is what both engines already do.
- The bare classifier function (no chain): C++ `classify_tracks(tracks, ClassifyOptions{})` and the binding
  `LiveTracker.classify()` default to 0.5 / 0.5, as Python `classify.classify_tracks` does.

If either level is changed in one engine only, a test here fails."""

import inspect
import json

from gpusonar import classify, core, live


def test_the_chain_default_is_one_metre_a_second_in_both_engines():
    py = live.DEFAULTS["classify"]
    assert (py["min_speed"], py["static_speed"]) == (1.0, 1.0)
    bare_program = json.loads(core.live_options_from_text(""))                   # what sonar_live parses with no options
    assert (bare_program["classify_min_speed"], bare_program["classify_static_speed"]) == (1.0, 1.0)
    bare_chain = json.loads(core.LiveChainCpp({}).options())                       # the binding's chain given no options
    assert (bare_chain["classify_min_speed"], bare_chain["classify_static_speed"]) == (1.0, 1.0)
    passed = live.cpp_chain_options({})                                            # what the Python side hands C++ when unset
    assert (passed["classify_min_speed"], passed["classify_static_speed"]) == (1.0, 1.0)


def test_the_bare_classifier_function_defaults_to_half_a_metre_a_second_in_both_engines():
    sig = inspect.signature(classify.classify_tracks).parameters
    assert (sig["min_speed"].default, sig["static_speed"].default) == (0.5, 0.5)
    doc = core.LiveTracker.classify.__doc__.split("\n")[0]
    assert "min_speed: typing.SupportsFloat | typing.SupportsIndex = 0.5" in doc
    assert "static_speed: typing.SupportsFloat | typing.SupportsIndex = 0.5" in doc
