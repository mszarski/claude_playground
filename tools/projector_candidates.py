#!/usr/bin/env python3
"""Listed projectors against the projector requirement of a build.

Every figure in CANDIDATES was read from the manufacturer's public data sheet or product page named in
`url` (opened 2026-11-18). Values marked `read` were read off a plotted curve: TVR to about +/-1 dB,
admittance and impedance to about +/-15 %, beam patterns to about +/-2 dB. Nothing is from memory.

For each candidate this prints, with the conventions of tools/projector_requirements.py (source level
rms, dB re 1 uPa at 1 m; SL = TVR + 20 log10 V_rms):

  the source level at 4, 5 and 6 kHz at the sheet's rated drive for a duty of at least the build's;
  the volts (and where the sheet gives admittance or impedance, the watts and volt-amperes) for the
  build's level and for 3 and 6 dB less; how many units driven in phase give the build's level across
  the band (20 log10 N on the weakest frequency, mutual coupling ignored);
  the cavitation limit at depth: the MAKER'S own statement scaled as 20 log10 of the static pressure, and
  the upper bound of tools/projector_requirements.py from the unit's wet radiating area;
  the depth rating against the owner's 500 m;
  the direct sound left at the build's hydrophones with the unit's own pattern.

Usage: tools/projector_candidates.py [build] [--depth-required 500] [--no-json]
Writes docs/design/projector_candidates.json.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))

import projector_requirements as pr  # noqa: E402
from gpusonar import buildspec  # noqa: E402

F = (4000.0, 5000.0, 6000.0)
NEP = "https://www.neptune-sonar.co.uk/downloads/"
GEO = "https://geospectrum.ca/wp-content/uploads/2022/05/"
BW = "https://www.benthowave.com/products/Specs/"

# tvr: dB re 1 uPa/V at 1 m at 4, 5, 6 kHz (read off the sheet's curve). drive: [(V rms, duty)] from the sheet, or
# power: [(W, duty)] with z_ohm: |Z| at 4, 5, 6 kHz. g_ms / b_ms: conductance / susceptance (mS) at 4, 5, 6 kHz (read).
# cav: (level dB or None, V rms or None, W or None, minimum depth m) as the maker states it. pattern: 'omni', 'toroid' or
# 'piston' with to_side_db: response at 90 deg from the axis at 4, 5, 6 kHz (read; None: not on the sheet).
CANDIDATES = [
    {"model": "Neptune T335", "type": "Tonpilz piston with internal tuning network, directional", "url": NEP + "3aced3db-b5b4-4f6e-8dd1-d0ed3e1bcbd6/T335.pdf",
     "where": "catalogue pp. B27-B28: specification table; Transmit Sensitivity, Admittance and Beam Pattern graphs",
     "resonance": "3.5 / 7.0 kHz", "band": "3-8 kHz", "tvr": (146.5, 146.5, 146.5), "tvr_sheet": "146 dB re 1 uPa/V at 1 m",
     "drive": [(750.0, 0.01), (400.0, 0.10), (100.0, 1.0)], "g_ms": (2.6, 2.2, 3.0), "b_ms": (-2.0, 0.5, 1.0), "impedance": "160 ohm nominal",
     "pattern": "piston", "beam": "conical; at 5 kHz about -3 dB at +/-45 deg", "to_side_db": (-9.5, -12.0, -14.0), "efficiency": None,
     "depth_m": 600.0, "depth_words": "Operating Depth 600 m", "size": "183 x 183 mm flange, 257 mm long, body dia. 120 mm", "mass": "11.4 kg air / 6.7 kg water",
     "area_m2": math.pi * 0.076 ** 2, "cav": None, "convention": "drive in V rms; level convention not stated", "pulse_max": "not stated",
     "note": "the product page prints '46 dB' for the transmit sensitivity (a typo); the data sheet says 146 dB"},
    {"model": "Massa TR-1075A", "type": "Tonpilz piston, parallel-tuned with transformer, directional", "url": "https://www.massa.com/wp-content/uploads/2023/03/TR-1075-Datasheet-230327.pdf",
     "where": "pp. 1-3: text, tuning chart, Nominal Response Curves (TVR and impedance magnitude)",
     "resonance": "3.5 kHz untuned; tuned for 0 deg phase at 4 kHz", "band": "2.5-10 kHz", "tvr": (152.5, 150.0, 149.5), "tvr_sheet": "curve only",
     "power": [(600.0, 0.30), (200.0, 1.0)], "z_ohm": (85.0, 190.0, 95.0), "impedance": "100 ohm at 4 kHz nominal",
     "pattern": "piston", "beam": "80 deg conical beam angle; piston half a wavelength across at 4 kHz", "to_side_db": (None, None, None), "efficiency": None,
     "depth_m": 600.0, "depth_words": "Maximum Operating Depth is 600 meters", "size": "7.25 in (184 mm) square flange, about 8.6 in (218 mm) long", "mass": "25 lb (11.3 kg) in air; in water not stated",
     "area_m2": math.pi * 0.094 ** 2, "cav": (None, None, 600.0, 30.0), "cav2": (None, None, 200.0, 9.0),
     "convention": "not stated (power in watts; curves 'dB re 1 uPa/1V @ 1m')", "pulse_max": "not stated",
     "note": "volts from watts assume a resistive load (V = sqrt(P |Z|)); the phase is given only at 4 kHz. Minimum depths 'approximately 30 and 100 feet' for 200 and 600 W"},
    {"model": "Massa TR-1075D", "type": "Tonpilz piston, series-tuned with shunt resistor (lower Q)", "url": "https://www.massa.com/wp-content/uploads/2023/03/TR-1075-Datasheet-230327.pdf",
     "where": "pp. 2-3", "resonance": "tuned at 3.5 kHz", "band": "2.5-10 kHz", "tvr": (147.5, 146.5, 148.5), "tvr_sheet": "curve only",
     "power": [(1000.0, 0.30), (335.0, 1.0)], "z_ohm": (280.0, 390.0, 210.0), "impedance": "200 ohm at 3.5 kHz nominal",
     "pattern": "piston", "beam": "80 deg conical beam angle", "to_side_db": (None, None, None), "efficiency": None,
     "depth_m": 600.0, "depth_words": "Maximum Operating Depth is 600 meters", "size": "as TR-1075A", "mass": "25 lb (11.3 kg) in air",
     "area_m2": math.pi * 0.094 ** 2, "cav": (None, None, 600.0, 30.0), "convention": "not stated", "pulse_max": "not stated",
     "note": "part of the input power is dissipated in the shunt resistor; the cavitation depths are quoted for the family at 200 and 600 W"},
    {"model": "Neptune T296", "type": "piston projector, directional", "url": NEP + "8682c070-8807-4d6c-bc6c-a37dcb3d849e/T296.pdf",
     "where": "catalogue pp. B19-B20", "resonance": "1.7 kHz", "band": "1-6 kHz", "tvr": (139.5, 142.0, 137.5), "tvr_sheet": "142 dB re 1 uPa/V at 1 m",
     "drive": [(750.0, 0.10), (350.0, 1.0)], "impedance": "400 ohm nominal",
     "pattern": "piston", "beam": "conical; patterns given at 1.7 and 3.5 kHz only", "to_side_db": (None, None, None), "efficiency": None,
     "depth_m": 600.0, "depth_words": "Operating Depth 600 m", "size": "260 x 260 mm flange, 418 mm long, face dia. 264 mm", "mass": "27.1 kg air / 12.2 kg water",
     "area_m2": math.pi * 0.132 ** 2, "cav": None, "convention": "drive in V rms; level convention not stated", "pulse_max": "not stated", "note": "the band ends at 6 kHz"},
    {"model": "Neptune T170", "type": "free-flooded ring", "url": NEP + "b76a71d6-dd89-48b1-8026-63b45c5761d3/T170.pdf",
     "where": "catalogue pp. B23-B24", "resonance": "6 kHz", "band": "4-8 kHz", "tvr": (135.0, 139.0, 140.0), "tvr_sheet": "140 dB re 1 uPa/V at 1 m",
     "drive": [(750.0, 0.10), (250.0, 1.0)], "g_ms": (0.7, 1.1, 1.2), "b_ms": (1.8, 1.65, 1.4), "impedance": "68 nF at 1 kHz with 10 m of cable",
     "pattern": "toroid", "beam": "omni +/-2 dB around the axis; toroidal, nulls on the axis (patterns at 4 and 6 kHz)", "efficiency": None,
     "depth_m": math.inf, "depth_words": "Operating Depth Unlimited", "size": "ring 191 mm outside, 121 mm inside diameter, 85 mm high", "mass": "4.7 kg air / 2.6 kg water with 10 m of cable",
     "area_m2": math.pi * 0.085 * (0.191 + 0.121) + 0.5 * math.pi * (0.191 ** 2 - 0.121 ** 2), "cav": (None, 750.0, None, 10.0),
     "convention": "drive in V rms; level convention not stated", "pulse_max": "not stated", "note": "'750 Vrms (Minimum 10m depth)' is on the PDF, not on the web page",
     # The owner, 2026-12-03 (sonar-4yxg): "keep the current design and use that projector, lets do a one ring baseline and a 2 ring
     # option", the projector the "neptune t170", a "ventral projector at the bottom of the 2m face"; earlier "could do 197-210 db".
     # The figures above are the sheet as read on 2026-11-18 (projector_selection.md Sec. 7; status via secondary: no copy kept).
     # A re-fetch on 2026-12-03 was refused (HTTP 403), so nothing here was re-checked. Capacitance: '68,000 pF' in the search summary
     # of the sheet, 68 nF above: the same value.
     "chosen": {"by": "the owner, 2026-12-03", "words": "keep the current design and use that projector, lets do a one ring baseline and a 2 ring option",
                "baseline": "1 x Neptune T170 (popoto_face_3x32 and the other 2 s 197 dB face builds)",
                "alternate": "2 x Neptune T170 (vertical stack) (popoto_face_3x32_ss5)",
                "mounting": "ventral, at the bottom of the 2 m face; ring axes vertical, rings stacked (the owner's words; position unconfirmed)",
                "owner_range": "the owner: 'could do 197-210 db' (a statement, not a design value; 210 dB would take four rings by 20 log10 N)"}},
    {"model": "GeoSpectrum M27-450", "type": "free-flooded ring", "url": GEO + "SP-M27-450-R0.pdf",
     "where": "pp. 1-2: characteristics table; Figures 1 (TVR), 2 (admittance), 3 (beam), 4 (dimensions)", "resonance": "4250 Hz", "band": "curve 2.5-6.5 kHz", "tvr": (136.0, 135.0, 134.0),
     "tvr_sheet": "138 dB re 1 uPa/V at 1 m at resonance", "drive": [(600.0, None)], "g_ms": (0.35, 0.12, 0.2), "b_ms": (1.8, 2.0, 2.5), "impedance": "60 nF",
     "pattern": "toroid", "beam": "toroidal (pattern at 4.25 kHz)", "efficiency": None,
     "depth_m": 6000.0, "depth_words": "Maximum Operating Depth 6000 Meters", "size": "dia. 6.5 in (165 mm) flange, 5.9 in body, 2.71 in bore, 6.7 in (170 mm) high", "mass": "5 kg in air; in water not stated",
     "area_m2": math.pi * 0.137 * (0.150 + 0.069), "cav": (193.0, None, None, 30.0), "max_spl": 193.0,
     "convention": "drive in V rms; level convention not stated", "pulse_max": "not stated; duty not stated", "note": "'Cavitation Depth at 193 dB re uPa @ 1 m: 30 Meters'"},
    {"model": "Neptune T160", "type": "free-flooded ring", "url": NEP + "8df0fff1-08ad-40c2-a577-90a755c087ca/T160.pdf",
     "where": "catalogue pp. B21-B22", "resonance": "2.8 kHz", "band": "2.5-6 kHz", "tvr": (133.5, 134.0, 130.0), "tvr_sheet": "134 dB re 1 uPa/V at 1 m",
     "drive": [(750.0, 0.10), (250.0, 1.0)], "impedance": "38 nF at 1 kHz with 10 m of cable", "pattern": "toroid", "beam": "toroidal; lobed at 6 kHz", "efficiency": None,
     "depth_m": math.inf, "depth_words": "Operating Depth Unlimited", "size": "ring 234 mm outside, 160 mm inside diameter, 106 mm high", "mass": "5.7 kg air / 2.6 kg water with 10 m of cable",
     "area_m2": math.pi * 0.106 * (0.234 + 0.160) + 0.5 * math.pi * (0.234 ** 2 - 0.160 ** 2), "cav": (None, 750.0, None, 10.0),
     "convention": "drive in V rms; level convention not stated", "pulse_max": "not stated", "note": ""},
    {"model": "GeoSpectrum M21-070-5000", "type": "flexural disc (bender)", "url": GEO + "SP-M21-070-5000-R1.pdf",
     "where": "pp. 1-2: characteristics table; Figures 1 (TVR), 2 (admittance), 3-4 (beams), 5 (dimensions)", "resonance": "5 kHz", "band": "1-10 kHz transmitting range", "tvr": (126.0, 136.5, 131.0),
     "tvr_sheet": "137 dB re 1 uPa/V at 1 m maximum", "drive": [(600.0, None)], "g_ms": (0.03, 0.43, 0.05), "b_ms": (0.9, 1.1, 1.2), "impedance": "35 nF",
     "pattern": "omni", "beam": "omnidirectional at resonance", "efficiency": None,
     "depth_m": 700.0, "depth_words": "Maximum Operating Depth 700 Meters", "size": "disc dia. 80 mm, 25 mm thick", "mass": "0.6 kg",
     "area_m2": 2.0 * math.pi * 0.04 ** 2, "cav": (190.0, None, None, 25.0), "max_spl": 190.0,
     "convention": "drive in V rms; level convention not stated", "pulse_max": "not stated; duty not stated", "note": "'Cavitation Depth at 190 dB re uPa @1m: 25 Meters'. Sharp: about 0.85 kHz wide at -3 dB"},
    {"model": "Neptune T420", "type": "small piston projector", "url": NEP + "fbeb4025-8243-4084-b976-7a59740bfbfa/T420.pdf",
     "where": "catalogue pp. B29-B30", "resonance": "5 kHz", "band": "4.5-14 kHz", "tvr": (115.0, 126.5, 124.0), "tvr_sheet": "126 dB re 1 uPa/V at 1 m",
     "drive": [(2000.0, 0.10), (600.0, 1.0)], "impedance": "20 kohm nominal", "pattern": "piston", "beam": "at 5 kHz about -7 dB at 90 deg, -5 dB behind", "to_side_db": (None, -7.0, None), "efficiency": None,
     "depth_m": 600.0, "depth_words": "Operating Depth 600 m", "size": "102 x 102 mm flange, 165 mm long", "mass": "3.8 kg air / 2.1 kg water",
     "area_m2": math.pi * 0.04 ** 2, "cav": (None, 2000.0, None, 20.0), "convention": "drive in V rms; level convention not stated", "pulse_max": "not stated", "note": "'2,000 Vrms (Minimum 20m depth)'"},
    {"model": "Benthowave BII7594", "type": "free-flooded ring, multi-resonance", "url": BW + "BII7590Datasheet.pdf",
     "where": "pp. 1-2 specification table; p. 6 TVR graph", "resonance": "4, 7.5, 11 kHz", "band": "1-30 kHz (series)", "tvr": (130.0, 117.0, 118.0), "tvr_sheet": "graph",
     "drive": [(400.0, 0.20)], "impedance": "115 nF; power factor 0.36 at fs", "pattern": "toroid", "beam": "omnidirectional to toroidal", "efficiency": "0.9 +/-5 % at fs",
     "depth_m": 500.0, "depth_words": "Operating Depth <= 500 m", "size": "dia. 114 x 90 mm", "mass": ">= 1.2 kg in air",
     "area_m2": math.pi * 0.09 * 0.114 * 1.6, "cav": None, "convention": "'SL = 20*logVi + TVR ... Vi in Vrms'", "pulse_max": "30 s at 480 W, duty <= 20 %",
     "note": "the TVR swings 13 dB between 4 and 5.5 kHz; the maker says the series 'is not designed for underwater acoustic detection'"},
    {"model": "Benthowave BII7596", "type": "free-flooded ring, multi-resonance", "url": BW + "BII7590Datasheet.pdf",
     "where": "pp. 1-2 specification table; p. 8 TVR and admittance graphs", "resonance": "3.5 and 6.5 kHz", "band": "1-30 kHz (series)", "tvr": (131.0, 124.0, 130.0), "tvr_sheet": "graph",
     "drive": [(600.0, 0.40)], "impedance": "69 nF; power factor 0.38 at fs", "pattern": "toroid", "beam": "omnidirectional to toroidal", "efficiency": "0.9 +/-5 % at fs",
     "depth_m": 300.0, "depth_words": "Operating Depth <= 300 m", "size": "dia. 168 x 115 mm", "mass": ">= 2.2 kg in air",
     "area_m2": math.pi * 0.115 * 0.168 * 1.6, "cav": None, "convention": "'SL = 20*logVi + TVR ... Vi in Vrms'", "pulse_max": "200 s at 600 W, duty <= 40 %", "note": "ripple of +/-4 dB across the band, cable-length dependent"},
]

# Coherent multi-unit source arrays backed by CANDIDATES (status: unconfirmed; mutual coupling, wet-end phasing network,
# and 4 s pulse duration at rated drive are unconfirmed RFQ items). On-axis source level gains 20 log10 N over one unit's
# level when N units are driven in phase at half-wavelength spacing (tools/projector_requirements.py; D-260, Q68).
# spacing_m: 0.19 m centre to centre (the owner approved this value, 2026-12-03). It was 0.15 m (half a wavelength at 5 kHz),
# which the units cannot have: the TR-1075 sheet gives a 7.25 in (184 mm) square flange, so two units side by side are at
# least 0.184 m apart. The mounting axis (the pair along the face is assumed) and the spacing are `unconfirmed`. Nothing in
# the simulator or the chain reads this field: the simulated sea-state-5 result assumed 203 dB in every direction from a
# point; `pair_array_factor_db` gives what an in-phase pair loses off its broadside along its axis.
# 2026-12-03 (the owner, sonar-4yxg): the sea-state-5 alternate's candidate source is now `2 x Neptune T170 (vertical stack)`;
# the `2 x Massa TR-1075D` pair is kept below as a SUPERSEDED candidate (history; its off-axis figures were for a side-by-side
# pair and do not apply to the stack).
SOURCE_ARRAYS = [
    {"model": "2 x Neptune T170 (vertical stack)", "unit_model": "Neptune T170", "units": 2, "status": "unconfirmed",
     "spacing_m": 0.15, "coherent_gain_db": 20.0 * math.log10(2), "axis": "vertical: ring axes vertical, rings stacked (the owner's 'ventral', unconfirmed)",
     "superseded": False,
     "what": "two Neptune T170 free-flooded rings driven in phase, stacked on a common vertical axis at the bottom of the 2 m face, "
             "0.15 m centre to centre (half a wavelength at 5 kHz, ours, unconfirmed; the sheet's 85 mm ring height bounds it from below)",
     "note": "the owner's choice (2026-12-03) for the sea-state-5 alternate (`popoto_face_3x32_ss5`, 4.0 s HFM at 203.0 dB rms, 19.1 % "
             "duty). By the sheet as read (via secondary): 140 + 20 log10(750) = 197.5 dB per ring at 6 kHz at 750 V rms (rated 10 % "
             "duty), 192.5 / 196.5 / 197.5 dB at 4 / 5 / 6 kHz; two in phase: +6.0 dB on the horizontal = 198.5 / 202.5 / 203.5 dB. "
             "19.1 % duty is nearly twice the 10 % rating and the sheet states nothing between 10 % (750 V) and 100 % (250 V): "
             "203 dB at 19.1 % is unconfirmed; at constant average power (ours, an estimate) 750 sqrt(10 / 19.1) = 543 V rms gives "
             "195.7 / 199.7 / 200.7 dB for the pair. The stack's pattern is uniform in bearing (the rings' axes are vertical) and narrows "
             "only in elevation: at 0.15 m, -0.2 / -0.3 / -0.5 dB at 10 deg and -1.8 / -3.0 / -4.6 dB at 30 deg at 4 / 5 / 6 kHz (array "
             "factor of two points on the axis, c = 1500 m/s; each ring's own vertical pattern, nulls on its axis, not modelled). "
             "Mutual coupling, spacing, drive above 10 % duty and the 4 s pulse are unconfirmed; the simulation models the source as a "
             "point of 203 dB in every direction"},
    {"model": "4 x Neptune T170 (vertical stack)", "unit_model": "Neptune T170", "units": 4, "status": "unconfirmed",
     "spacing_m": 0.15, "coherent_gain_db": 20.0 * math.log10(4), "axis": "vertical: ring axes vertical, rings stacked (unconfirmed)",
     "superseded": False, "owner_level_db": 210.0, "owner_band_hz": [5000.0, 8000.0],
     "owner_words": "lets do 4 ring stack 210db 5-8khz (the owner, 2026-12-03; for a new 3 x 40 face candidate build, not the shipped builds)",
     "what": "four Neptune T170 free-flooded rings driven in phase on a common vertical axis, 0.15 m centre to centre (unconfirmed, as the "
             "two-ring stack)",
     "note": "the owner's 2026-12-03 option for a new candidate build (3 x 40 face): 140 + 20 log10(750) + 20 log10(4) = 197.5 + 12.0 = "
             "209.5 dB at the 6 kHz resonance at the 10 % duty rating (ours, via secondary sheet); the owner's stated 210 dB is the "
             "owner's value, 0.5 dB above this arithmetic. The sheet as read gives the TVR at 4 / 5 / 6 kHz only (135 / 139 / 140): "
             "levels at 6.5-8 kHz are not on record here (unconfirmed). Elevation pattern (4-point array factor, c = 1500 m/s; each "
             "ring's own pattern not modelled): -1.7 / -3.0 / -4.7 dB at 10 deg and -7.8 / -17.6 / -20.3 dB at 20 deg at 5 / 6.5 / 8 "
             "kHz, a null at 30 deg at 5 kHz. Mutual coupling, spacing, duty above 10 % and the amplifier are unconfirmed"},
    {"model": "2 x Massa TR-1075D", "unit_model": "Massa TR-1075D", "units": 2, "status": "unconfirmed",
     "superseded": True, "superseded_by": "2 x Neptune T170 (vertical stack) (the owner, 2026-12-03)",
     "spacing_m": 0.19, "coherent_gain_db": 20.0 * math.log10(2), "axis": "along the face (assumed; unconfirmed)",
     "what": "two Massa TR-1075D pistons driven in phase (parallel or one step-up stage each), 0.19 m apart centre to centre "
             "(the 184 mm square flanges allow no closer; 0.63 wavelength at 5 kHz)",
     "note": "SUPERSEDED 2026-12-03 by `2 x Neptune T170 (vertical stack)` (the owner's choice); kept as history. Was the "
             "unconfirmed source-array candidate for the sea-state-5 alternate (`popoto_face_3x32_ss5`, 4.0 s HFM at 203.0 dB rms, "
             "19.1 % duty; Q68, D-260): each unit runs at 197.0 dB rms (inside its 30 % duty rating) and is cavitation-free below "
             "18 m per unit by Massa's statement scaled with static pressure; mutual coupling, the mounting axis, the 0.19 m spacing "
             "and 4 s pulse duration are unconfirmed. The +6.0 dB is on the pair's broadside only: along its axis an in-phase pair "
             "0.19 m apart is down -3.1 / -5.3 / -8.7 dB at +/-30 deg and -14.4 / -16.4 / -6.4 dB at +/-60 deg at 4 / 5 / 6 kHz "
             "(array factor only, c = 1500 m/s; each piston's own beam, 80 deg conical by the sheet, comes on top); the simulated "
             "sea-state-5 result assumed 203 dB in every direction"},
]


def pair_array_factor_db(spacing_m: float, frequency_hz: float, angle_deg: float, c: float = 1500.0) -> float:
    """Level of an in-phase pair of point sources `spacing_m` apart at `angle_deg` from its broadside, in the plane that holds
    its axis, against broadside (dB): 20 log10 |cos(pi d f sin(angle) / c)|. Array factor only (no element pattern, no coupling)."""
    a = abs(math.cos(math.pi * spacing_m * frequency_hz * math.sin(math.radians(angle_deg)) / c))
    return 20.0 * math.log10(max(a, 1e-12))


def stack_array_factor_db(spacing_m: float, frequency_hz: float, elevation_deg: float, units: int = 2, c: float = 1500.0) -> float:
    """Level of `units` point sources in phase on a VERTICAL axis, `spacing_m` apart, at `elevation_deg` above or below the
    horizontal, against the horizontal (dB): 20 log10 |sin(N x) / (N sin x)| with x = pi d f sin(elevation) / c (for N = 2 this is
    `pair_array_factor_db`'s cos x). The same in every bearing. Array factor only: each ring's own vertical pattern (toroidal,
    nulls on its axis), mutual coupling and the mount are not modelled."""
    x = math.pi * spacing_m * frequency_hz * math.sin(math.radians(elevation_deg)) / c
    if abs(math.sin(x)) < 1e-12:
        return 0.0
    a = abs(math.sin(units * x) / (units * math.sin(x)))
    return 20.0 * math.log10(max(a, 1e-12))


STACK_ELEVATIONS_DEG = (0.0, 2.0, 5.0, 10.0, 20.0, 30.0)
FOUR_RING_F = (5000.0, 6500.0, 8000.0)          # the owner's 4-ring band, 5-8 kHz (2026-12-03)


def duty_derated_volts(volts: float, duty_rated: float, duty: float) -> float:
    """Drive that keeps the average electrical power of `volts` at `duty_rated` when the duty is `duty` (V sqrt(d0 / d)); an
    estimate (ours): no sheet here states how the rated drive falls between its duty points."""
    return volts * math.sqrt(duty_rated / duty) if duty > duty_rated else volts


def t170_design(d_base: dict, d_alt: dict, spacing_m: float = 0.15) -> dict:
    """The owner's 2026-12-03 projector: one Neptune T170 ring for the baseline build `d_base`, a vertical stack of two in phase for
    the alternate `d_alt`. Levels from the sheet as read (CANDIDATES, via secondary); arithmetic ours."""
    t = next(c for c in CANDIDATES if c["model"] == "Neptune T170")
    (v_hi, d_hi), (v_lo, d_lo) = t["drive"]
    tvr_res = 140.0                                                       # the sheet's single figure, at its 6 kHz resonance
    one_res = tvr_res + 20.0 * math.log10(v_hi)                           # 197.5 dB
    gain2 = 20.0 * math.log10(2.0)
    out = {"unit": t["model"], "chosen": t["chosen"], "sheet_status": "via secondary (the sheet as read 2026-11-18; re-fetch refused 2026-12-03)",
           "tvr_db": list(t["tvr"]), "rated_drive": [[v_hi, d_hi], [v_lo, d_lo]],
           "one_ring_at_resonance_db": one_res, "one_ring_at_rated_db": [x + 20.0 * math.log10(v_hi) for x in t["tvr"]],
           "two_ring_gain_db": gain2, "two_rings_at_resonance_db": one_res + gain2,
           "four_rings_at_resonance_db": one_res + 20.0 * math.log10(4.0), "stack_spacing_m": spacing_m, "stack_spacing_status": "unconfirmed (ours: half a wavelength at 5 kHz; >= 0.085 m ring height)"}
    for key, d, n in (("baseline", d_base, 1), ("alternate", d_alt, 2)):
        duty = float(d["pulse_s"] / d["ping_interval_s"])
        v = duty_derated_volts(v_hi, d_hi, duty)
        g = 20.0 * math.log10(n)
        out[key] = {"build_level_db": float(d["source_level_db"]), "units": n, "duty": duty, "over_rated_duty": duty > d_hi,
                    "at_750v_db": [x + 20.0 * math.log10(v_hi) + g for x in t["tvr"]],
                    "derated_volts": v, "derated_db": [x + 20.0 * math.log10(v) + g for x in t["tvr"]],
                    "derated_status": "estimate (ours): constant average power; the sheet gives only 750 V at 10 % and 250 V at 100 %"}
    out["stack_loss_db"] = {f"{f:g}": {f"{e:g}": stack_array_factor_db(spacing_m, f, e) for e in STACK_ELEVATIONS_DEG} for f in F}
    out["four_ring_stack"] = {"owner_level_db": 210.0, "owner_band_hz": [5000.0, 8000.0], "owner_words": "lets do 4 ring stack 210db 5-8khz",
                              "at_resonance_db": one_res + 20.0 * math.log10(4.0), "owner_minus_arithmetic_db": 210.0 - (one_res + 20.0 * math.log10(4.0)),
                              "stack_loss_db": {f"{f:g}": {f"{e:g}": stack_array_factor_db(spacing_m, f, e, units=4) for e in STACK_ELEVATIONS_DEG}
                                                for f in FOUR_RING_F}}
    return out


II = "https://instrumentsinc.com/amplifier-and-sensor-specs"
# Power amplifiers, from the makers' public pages and sheets (opened 2026-11-18). limit_va: volt-amperes the sheet allows in a
# 1 s burst; limit_w: real power where the sheet rates watts; volts: largest output V rms as the sheet states it (None: by
# transformer tap, not stated in text). supply: what the sheet assumes. eff: efficiency into a resistive load (None: not stated).
AMPLIFIERS = [
    {"model": "Instruments Inc. L2", "kind": "linear class AB, with output transformer (taps)", "url": II, "where": "page text, 'Linear' section (the tables are images on another host, not read)",
     "limit_va": 650.0, "limit_w": None, "volts": None, "rating": "650 VA for a 1 s burst at 10 % duty; 260 VA continuous; into any power factor",
     "band": "400 Hz-40 kHz pulsed, to 100 kHz continuous", "supply": "single-phase AC mains", "eff": None, "size": "19 in rack, 3U, or bench; mass not in the text",
     "mute": "not stated", "housing": "rack or bench"},
    {"model": "Instruments Inc. L6", "kind": "linear class AB, with output transformer (taps)", "url": II, "where": "page text, 'Linear' section",
     "limit_va": 2000.0, "limit_w": None, "volts": None, "rating": "2000 VA for a 1 s burst at 10 % duty; 800 VA continuous; into any power factor",
     "band": "120 Hz-25 kHz pulsed, to 70 kHz continuous", "supply": "single-phase AC mains", "eff": None, "size": "19 in rack, 8U; mass not in the text",
     "mute": "not stated", "housing": "rack or bench"},
    {"model": "Neptune PA1", "kind": "class D, differential output", "url": "https://www.neptune-sonar.co.uk/pdf/2022_neptune_sonar_catalogue.pdf", "where": "catalogue pp. F5-F6 (with the MB1 matching transformer, p. F1)",
     "limit_va": 300.0, "limit_w": 300.0, "volts": 150.0, "rating": "up to 300 W; output 150 V rms / 2 A absolute maximum; pulse and duty not stated",
     "band": "5 Hz-250 kHz", "supply": "80-260 V AC", "eff": None, "size": "2U 19 in rack or hard case; mass not stated",
     "mute": "mute input (manual switch or contact closure) that 'shuts down all class D switching'; 'complete silence when receiving'", "housing": "rack or hard case"},
    {"model": "Benthowave BII5062", "kind": "linear, arbitrary waveform; needs a step-up transformer (BII6014)", "url": BW + "BII5060DataSheet.pdf", "where": "pp. 1-3 ratings and specification tables",
     "limit_va": None, "limit_w": 315.0, "volts": None, "rating": "315 W rms at +48 V DC; 20 A peak output; continuous signals allowed",
     "band": "135 Hz-40 kHz (-3 dB)", "supply": "DC, up to +60 V; 14.2 A at maximum power", "eff": 0.64, "size": "board 140 x 95 x 47 mm, 0.4 kg",
     "mute": "stand-by logic input; output enable time 3 us; 104 mA quiescent", "housing": "board; 'Not waterproof. Always use the device in Dry Air'"},
    {"model": "Benthowave BII5160", "kind": "linear, with step-up, for low-frequency transducers", "url": BW + "BII5160Datasheet.pdf", "where": "specification table",
     "limit_va": None, "limit_w": 208.0, "volts": 441.0, "rating": "208 W rms; output up to (2 Vs - 10) x 14.5 V peak-to-peak (441 V rms at 48 V)",
     "band": "100 Hz-20 kHz", "supply": "DC, up to +60 V", "eff": 0.64, "size": "portable case 0.28 x 0.26 x 0.18 m, 5.0-5.2 kg",
     "mute": "shut-down state (24 mA against 59 mA active)", "housing": "portable case"},
    {"model": "AE Techron 7224", "kind": "linear, DC-coupled, four-quadrant", "url": "https://aetechron.com/wp-content/uploads/2024/08/7224-Datasheet-05-27-2026.pdf", "where": "pp. 1-2",
     "limit_va": 900.0, "limit_w": 900.0, "volts": 112.0, "rating": "900 W rms to 20 kHz; 158 V peak; 'stable when driving highly capacitive loads'",
     "band": "DC-300 kHz small signal; rated power to 40 kHz", "supply": "single-phase 120 V AC, 20 A (230 V model)", "eff": None, "size": "2U 19 in, 3.5 x 19 x 22.75 in, 20.9 kg; forced air 180 CFM",
     "mute": "remote 'Force to Standby'; voltage and current monitors; residual noise 0.3 mV (10 Hz-80 kHz)", "housing": "rack or bench"},
    {"model": "AE Techron 8504", "kind": "switch-mode, DC-50 kHz", "url": "https://aetechron.com/wp-content/uploads/2024/08/8500-Series-Datasheet-06-02-2026.pdf", "where": "pp. 1-3",
     "limit_va": 4000.0, "limit_w": 4000.0, "volts": 260.0, "rating": "4 kW; 0-260 V rms; 80 A rms; 'up to 5X rated power when driving reactive loads'",
     "band": "DC-50 kHz", "supply": "AC mains (230 V 10 A to 60 V 60 A input options listed)", "eff": 0.85, "size": "5.25 x 19 x 25.3 in, 38.1 kg; internal fans",
     "mute": "not read", "housing": "rack"},
]


def chain(c: dict, a: dict, level: float) -> dict:
    """Level a projector reaches across the band on an amplifier: the projector's volts, watts and volt-amperes for `level`
    against the amplifier's limits; a shortfall in watts or VA lowers the level by 10 log10 of the ratio. An output voltage
    below the need is covered by a transformer (noted, not computed)."""
    out = []
    for i in range(3):
        v = 10.0 ** ((level - c["tvr"][i]) / 20.0)
        if "g_ms" in c:
            w, va = v * v * c["g_ms"][i] * 1e-3, v * v * math.hypot(c["g_ms"][i], c["b_ms"][i]) * 1e-3
        else:
            va = v * v / c["z_ohm"][i]
            w = va
        short = 0.0
        if a["limit_va"]:
            short = max(short, 10.0 * math.log10(va / a["limit_va"]))
        if a["limit_w"]:
            short = max(short, 10.0 * math.log10(w / a["limit_w"]))
        short = max(short, 0.0)
        scale = 10.0 ** (-short / 10.0)
        supply = None
        if a["eff"]:
            pf = w / va if a["kind"].startswith("linear") else 1.0
            supply = w * scale / (a["eff"] * pf)
        out.append({"level_db": level - short, "volts": v * math.sqrt(scale), "watts": w * scale, "va": va * scale, "supply_w": supply})
    return {"per_frequency": out, "transformer": a["volts"] is None or a["volts"] < max(o["volts"] for o in out)}


def pressure_ratio_db(h: float, h_ref: float) -> float:
    return 20.0 * math.log10(pr.cavitation_pressure_pa(h) / pr.cavitation_pressure_pa(h_ref))


def rated_voltage(c: dict, duty: float):
    """Largest sheet voltage whose duty rating covers `duty`, per frequency (a tuple of three)."""
    if "drive" in c:
        ok = [v for v, d in c["drive"] if d is None or d >= duty]
        return (max(ok),) * 3 if ok else None
    ok = [p for p, d in c["power"] if d >= duty]
    return tuple(math.sqrt(max(ok) * z) for z in c["z_ohm"]) if ok else None


def evaluate(c: dict, d: dict, depth_required: float, depths) -> dict:
    sl, duty = d["source_level_db"], d["pulse_s"] / d["ping_interval_s"]
    v = rated_voltage(c, duty)
    at_rated = [t + 20.0 * math.log10(x) for t, x in zip(c["tvr"], v)]
    out = {"model": c["model"], "type": c["type"], "url": c["url"], "where": c["where"], "rated_volts_rms": list(v), "level_at_rated_db": at_rated,
           "meets_level_across_band": min(at_rated) >= sl, "short_by_db": max(sl - min(at_rated), 0.0),
           "units_for_level": int(math.ceil(10.0 ** (max(sl - min(at_rated), 0.0) / 20.0) - 1e-9)),
           "depth_rating_m": c["depth_m"], "depth_ok": c["depth_m"] >= depth_required, "depth_margin": c["depth_m"] / depth_required}
    need = {}
    for lv in (sl, sl - 3.0, sl - 6.0):
        volts = [10.0 ** ((lv - t) / 20.0) for t in c["tvr"]]
        row = {"volts_rms": volts, "within_rating": all(x <= y * 1.001 for x, y in zip(volts, v))}
        if "g_ms" in c:
            row["watts"] = [x * x * g * 1e-3 for x, g in zip(volts, c["g_ms"])]
            row["volt_amperes"] = [x * x * math.hypot(g, b) * 1e-3 for x, g, b in zip(volts, c["g_ms"], c["b_ms"])]
        elif "z_ohm" in c:
            row["volt_amperes"] = [x * x / z for x, z in zip(volts, c["z_ohm"])]
        need[f"{lv:g}"] = row
    out["drive_for"] = need
    # cavitation: the maker's statement scaled with static pressure; and the upper bound from the wet area
    cav = c.get("cav")
    anchor = None
    if cav:
        lv, volts, watts, h0 = cav
        if lv is None and volts is not None:
            lv = max(c["tvr"]) + 20.0 * math.log10(volts) if "tvr_peak" not in c else c["tvr_peak"] + 20.0 * math.log10(volts)
        if lv is None and watts is not None:
            lv = max(t + 10.0 * math.log10(watts * z) for t, z in zip(c["tvr"], c["z_ohm"]))
        anchor = {"level_db": lv, "depth_m": h0}
        out["cavitation_maker_db"] = {f"{h:g}": lv + pressure_ratio_db(h, h0) for h in depths}
        out["least_depth_for_level_maker_m"] = max((pr.cavitation_pressure_pa(h0) * 10.0 ** ((sl - lv) / 20.0) - pr.P_ATM + pr.P_VAPOUR) / (pr.RHO * pr.G), 0.0)
    out["cavitation_anchor"] = anchor
    out["cavitation_bound_db"] = {f"{h:g}": pr.cavitation_source_level_db(h, c["area_m2"]) for h in depths}
    if anchor:
        out["bound_minus_maker_db"] = pr.cavitation_source_level_db(anchor["depth_m"], c["area_m2"]) - anchor["level_db"]
    # direct sound with the unit's own pattern (rms convention: +3 dB on the files' figures)
    over = np.asarray(d["direct"]["over_full_scale_each_db"], float) + 3.0
    pos, tx = np.asarray(d["positions"], float), np.asarray(d["projector_m"], float)
    if c["pattern"] == "toroid":
        # ring axis along the face (towards the rows): response sin(angle from the axis), floor -20 dB (the plotted patterns' floor)
        rel = pos - tx
        ang = np.arccos(np.clip(np.abs(rel[:, 0]) / np.linalg.norm(rel, axis=1), 0.0, 1.0))
        red = np.maximum(20.0 * np.log10(np.maximum(np.sin(ang), 1e-3)), -20.0)
        out["direct_worst_db"] = float((over + red).max())
        out["direct_how"] = "ring axis along the face, pointing at the rows (sin pattern, floor -20 dB; far-field pattern applied in the near field)"
        out["direct_reduction_db"] = float((over + red).max() - over.max())
    elif c["pattern"] == "piston" and any(x is not None for x in c.get("to_side_db", ())):
        side = max(x for x in c["to_side_db"] if x is not None)
        out["direct_worst_db"] = float(over.max() + side)
        out["direct_reduction_db"] = float(side)
        out["direct_how"] = "piston facing out from the face; the rows are 90 deg off its axis (worst frequency read from the sheet's pattern)"
    else:
        out["direct_worst_db"] = float(over.max())
        out["direct_reduction_db"] = 0.0
        out["direct_how"] = "no reduction taken: " + ("omnidirectional" if c["pattern"] == "omni" else "the sheet gives no response at 90 deg in this band")
    return out


def evaluate_source_array(sa: dict, by_model: dict, d: dict, depth_required: float, depths) -> dict:
    """Evaluate a coherent N-unit source array (`SOURCE_ARRAYS`, status `unconfirmed`) against build `d`."""
    import copy as _copy
    unit = by_model[sa["unit_model"]]
    gain = float(sa["coherent_gain_db"])
    d_unit = _copy.deepcopy(d)
    d_unit["source_level_db"] = float(d["source_level_db"]) - gain
    u = evaluate(unit, d_unit, depth_required, depths)
    at_rated = [lv + gain for lv in u["level_at_rated_db"]]
    sl = float(d["source_level_db"])
    unit_sl = d_unit["source_level_db"]
    return {
        "model": sa["model"],
        "unit_model": sa["unit_model"],
        "units": int(sa["units"]),
        "status": sa["status"],
        "superseded": bool(sa.get("superseded", False)),
        "spacing_m": float(sa["spacing_m"]),
        "coherent_gain_db": gain,
        "per_unit_level_db": unit_sl,
        "level_at_rated_db": at_rated,
        "meets_level_across_band": min(at_rated) >= sl,
        "short_by_db": max(sl - min(at_rated), 0.0),
        "per_unit_drive": u["drive_for"][f"{unit_sl:g}"],
        "least_depth_for_level_maker_m": u.get("least_depth_for_level_maker_m"),
        "depth_rating_m": u["depth_rating_m"],
        "depth_ok": u["depth_ok"],
        "what": sa["what"],
        "note": sa["note"],
    }


def f3(x, fmt="{:.1f}"):
    return " / ".join(fmt.format(v) for v in x)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("build", nargs="?", default="popoto_face_3x32")
    ap.add_argument("--depth-required", type=float, default=500.0, help="the owner: 'Depth no further than 500m'")
    ap.add_argument("--depths", type=float, nargs="+", default=[5.0, 10.0, 30.0, 100.0, 200.0, 500.0])
    ap.add_argument("--no-json", action="store_true")
    a = ap.parse_args()
    spec = buildspec.load(ROOT / "configs" / "builds" / f"{a.build}.yaml")
    d = buildspec.derive(spec)
    sl, duty = d["source_level_db"], d["pulse_s"] / d["ping_interval_s"]
    res = [evaluate(c, d, a.depth_required, a.depths) for c in CANDIDATES]
    print(f"## Candidates against {a.build}: {sl:g} dB rms, {d['band_hz'][0] / 1e3:g}-{d['band_hz'][1] / 1e3:g} kHz, duty {100 * duty:.1f} %, depth {a.depth_required:g} m\n")
    print("**Data sheet values** (read off curves where the sheet gives a curve):\n")
    pr.table(["Model", "Type", "Resonance; band", "TVR at 4 / 5 / 6 kHz (dB re 1 µPa/V at 1 m)", "Rated drive (duty)", "Pattern", "Depth", "Size", "Mass", "Impedance", "Convention; pulse length"],
             [[c["model"], c["type"], f"{c['resonance']}; {c['band']}", f3(c["tvr"]) + f" (sheet: {c['tvr_sheet']})",
               "; ".join((f"{v:g} V rms" if "drive" in c else f"{v:g} W") + (f" at {100 * dd:g} %" if dd is not None else " (duty not stated)") for v, dd in c.get("drive", c.get("power"))),
               c["beam"], c["depth_words"], c["size"], c["mass"], c["impedance"], f"{c['convention']}; {c['pulse_max']}"] for c in CANDIDATES])
    print("**Computed** (level = TVR + 20 log V rms at the largest drive the sheet rates for this duty):\n")
    rows = []
    for c, r in zip(CANDIDATES, res):
        need = r["drive_for"][f"{sl:g}"]
        power = ""
        if "watts" in need:
            power = f"; {f3(need['watts'], '{:.0f}')} W, {f3(need['volt_amperes'], '{:.0f}')} VA"
        elif "volt_amperes" in need:
            power = f"; {f3(need['volt_amperes'], '{:.0f}')} VA"
        rows.append([c["model"], f3(r["level_at_rated_db"]), "**yes**" if r["meets_level_across_band"] else f"no, {r['short_by_db']:.1f} dB short", r["units_for_level"],
                     f3(need["volts_rms"], "{:.0f}") + " V" + power + ("" if need["within_rating"] else " (over the rating)"),
                     f3(r["drive_for"][f"{sl - 3:g}"]["volts_rms"], "{:.0f}") + " V" + ("" if r["drive_for"][f"{sl - 3:g}"]["within_rating"] else " (over)"),
                     f3(r["drive_for"][f"{sl - 6:g}"]["volts_rms"], "{:.0f}") + " V" + ("" if r["drive_for"][f"{sl - 6:g}"]["within_rating"] else " (over)"),
                     ("unlimited" if math.isinf(c["depth_m"]) else f"{c['depth_m']:g} m") + (": ok" if r["depth_ok"] else ": **fails**") + ("" if math.isinf(c["depth_m"]) else f" (×{r['depth_margin']:.1f})"),
                     f"{r['direct_worst_db']:+.1f} dB ({r['direct_reduction_db']:+.1f})"])
    pr.table(["Model", "Level at rated drive, 4 / 5 / 6 kHz (dB)", f"{sl:g} dB across the band from one unit", f"Units in phase for {sl:g} dB",
              f"For {sl:g} dB at 4 / 5 / 6 kHz", f"For {sl - 3:g} dB", f"For {sl - 6:g} dB", f"Depth rating against {a.depth_required:g} m", f"Direct sound at {sl:g} dB, worst hydrophone (change)"], rows)
    by = {c["model"]: c for c in CANDIDATES}
    sa_res = [evaluate_source_array(sa, by, d, a.depth_required, a.depths) for sa in SOURCE_ARRAYS]
    print("**Coherent source-array candidates (unconfirmed; mutual coupling and pulse duration not on the sheets)**:\n")
    sa_rows = []
    for sa, sr in zip(SOURCE_ARRAYS, sa_res):
        ud = sr["per_unit_drive"]
        upow = f"; {f3(ud['volt_amperes'], '{:.0f}')} VA each" if "volt_amperes" in ud else ""
        sa_rows.append([
            f"{sr['model']} ({sr['status']}" + ("; superseded" if sr["superseded"] else "") + ")",
            f3(sr["level_at_rated_db"]),
            "**yes**" if sr["meets_level_across_band"] else f"no, {sr['short_by_db']:.1f} dB short",
            f"{sr['per_unit_level_db']:.1f} dB ({f3(ud['volts_rms'], '{:.0f}')} V{upow}" + ("" if ud["within_rating"] else ", over rating") + ")",
            f"{sr['least_depth_for_level_maker_m']:.0f} m" if sr.get("least_depth_for_level_maker_m") is not None else "—",
            ("unlimited" if math.isinf(sr["depth_rating_m"]) else f"{sr['depth_rating_m']:g} m") + (": ok" if sr["depth_ok"] else ": **fails**"),
            sa["note"],
        ])
    pr.table(["Source array", "Combined level at rated drive, 4 / 5 / 6 kHz (dB)", f"Meets {sl:g} dB across band",
              f"Per unit for {sl:g} dB on axis", f"Least depth for {sl:g} dB (maker, per unit)", f"Depth rating against {a.depth_required:g} m", "Status and notes"], sa_rows)
    print("**Cavitation** (rms source level; the maker's statement scaled as 20 log of static pressure, and the uniform-face bound of projector_requirements.py for the unit's wet area):\n")
    rows = []
    for c, r in zip(CANDIDATES, res):
        an = r["cavitation_anchor"]
        rows.append([c["model"], f"{c['area_m2']:.3f} m²", f"{an['level_db']:.1f} dB at {an['depth_m']:g} m" if an else "none on the sheet"]
                    + [(f"{r['cavitation_maker_db'][f'{h:g}']:.1f}" if an else "—") + f" / {r['cavitation_bound_db'][f'{h:g}']:.1f}" for h in a.depths]
                    + [f"{r['least_depth_for_level_maker_m']:.0f} m" if an else "—", f"{r['bound_minus_maker_db']:.1f} dB" if an else "—"])
    pr.table(["Model", "Wet radiating area (from the drawing)", "Maker's statement"] + [f"at {h:g} m: maker / bound (dB)" for h in a.depths]
             + [f"Least depth for {sl:g} dB (maker)", "Bound above the maker"], rows)
    print("**Amplifiers read** (makers' pages and sheets):\n")
    pr.table(["Amplifier", "Kind", "Rating", "Band", "Supply the sheet assumes", "Size, mass", "Mute or gating", "Form"],
             [[x["model"], x["kind"], x["rating"], x["band"], x["supply"], x["size"], x["mute"], x["housing"]] for x in AMPLIFIERS])
    interval, pulse = d["ping_interval_s"], d["pulse_s"]
    cases = [("Neptune T335", sl, 1), ("Massa TR-1075A", sl, 1), ("Neptune T170", sl - 6.0, 2), ("Massa TR-1075D", sl - 6.0, 2)]
    print(f"**Projector on amplifier** (level across 4 / 5 / 6 kHz when the amplifier's watts or volt-amperes run out before {sl:g} dB; "
          "supply power in the pulse where the sheet gives an efficiency, for a linear stage divided by the load's power factor):\n")
    rows, chains = [], []
    for name, level, n in cases:
        for x in AMPLIFIERS:
            ch = chain(by[name], x, level)
            pf_ = ch["per_frequency"]
            sup = [o["supply_w"] for o in pf_]
            got = [o["level_db"] + 20.0 * math.log10(n) for o in pf_]
            rows.append([(f"{n} x " if n > 1 else "") + name + (" (one amplifier each)" if n > 1 else ""), x["model"], f3(got), f3([o["volts"] for o in pf_], "{:.0f}") + " V",
                         f3([o["va"] for o in pf_], "{:.0f}") + " VA", "yes" if ch["transformer"] else "no",
                         (f3([n * v for v in sup], "{:.0f}") + " W") if sup[0] else "not stated",
                         (f"{n * min(sup) * pulse / interval:.0f}–{n * max(sup) * pulse / interval:.0f} Wh") if sup[0] else "—"])
            chains.append({"projector": name, "units": n, "amplifier": x["model"], "level_db": got, "per_frequency": pf_, "transformer": ch["transformer"]})
    pr.table(["Projector", "Amplifier", "Level at 4 / 5 / 6 kHz (dB)", "Volts at the projector", "Volt-amperes each", "Step-up transformer needed", "From the supply in the pulse", "Per hour of pinging"], rows)
    t170 = t170_design(buildspec.derive(buildspec.load(ROOT / "configs" / "builds" / "popoto_face_3x32.yaml")),
                       buildspec.derive(buildspec.load(ROOT / "configs" / "builds" / "popoto_face_3x32_ss5.yaml")))
    print("**The owner's projector (2026-12-03): Neptune T170, one ring on the baseline, two stacked in phase on the alternate** "
          "(sheet as read, via secondary; arithmetic ours):\n")
    pr.table(["Build", "Units", "Duty (rated 10 %)", "Level at 750 V, 4 / 5 / 6 kHz (dB)", "Constant-power drive (estimate)", "Level at that drive (dB)"],
             [[k, t170[k]["units"], f"{100 * t170[k]['duty']:.1f} %" + (" (over)" if t170[k]["over_rated_duty"] else ""), f3(t170[k]["at_750v_db"]),
               f"{t170[k]['derated_volts']:.0f} V", f3(t170[k]["derated_db"])] for k in ("baseline", "alternate")])
    print(f"**Two-ring vertical stack, array factor against the horizontal (dB), spacing {t170['stack_spacing_m']:g} m (unconfirmed)**:\n")
    pr.table(["Frequency"] + [f"{e:g} deg" for e in STACK_ELEVATIONS_DEG],
             [[f"{float(f) / 1e3:g} kHz"] + [f"{v:.2f}" for v in row.values()] for f, row in t170["stack_loss_db"].items()])
    fr = t170["four_ring_stack"]
    print(f"**Four-ring vertical stack** (the owner: \"{fr['owner_words']}\"; {fr['at_resonance_db']:.1f} dB at resonance by 20 log10 N, the owner's "
          f"{fr['owner_level_db']:g} dB {fr['owner_minus_arithmetic_db']:+.1f} dB above it), array factor against the horizontal (dB):\n")
    pr.table(["Frequency"] + [f"{e:g} deg" for e in STACK_ELEVATIONS_DEG],
             [[f"{float(f) / 1e3:g} kHz"] + [("null" if v < -100.0 else f"{v:.2f}") for v in row.values()] for f, row in fr["stack_loss_db"].items()])
    if not a.no_json:
        dest = ROOT / "docs" / "design" / "projector_candidates.json"
        dest.write_text(json.dumps({"build": a.build, "source_level_db": sl, "duty": duty, "depth_required_m": a.depth_required,
                                    "amplifiers": AMPLIFIERS, "chains": chains, "source_arrays": sa_res, "t170_design": t170,
                                    "candidates": [{**{k: (None if isinstance(v, float) and math.isinf(v) else v) for k, v in c.items()}, "computed": r} for c, r in zip(CANDIDATES, res)]},
                                   indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        print(f"wrote {dest.relative_to(ROOT)}", file=sys.stderr)


if __name__ == "__main__":
    main()
