# Sound speed in sea water: Chen and Millero (1977) and Wong and Zhu (1995), extracted for the simulator

**[CM77]** C.-T. Chen and F. J. Millero, "Speed of sound in seawater at high pressures", J. Acoust. Soc. Am. 62 (5),
1129-1135 (1977). **[WZ95]** G. S. K. Wong and S.-m. Zhu, "Speed of sound in seawater as a function of salinity,
temperature, and pressure", J. Acoust. Soc. Am. 97 (3), 1732-1736 (1995). Both supplied by the owner (2026-12-08); not
in the repository; read on the page images (all 7 and all 5 pages), the equations of [CM77] p. 1130 and p. 1132
re-read from 220-dpi renders. Work package `sonar-z25q`; code `python/gpusonar/envbuild.py`
(`chen_millero_sound_speed`, `sound_speed(..., formula="chen_millero" | "chen_millero_ipts68")`); tests
`tests/python/test_sound_speed_chen_millero.py`.

Status words as in `docs/REFERENCES.md`: **confirmed** = read on the page image of the paper named; **ours** = our
computation (the test that makes it is named).

## 0. What is wrong, missing or risky (read first)

1. **One printed value of [CM77] Table IV is not reproduced to its last digit.** At 35 per mil, 900 bars, 30 deg C the
   table prints 1694.03 m/s; eqs. (3)-(5) as printed give 1694.0351 (0.0051 m/s, which rounds to 1694.04). The other
   179 values of Tables II and IV agree to half the last digit (ours). Not settled whether it is their rounding or a
   coefficient one unit off; [WZ95] Table III (ITS-90) reproduces at every one of its 220 values, so the default
   (`chen_millero`, ITS-90) is not affected.
2. **The original equation is on IPTS-68.** [CM77] measured on a thermometer "traceable to the National Bureau of
   Standards-IPTS 1968 temperature scale" (p. 1130). `chen_millero_ipts68` reads t as t68 and converts nothing; give it
   t68 or accept an error below 0.024 m/s ([WZ95] p. 1735, the largest change the ITS-90 re-fit made).
3. **Pressure is sea (gauge) pressure in bars,** not absolute and not dbar: [CM77] "superscripts P and 0 denote applied
   pressure P and zero (1 atm)" (p. 1132); [WZ95] uses bars in the equations and labels its figures "Pressure =
   101.325 kPa (0 bars)" (Figs. 1-4, p. 1734). Our depth -> pressure is Saunders (1981) in dbar (tree's
   `environment_feeds.pressure_from_depth_dbar`), divided by 10. Unlike Del Grosso (D-382 item 2) there is nothing to
   decide here.
4. **The validity range is a range of the fit, not of the data everywhere.** [WZ95] p. 1733: 0-40 PSU, 0-40 deg C,
   0-1000 bars. [CM77] measured 5-40 per mil (p. 1129); 0 per mil comes from the pure-water equation (3). We warn
   (`ChenMilleroRangeWarning`) outside 0-40 / 0-40 / 0-1000 and evaluate anyway, as the other formulas of the tree do
   (none of them warns; this one is stricter, ours). A deep cast (P > 1000 bars, below about 9.9 km) warns.
5. **Del Grosso is lower than Chen-Millero at pressure.** [CM77] Fig. 3 and p. 1133: Del Grosso's speeds are
   "systematically lower", by 0.9 m/s at 0 deg C and 1000 bars. [WZ95] Table V prints UN minus DG of -15 to +9.8 m/s
   over the full table, within -0.007 to 0.88 m/s inside Del Grosso's boxed range. Our example cast: Chen-Millero is
   0.01-0.31 m/s above Del Grosso, Mackenzie and TEOS-10 from 0 to 1000 m, so the vertical travel time to 1000 m is
   68-82 us shorter (`examples/new_physics_comparisons.py`; `tests/python/test_new_physics_examples.py`).

## 1. What was read

| Paper | Pages | Content | Read |
|---|---|---|---|
| [CM77] | 1129-1130 | method; eq. (1)-(2) velocimeter; eq. (3) pure water under pressure (refit of Wilson), p. 1130 | page images; eq. (3) at 220 dpi |
| [CM77] | 1131 | Table I: measured U - U_H2O (relative data; not check values of the equation) | page image |
| [CM77] | 1132 | eq. (4), (4a)-(4c) pressure dependence; eq. (5) one-atmosphere seawater (refit of Millero and Kubinski); Table II, one atmosphere, S 0-40, t 0-40, 2 decimals | page image; equations at 220 dpi |
| [CM77] | 1133 | Table III comparisons; Table IV, 35 per mil, P 0-1000 bars, t 0-40, 2 decimals; Fig. 3 | page image |
| [CM77] | 1134-1135 | Figs. 4-6, Tables V-VI comparisons with Wilson and Plessey; conclusion | page images |
| [WZ95] | 1732 | notation: c m/s, S PSU, t deg C, P "kPa or kg/cm^2 as indicated"; bars in the equations; 1 bar = 100 kPa = 1.019716 kg/cm^2; eq. (1) form | page image |
| [WZ95] | 1733 | Table I (UN, ITS-90, 41 coefficients); A, B, D forms; validity 0-40 PSU, 0-40 deg C, 0-1000 bars; eq. (2) and Table II (Del Grosso, ITS-90) | page image |
| [WZ95] | 1734-1736 | Figs. 1-4 (t68 minus t90 differences); Tables III (UN check values) and IV (DG check values), 3 decimals; Table V (III minus IV); Fig. 5 | page images |

## 2. The equation as implemented

[WZ95] eq. (1) (the UNESCO form of [CM77]'s eqs. (3)-(5) combined):

    c(S, t, P) = Cw(t, P) + A(t, P) S + B(t, P) S^(3/2) + D(t, P) S^2
    Cw = (C00 + C01 t + ... + C05 t^5) + (C10 + ... + C14 t^4) P + (C20 + ... + C24 t^4) P^2 + (C30 + C31 t + C32 t^2) P^3
    A  = (A00 + ... + A04 t^4) + (A10 + ... + A14 t^4) P + (A20 + ... + A23 t^3) P^2 + (A30 + A31 t + A32 t^2) P^3
    B  = B00 + B01 t + (B10 + B11 t) P,     D = D00 + D10 P

- ITS-90 (`chen_millero`): every coefficient from [WZ95] Table I, p. 1733 (confirmed), typed in
  `envbuild.CHEN_MILLERO_ITS90`.
- IPTS-68 (`chen_millero_ipts68`): Cw from [CM77] eq. (3), p. 1130; the P = 0 rows of A, B and D from eq. (5), p. 1132;
  their pressure rows from eqs. (4a)-(4c), p. 1132 (confirmed), typed in `envbuild.CHEN_MILLERO_IPTS68`. [CM77] p. 1132:
  "Equations (3), (4), and (5) were combined to calculate the speed of sound over the range of 0 to 40 per mil
  salinity, 0 to 40 deg C and 0 to 1000 bars." The combination is the same polynomial form (ours: the term-by-term
  identity of eq. (4)+(5) with [WZ95]'s A, B, D; [WZ95]'s t68 coefficients of the pressure-free terms are the same
  numbers, p. 1733 "differ noticeably ... except in the temperature-independent terms").

## 3. Checks (tests/python/test_sound_speed_chen_millero.py)

| Check | Expected (source) | Got (ours) | Tolerance |
|---|---|---|---|
| [WZ95] Table III, 220 values, S 25-40, t 0-40, P 0-1000 bars | printed to 0.001 m/s | worst 0.00050 m/s | 0.0005 m/s |
| [CM77] Table II, 81 values, one atmosphere | printed to 0.01 m/s | worst 0.0050 m/s | 0.005 m/s |
| [CM77] Table IV, 99 values, 35 per mil | printed to 0.01 m/s | 98 within 0.005; one 0.0051 (item 0.1) | 0.0055 m/s, at most one above 0.005 |
| ITS-90 re-fit size | < 0.024 m/s ([WZ95] p. 1735) | 0.0095 m/s (with t68 = 1.00024 t90, the tree's conversion) | 0.024 m/s |
| against TEOS-10 75-term, 0-30 deg C, 33-37 PSU, 0-1000 m | sanity (ours) | -0.019 to +0.506 m/s (largest at 30 deg C, 1000 m) | 0.55 m/s |
| against Del Grosso (tree), same range | [WZ95] Table V: UN above DG at pressure, 1.120 m/s at 30 deg C, 100 bars | +0.004 to +1.144 m/s | -0.01 to 1.2 m/s |
| against Mackenzie, and Medwin on 0-500 m | J&R p. 121: Medwin within 1 m/s of Chen-Millero | Mackenzie -0.055 to +0.820; Medwin within 0.50 | 1 m/s |
| at 10 deg C, 35 PSU, 0-1000 m against TEOS-10 | the work plan's "< 0.06 m/s" (not a published value) | +0.014 to +0.210 m/s: NOT met | reported, not asserted |

## 4. Not read, not used

- UNESCO (1983), Fofonoff and Millard, Tech. Pap. Mar. Sci. 44 ([WZ95] Ref. 6): not opened. [WZ95] says the UNESCO
  equation "is based on the work of Chen and Millero"; that its t68 coefficients equal [CM77]'s printed ones is
  `unconfirmed` (we did not compare them; we implement [CM77] as printed and [WZ95] as printed).
- [WZ95] Table II (Del Grosso on ITS-90) and Table IV: read, not implemented. The tree's Del Grosso is J&R's (B.5)
  print (IPTS-68 form, D-382). Table IV could check a `del_grosso_its90` later (follow-up).
- The pure-water check of [WZ95] Fig. 5 (Bilaniuk and Wong 1993): a figure; not used.
