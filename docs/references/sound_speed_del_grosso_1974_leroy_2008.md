# Sound speed: Del Grosso (1974) in the original, and Leroy, Robinson and Goldsmith (2008)

**[DG74]** V. A. Del Grosso, "New equation for the speed of sound in natural waters (with comparisons to other
equations)", J. Acoust. Soc. Am. 56 (4), 1084-1091 (1974). **[LRG08]** C. C. Leroy, S. P. Robinson and M. J. Goldsmith,
"A new equation for the accurate calculation of sound speed in all oceans", J. Acoust. Soc. Am. 124 (5), 2774-2782
(2008), doi:10.1121/1.2988296. Both supplied by the owner (2026-12-08); not in the repository; read on the page images,
all 8 and all 9 pages. Work package `sonar-z25q`; code `python/gpusonar/envbuild.py` (`del_grosso_sound_speed`,
`del_grosso_its90_sound_speed`, `leroy_2008_sound_speed`, `sound_speed(..., formula="leroy_2008")`); tests
`tests/python/test_sound_speed_del_grosso_leroy.py`. Companion note: `sound_speed_chen_millero_wong_zhu.md` ([WZ95]).

Status words as in `docs/REFERENCES.md`: **confirmed** = read on the page image; **ours** = our computation.

## 0. What is wrong, missing or risky (read first)

1. **Del Grosso's pressure is gauge, in kg/cm^2: the tree's default (`del_grosso_pressure="gauge"`, D-382) is what the
   original says.** [DG74] p. 1084, after the equation: "T is in degrees Celsius, S is in parts per thousand, and P is
   in kilograms per square centimeter gauge"; every table states "pressure fixed at 0 kg/cm^2 gauge" (pp. 1085-1088).
   J&R (B.5)'s "absolute pressure (i.e., includes atmospheric pressure)" is therefore wrong in the print J&R gives;
   `del_grosso_pressure="absolute"` adds 0.161-0.167 m/s over 0-30 deg C, 33-37 PSU, 0-1000 m (ours) and has no support
   in the original. [LRG08] confirms it a second time: its NRL II column C0 is reproduced with P gauge (P = 0 at Z = 0).
2. **[DG74] prints no value of its own equation.** Its Tables I-VII are differences between NRL II and eight other
   equations (NRL I, Wilson I and II, Frye-Pugh, Anderson, Mackenzie 1960/Kuwahara, Kinsler-Frey, Leroy 1969), none of
   which is in the tree. The check values used are [WZ95] Table IV (NRL II on ITS-90) and [LRG08]'s C0 columns.
3. **Leroy et al. differ from Del Grosso by up to 0.67 m/s on our grid** (eq. (2) minus the tree's Del Grosso, gauge,
   at 30 deg C and 1000 m, 33-37 PSU), beyond their stated +-0.2 m/s. Their 0.2 m/s holds "anywhere in the oceans and
   seas" (p. 2781), i.e. for water that exists; 30 deg C at 1000 m does not. At 0-20 deg C on the same grid the largest
   difference is 0.159 m/s. Against their own tabulated cases (Tables II-IV) eq. (2) minus our NRL II on ITS-90 stays
   within 0.191 m/s.
4. **Four of [LRG08]'s 116 printed C1 values are one unit off in the last digit** (worst 0.00058 m/s: 1566.26658
   printed 1566.266; 1580.16256 printed 1580.162). Their arithmetic is not stated; ours is double precision.
5. **Latitude enters Leroy et al. only through 1.2e-6 Z (Phi - 45)** (0.072 m/s per 60 deg at 1000 m). In the tree it
   comes from `lat_deg` of `envbuild.sound_speed` / `from_temperature_salinity`, default 30 deg (the tree's default for
   the depth-to-pressure conversion of the other formulas). Depth is used directly: no pressure conversion.
6. **The fitted range of Leroy et al. is a sea-water volume, not a box** (their Fig. 1 and Table I: "Neptunian" waters
   below 42 per mil, -2 to about 35 deg C, to 12 km; hot brine spots excluded). The tree warns (`Leroy2008RangeWarning`)
   outside S 0-42, T -2 to 35 deg C, Z 0-12000 m (ours: the box around Fig. 1, read from figure) and does not check the
   T-S-Z combination.

## 1. What was read

| Paper | Pages | Content | Read |
|---|---|---|---|
| [DG74] | 1084 | NRL II: C_STP = C000 + dC_T + dC_S + dC_P + dC_STP, the 19 coefficients; units of T, S, P ("kilograms per square centimeter gauge"); stated standard deviation 0.05 m/s | page image |
| [DG74] | 1085-1088 | Tables I-VII: NRL II minus eight other equations at 0 and 20 kg/cm^2 gauge, 0-1000 kg/cm^2 gauge; text on L II/W (Leroy 1969) | page images |
| [DG74] | 1089-1091 | Figs. 1-4 (deviations), the suggested +-0.3 m/s corrections to Wilson II, references | page images |
| [LRG08] | 2774-2778 | review of NRL II (627 data points, 30 < S < 41 at Z < 2000, 33 < S < 38 and 0 < T < 15 at Z > 2000; kg/cm^2, IPTS-68), UNESCO, Belogol'skii et al.; eq. (1) T90 = 0.99975 T68 | page images |
| [LRG08] | 2779 | eq. (2), the 14-term equation in T (ITS-90, deg C), S (per mil), Z (m), Phi (deg) | page image |
| [LRG08] | 2780-2782 | Tables II-V: C1 (eq. (2)) and C0 (NRL II recalculated by Wong and Zhu, or the merged equation for the Baltic and Black Sea) with P in MPa; Fig. 4; conclusion (+-0.2 m/s) | page images |

## 2. The equations as implemented

- NRL II, IPTS-68 (`del_grosso_sound_speed`, unchanged): the 19 coefficients of [DG74] p. 1084, checked term by term
  (`test_our_19_coefficients_are_del_grossos`): **all 19 equal** the tree's (which were typed from J&R (B.5)).
- NRL II, ITS-90 (`del_grosso_its90_sound_speed`, new, Python only): [WZ95] eq. (2) with Table II (p. 1733), P in
  kg/cm^2 gauge. [WZ95]'s Table IV is printed against P in bars, converted with 1 bar = 1.019716 kg/cm^2 (p. 1732).
- Leroy et al. (`leroy_2008_sound_speed`, formula `leroy_2008`):

      c = 1402.5 + 5 T - 5.44e-2 T^2 + 2.1e-4 T^3 + 1.33 S - 1.23e-2 S T + 8.7e-5 S T^2 + 1.56e-2 Z + 2.55e-7 Z^2
          - 7.3e-12 Z^3 + 1.2e-6 Z (Phi - 45) - 9.5e-13 T Z^3 + 3e-7 T^2 Z + 1.43e-5 S Z                     (2), p. 2779

## 3. Checks (tests/python/test_sound_speed_del_grosso_leroy.py)

| Check | Expected (source) | Got (ours) | Tolerance |
|---|---|---|---|
| our 19 NRL II coefficients against [DG74] p. 1084 | equal | equal (1e-9 m/s over a T, S, P grid) | 1e-9 m/s |
| [WZ95] Table IV, 220 values, P in bars x 1.019716 | printed to 0.001 | worst 0.00053 m/s; unconverted (P as kg/cm^2) 3.6 m/s off | 0.0006 m/s |
| IPTS-68 minus ITS-90 NRL II at the same number for t, 30-40 PSU, 0-30 deg C, 0-1000 bars | within 0.017 ([WZ95] p. 1735) | -0.0160 to -0.0001 m/s; with t68 = 1.00024 t90, within 0.0009 | 0.017 m/s |
| [LRG08] C0 (NRL II on ITS-90) at their P (MPa, 0.01 printed), 66 values | equal | worst 0.0085 m/s (the 0.005 MPa rounding is up to 0.009) | 0.02 m/s |
| [LRG08] C1, 116 values (Tables II-V) | printed to 0.001 | worst 0.00058; 4 one unit off in the last digit | 0.0006 m/s, at most 4 |
| eq. (2) minus our NRL II on ITS-90 at the tabulated cases | within 0.2 m/s (p. 2781) | worst 0.191 m/s | 0.21 m/s |
| eq. (2) minus Del Grosso (tree, gauge), 0-30 deg C, 33-37 PSU, 0-1000 m, lat 30 | 0.2 m/s where water exists | -0.159 to +0.674 (0.159 at 0-20 deg C) | 0.25 at 0-20 deg C; 0.7 overall |
| eq. (2) minus Chen-Millero / TEOS-10 / Mackenzie, same grid | other fits | -0.511 to +0.100 / -0.143 to +0.262 / -0.117 to +0.390 | 0.6 / 0.45 / 0.45 (ours) |

## 4. Not used

- [DG74]'s difference tables against the eight earlier equations: none of those equations is in the tree.
- [LRG08]'s merged Belogol'skii-UNESCO equation (the C0 of Table V): not printed in the paper; Table V's C1 values are
  checked, its C0 are not.
- The Leroy-Parthiot depth-to-pressure algorithm ([LRG08] Refs. 7-8): not read; the tree's other formulas keep
  Saunders (1981).
