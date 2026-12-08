# Target strength of simple forms and nominal targets: Urick, chapter 9 (tables transcribed for the simulator)

**[U9]** R. J. Urick, *Principles of Underwater Sound*, chapter 9, "Reflection and scattering by sonar targets:
target strength", book pages 291-326 (36 pages). Supplied by the owner (scan of the chapter only); all rights
reserved; not in the repository. **The edition is not shown** on these pages (the running head reads "principles of
underwater sound" with no edition); the chapter's reference list runs to 1980 (refs. 23 and 26), which fits the third
edition (McGraw-Hill, 1983), but that is `unconfirmed`. Read from the page images; Table 9.1 (pp. 303-305, printed
sideways) re-read from 200-dpi renders. Issue `sonar-r6hk`.

Status words as in `docs/REFERENCES.md`: **confirmed** = read on the page image of [U9]; **via secondary** = a result
[U9] cites from another author (every row of Table 9.1 is cited to its references 1-8, listed below the table);
**ours** = our derivation or computation; **figure** = a value that exists only as a printed curve, not transcribed.

## 0. What matters for the simulator (read first)

1. **Reference distance 1 yd.** TS = 10 log (I_r / I_i) with I_r taken 1 yd from the acoustic centre (p. 291).
   For a 1 m reference "all target-strength values referred to 1 yd must be reduced by 0.78 dB" (20 log 1.0936,
   p. 292, `confirmed`). The **formulas** of Table 9.1 are dimensional (t has units of length squared): evaluated
   with lengths in metres they give TS re 1 m directly, and no 0.78 dB enters (ours). The **numbers** of Table 9.3
   and the text are re 1 yd: subtract 0.78 dB for re 1 m.
2. Table 9.1's forms are rigid, immovable, perfectly shaped bodies (p. 302: "no more than crude approximations" for
   real targets). The large-ka forms are physical-optics results, which is what our mesh model computes;
   `tests/python/test_mesh_urick_forms.py` checks the mesh against them (section 4).
3. Table 9.3 is "nominal values useful for first-cut problem solving" (p. 325), measured on floating or submerged
   targets at horizontal incidence. A wreck on the bed seen from above and a truncated-cone bottom mine are not the
   targets of that table; the comparison in section 5 says where ours are implausible.

## 1. Table 9.1 Target strength of simple forms (pp. 303-305, `confirmed` as printed; each row `via secondary`)

The target strength is TS = 10 log t. Columns as printed: form, t, symbols, direction of incidence, conditions,
reference (the number refers to the list under the table, section 1.1). "k = 2 pi / wavelength" throughout.

| Form | t (TS = 10 log t) | Symbols | Direction of incidence | Conditions | Ref. |
| --- | --- | --- | --- | --- | --- |
| Any convex surface | a1 a2 / 4 | a1, a2 = principal radii of curvature; r = range; k = 2 pi / wavelength | Normal to surface | k a1, k a2 >> 1; r > a | 1 |
| Sphere, large | a^2 / 4 | a = radius of sphere | Any | ka >> 1; r > a | 1 |
| Sphere, small | 61.7 V^2 / lambda^4 | V = volume of sphere; lambda = wavelength | Any | ka << 1; kr >> 1 | 2 |
| Cylinder, infinitely long, thick | a r / 2 | a = radius of cylinder | Normal to axis of cylinder | ka >> 1; r > a | 1 |
| Cylinder, infinitely long, thin | (9 pi^4 a^4 / lambda^2) r | a = radius of cylinder | Normal to axis of cylinder | ka << 1 | 3 |
| Cylinder, finite | a L^2 / 2 lambda | L = length of cylinder; a = radius of cylinder | Normal to axis of cylinder | ka >> 1; r > L^2 / lambda | 4 |
| Cylinder, finite (second line) | (a L^2 / 2 lambda)(sin beta / beta)^2 cos^2 theta | a = radius of cylinder; beta = kL sin theta | At angle theta with normal | (as the line above) | 4 |
| Plate, infinite (plane surface) | r^2 / 4 | (none printed) | Normal to plane | (none printed) | (none printed) |
| Plate, finite, any shape | (A / lambda)^2 | A = area of plate; L = greatest linear dimension of plate; l = smallest linear dimension of plate | Normal to plate | r > L^2 / lambda; kl >> 1 | 5 |
| Plate, rectangular | (a b / lambda)^2 (sin beta / beta)^2 cos^2 theta | a, b = side of rectangle; beta = ka sin theta | At angle theta to normal in plane containing side a | r > a^2 / lambda; kb >> 1; a > b | 4 |
| Plate, circular | (pi a^2 / lambda)^2 (2 J1(beta) / beta)^2 cos^2 theta | a = radius of plate; beta = 2ka sin theta | At angle theta to normal | r > a^2 / lambda; ka >> 1 | 4 |
| Ellipsoid | (b c / 2a)^2 | a, b, c = semimajor axes of ellipsoid | Parallel to axis of a | ka, kb, kc >> 1; r >> a, b, c | 6 |
| Average over all aspects: circular disk | a^2 / 8 | a = radius of disk | Average over all directions | ka >> 1; r > (2a)^2 / lambda | 5 |
| Conical tip | (lambda / 8 pi)^2 tan^4 psi (1 - sin^2 theta / cos^2 psi)^-3 | psi = half angle of cone | At angle theta with axis of cone | theta < psi | 7 |
| Any smooth convex object | S / 16 pi | S = total surface area of object | Average over all directions | All dimensions and radii of curvature large compared with lambda | 4, 7 |
| Triangular corner reflector | (L^4 / 3 lambda^2)(1 - 0.00076 theta^2)^2 | L = length of edge of reflector | At angle theta to axis of symmetry | Dimensions large compared with lambda | 5 |
| Any elongated body of revolution | 16 pi^2 V^2 / lambda^4 | V = body volume | Along axis of revolution | All dimensions *small* compared to lambda | 8 |
| Circular plate (small) | (4 / 3 pi)^2 k^4 a^6 | a = radius; k = 2 pi / lambda | Perpendicular to plate | ka << 1 | 8 |
| Infinite plane strip | (1 / 4 pi k) [cos theta sin(2ka sin theta) / sin theta]^2 | 2a = width of strip; theta = angle to normal | At angle theta | ka >> 1 | 8 |
| Infinite plane strip (second line) | k a^2 / pi | (as above) | Perpendicular to strip | ka >> 1; theta = 0 | 8 |

Notes on the transcription (ours): the corner-reflector angle theta is not given a unit on the page (the 0.00076
coefficient suggests degrees: `unconfirmed`). In the infinite-strip row the printed leading factor is
1 / (4 pi k); the bracket is squared as printed. The "Plate, infinite" row prints only r^2/4 and "Normal to plane".

### 1.1 References for Table 9.1 (as printed under the table, p. 305)

1. Physics of Sound in the Sea, pt. III, Nat. Def. Res. Comm. Div. 6 Sum. Tech. Rep. 8:358-362 (1946). (The page
   notes that eqs. 49, 50, 53 and 56 in that reference are in error.)
2. Rayleigh, Lord: "Theory of Sound," vol. II, p. 277, Dover, New York, 1945.
3. Rayleigh, Lord: "Theory of Sound," vol. II, p. 311, Dover, New York, 1945.
4. Kerr, D. E. (ed.): "Propagation of Short Radio Waves," M.I.T. Radiation Laboratory Series, vol. 13,
   pp. 445-469, McGraw-Hill, New York, 1951.
5. Propagation of Radio Waves, Committee on Propagation, Nat. Def. Res. Comm. Sum. Tech. Rep., 3:182 (1946).
6. Willis, H. F.: Unpublished (British) report, 1941.
7. Spencer, R. C.: Backscattering from Conducting Surfaces, RDB Committee on Electronics, Symposium on Radar
   Reflection Studies, September 1950.
8. Ruck, G. T., and others: "Radar Cross-Section Handbook," vols. I and II, Plenum Press, New York, 1970.

## 2. Table 9.2 Methods of target strength reduction (p. 320, `confirmed`)

A list, no values: Wavelength large (low frequencies, compared to all dimensions of the body): volume reduction.
Wavelength small (high frequencies): body shaping; anechoic coatings; viscous absorbers; gradual-transition
coatings; cancellation coatings; quarter-wave layer; active cancellation.

## 3. Table 9.3 Nominal values of target strength (p. 324, `confirmed`; dB re 1 yd)

| Target | Aspect | TS, dB (re 1 yd) | TS, dB re 1 m (ours: -0.78 dB) |
| --- | --- | --- | --- |
| Submarines | Beam | +25 | +24.2 |
| Submarines | Bow-stern | +10 | +9.2 |
| Submarines | Intermediate | +15 | +14.2 |
| Surface ships | Beam | +25 (highly uncertain) | +24.2 |
| Surface ships | Off-beam | +15 (highly uncertain) | +14.2 |
| Mines | Beam | +10 | +9.2 |
| Mines | Off-beam | +10 to -25 | +9.2 to -25.8 |
| Torpedoes | Bow | -20 | -20.8 |
| Fish of length L, in. | Dorsal view | 19 log L - 54 (approx.) | 19 log L - 54.8 |
| Unsuited swimmers | Any | -15 | -15.8 |
| Seamounts | Any | +30 to +60 | +29.2 to +59.2 |

Other values given in the text (re 1 yd, `confirmed` as printed; no table): surface ships, three wartime series at 20
to 30 kHz on 17 ships, beam aspect 37, 21 and 16 dB and off-beam 13, 17 and 14 dB, standard deviations 5 to 16 dB
(p. 314, via secondary: NDRC Sum. Tech. Rep. 8, chap. 24); mines, measured "from about +10 dB within a few degrees of
beam aspect, to much smaller values at intermediate aspects" (p. 315); a worked cylinder example a = 0.2 yd,
L = 1.5 yd, lambda = 0.03 yd (56 kHz): TS = 10 log (0.2 x 1.5^2 / (2 x 0.03)) = 9 dB (p. 315); a torpedo with a
hemispherical nose of radius 0.28 yd: 10 log (0.28^2 / 4) = -17 dB (p. 315); fish at dorsal aspect
TS = 19.1 log L - 0.9 log f - 54.3 (L in inches, f in kHz) or 19.1 log L - 0.9 log f - 62.0 (L in cm), valid for
0.7 < L / lambda < 90 (p. 316, via secondary: Love); humpback whales +7 dB side and -4 dB head at 20 kHz, +2 dB side
at 10 kHz (p. 317); zooplankton: copepods 3 mm about -80 dB, crabs 30 mm -60 dB, squid 100 mm -45 dB (p. 317).
Submarine target strength against aspect, frequency, range and pulse length: Figs. 9.13 to 9.18, figure, not
transcribed. The small-sphere ratio sigma / (pi a^2) = 2.8 (ka)^4 (p. 299) and Fig. 9.6 (figure, not transcribed);
the compressibility/density correction of Fig. 9.7 (figure, not transcribed).

## 4. Our mesh model against Table 9.1 (ours; `tests/python/test_mesh_urick_forms.py`)

Physical-optics facets (`MeshShape`, diffuse layer off), finely tessellated, far field (1000 km), monostatic, 100 kHz,
lengths in metres, both mesh engines (NumPy and C++). Large sphere (a = 0.5 m, ka = 209), ellipsoid along two axes,
finite cylinder at and off broadside, rectangular plate normal and at angle, circular plate normal and at angle,
triangular corner reflector on axis (three-bounce SBR). The forms not tested and why are listed in the test's
docstring (small-ka Rayleigh forms, infinite forms, aspect averages, the conical tip). Results and tolerances: the
test file and `docs/tasks/SAS_IMAGE_QUALITY.md` section 8.

## 5. Our shipped meshes against Table 9.3 (ours; `docs/tasks/SAS_IMAGE_QUALITY.md` section 8)

See that section for the numbers and the verdict (where ours are implausible).
