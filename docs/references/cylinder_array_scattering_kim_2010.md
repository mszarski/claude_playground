# Bistatic scattering from an array of cylinders: Kim, Na, Choi and Lim (2010), read for target strength

**[K10]** E. Kim, J. Na, J. W. Choi (Hanyang University) and S. Lim (LIG Nex1), "Broadband bistatic scattering from
an array of regulary spaced cylinders" (title as printed), Proceedings of the 20th International Congress on
Acoustics, ICA 2010, 23-27 August 2010, Sydney, Australia; 4 pages (the file is named after its first page in the
proceedings, p770; the page numbers printed on the pages are 1-4). Supplied by the owner (2026-12-09; not in the
repository). Read in full (text layer; equations re-read on the page). Issue `sonar-h5es`.

## 0. What matters for the simulator (read first)

1. **Outside our model's regime.** Nine stainless-steel rods, radius a = 5 mm, length 1.3 m, in a 3 x 3 grid at
   d = 0.1 m spacing, 30-130 kHz, i.e. 0.6 < ka < 2.7 (Rayleigh to lower geometric region), measured at 2 m in a
   5 m x 5 m x 5 m tank (p. 2, `confirmed`). Physical optics (our mesh) needs ka >> 1; the rods are also in their own
   near field along the axis (L^2 / lambda = 113 m at 100 kHz, ours). Nothing to compare the mesh against.
2. **Levels printed (p. 3, `confirmed`):** at 90 degrees (side scattering) and at 180 degrees (backscattering) the
   measured target strengths are "approximately -23 to -10 dB" (re 1 m, the paper's definition of TS(f, phi) by the
   sonar equation, p. 3), with peaks periodic in ka (interval 0.34 at 90 degrees, 0.17 at 180 degrees: Bragg
   scattering from the spacing); 0.3 ms pulses up to about 5 dB above 0.1 ms at equal ka.
3. **Coherent against incoherent sum:** the measured TS fluctuates with angle and frequency as the coherent sum of the
   nine cylinders predicts; "the usual incoherent summation never produces such fluctuations" (abstract). Our mesh is
   a coherent physical-optics sum, as the paper recommends for closely spaced scatterers.
4. A consistency check (`ours`): Urick Table 9.1's infinitely long thick cylinder, t = a r / 2 at r = 2 m, gives
   10 log(0.005 x 2 / 2) = -23 dB for one rod, -13.5 dB for nine summed incoherently, up to -4 dB for nine in phase;
   the measured -23 to -10 dB lies in that span. ka of 0.6-2.7 is outside that formula's ka >> 1, so this is an order
   of magnitude only.

## 1. Model and set-up (`confirmed`)

- Scattered pressure of one infinite fluid cylinder by its modal series (eq. (1)), coefficients C_m with density
  contrast g and sound-speed contrast h (eq. (1)); the array as the sum of the nine with their range phases (eqs.
  (2), (3)); TS = 10 log |P_total / P_inc|^2-type ratio (eq. (4); printed as 10 log P_total / P_inc). Modes to 19
  (95 % of the pressure).
- Stainless steel: g = 7.9, h = 3.73 (p. 2). Water 1491 m/s, 23.6 degrees C (p. 2).
- Source Reson TC2116, beamwidth 14.6 degrees at 50 kHz; receiver Reson TC4014 rotated in 1-degree steps over 360
  degrees; CW pulses 0.1, 0.2, 0.3 ms; two runs, 50-120 kHz (2 kHz steps, 1.5 degree steps) and 30-130 kHz (1 kHz,
  1 degree); forward scatter 0-40 and 320-360 degrees overlaps the direct path (p. 2).
- Absorption about 3 x 10^-3 dB/m at 100 kHz, neglected (p. 3, via secondary: Francois and Garrison).

## 2. What [K10] does not give

- No hull, wreck or mine target; no roughness; no diffuse or per-area strength; no image levels.
- The angle- and frequency-resolved levels exist only as figures (Figs. 4-6), not transcribed.
