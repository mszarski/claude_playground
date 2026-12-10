# Self-noise of a hydrophone with preamplifier: Chen et al. (2019), read for the receiver self-noise option

**[C19]** Y. Chen, L. Zhou, X. Guo, T. He and J. Zhang (Hangzhou Applied Acoustics Research Institute), "Modelling,
measurement and optimization of self-noise of hydrophone with preamplifier", MATEC Web of Conferences 283, 05004
(2019), FCAC 2018, doi:10.1051/matecconf/201928305004. 4 pages. Supplied by the owner (2026-12-09, `sonar-v6ax`); not
in the repository, never committed.

**Distribution (first page, read first):** open access, Creative Commons Attribution 4.0 (footer, p. 1); no
limitation. Read in full from the page images.

Status words as in `docs/REFERENCES.md`: **confirmed** = read on the page image; **read from figure**; **ours**.

## 0. What is wrong, missing or risky (read first)

1. **Low frequency only.** The measured spectra run from 10 Hz to 100 kHz (Figs. 5-6) and the one printed level is at
   1 kHz; the hydrophone's sensitivity against frequency is not given, so nothing at 120 kHz and above follows without
   our assumption of a flat sensitivity.
2. **Equation (2) has a typographical oddity:** the text calls the "hydrophone quality factor" H = M^2 C_H "the square
   of hydrophone sensitivity M^2 plus hydrophone capacitance" (p. 2) where Eq. (3) is a product; we read the product.
3. No efficiency, noise figure or F/eta is printed; the model is in voltage and current noise, as [B18] Sec. 2.3
   (`docs/references/transducers_butler_2018.md`).

## 1. What [C19] prints (confirmed)

- Equivalent circuit (Fig. 1): hydrophone C_H in series with its loss resistance R_H, source e_S; preamplifier input
  resistance R_i, gain A; noise model (Fig. 2): e_H (thermal of R_H), e_Ri (thermal of R_i), amplifier voltage noise
  e_A and current noise i_A. Thermal noise e_R^2 = 4 k T R, k = 1.38e-23 J/K (Eq. (1)).
- **Equivalent noise pressure at the electrical terminals** (Eq. (2), p. 2), M the sensitivity, omega = 2 pi f, C_Ci the
  input (cable) capacitance:

  P_IN = sqrt{ 4 k T tan(delta) / (omega C_H M^2) + (1 / M^2) [ e_A^2 + R_i^2 i_A^2 / (1 + omega^2 R_i^2 (C_Ci + C_H)^2)
  + 4 k T R_i / (1 + omega^2 R_i^2 (C_Ci + C_H)^2) ] }.

  The first term (hydrophone internal losses) "was the lowest limitation that could be achieved"; the second is the
  preamplifier's (voltage noise, current noise, input-resistance thermal noise). "Usually, electronic noise was higher
  than thermal noise" (p. 2).
- Quality factor H = M^2 C_H (Eq. (3)): the equivalent noise pressure falls as H rises; H is fixed by the volume of
  sensitive material, whatever the series or parallel wiring of the elements (p. 2).
- Findings (p. 3): current noise (from the operational amplifier) dominates at low frequency, voltage noise "when the
  frequency was above 1 kHz"; raising the input resistance lowers its thermal-noise share.
- Measurement (pp. 3-4): IEC 60500:2017 definitions (equivalent noise pressure spectral density = equivalent bandwidth
  noise pressure in 1 Hz); a vacuum-pumped, isolated steel barrel; NI PXIe-4498 card (7 nV/sqrt(Hz) at 1 kHz).
- **RHSA30** (p. 3): a 30 mm piezoceramic sphere, integral preamplifier, 15 m cable, "typical sensitivity of -173 dB
  with 20 dB preamplifier gain" (so about -193 dB at the element, ours). After optimisation "the equivalent noise
  pressure spectral level of RHSA30 hydrophone was close to 30 dB" at 1000 Hz, "much lower than Seastate Zero"
  (abstract, p. 3).
- Read from figure (Fig. 5, the output noise spectral density, dB re 1 V/sqrt(Hz), +-2 dB): after optimisation about
  -140 at 1 kHz and flat at about -143 to -145 from 5 kHz to 100 kHz; before optimisation about -133 above 5 kHz.
  Fig. 6: the new operational amplifier's self-noise about -145 dB re 1 V/sqrt(Hz), flat above 1 kHz.

## 2. Against the tree (ours)

With a sensitivity flat to 100 kHz (not given; ours), Fig. 5's flat output noise is an equivalent noise pressure of
about 28 to 30 dB re 1 uPa^2/Hz to 100 kHz, which is 3 to 5 dB above Mellen's thermal floor at 100 kHz (25 dB) and
would be under it above about 180 kHz. Like [B18], [C19] puts a voltage-noise-limited front end at a flat equivalent
noise pressure, so its excess over the thermal floor falls 20 dB a decade; the tree's option keeps a constant +12.8 dB.
The level and the shape agree with [B18]'s 20 nV/sqrt(Hz) at -190 dB (36 dB) within its sensitivity difference.

## 3. What it closes, and what it does not

- Closes: the full equivalent-noise-pressure formula with current noise and input resistance (Eq. (2)); a second
  printed self-noise level (30 dB re 1 uPa/sqrt(Hz) at 1 kHz for a -193 dB, 30 mm sphere); the IEC 60500 definitions.
- Does not close: any value above 100 kHz, any efficiency or noise figure, any array element.
- Not verified: Fig. 5-6 readings; the sensitivity curve of the RHSA30.
