# Hydrophones, preamplifiers and self-noise: Butler (2018), read for the receiver self-noise option

**[B18]** S. C. Butler, "Properties of Transducers: Underwater Sound Sources and Receivers", NUWC-NPT Technical
Document 12,289, Naval Undersea Warfare Center Division Newport, 19 December 2018 (sponsor ONR; 53 numbered pages,
55 PDF pages; the owner's copy is DTIC AD1068326). Supplied by the owner (2026-12-09, `sonar-v6ax`); not in the
repository, never committed.

**Distribution (cover, read first):** "Approved for public release; distribution is unlimited." (cover and SF 298
block 12); classification U/U/U, limitation SAR. It is not the distribution-limited report named in
`docs/REFERENCES.md`. Read: contents, Sec. 2.1 (the projector example, pp. 6-11, for the circuit constants and
efficiency), Sec. 2.2 (the hydrophone, pp. 18-24), Sec. 2.3 (preamplifiers and self-noise, pp. 24-27), Sec. 2.5 and
the summary (pp. 39-41); Secs. 2.4 (vector sensors) and the projector types (pp. 12-18) skimmed in the text layer
only: nothing on receiver noise there.

Status words as in `docs/REFERENCES.md`: **confirmed** = read on the page image of [B18]; **read from figure** = read
off a printed curve; **ours** = our computation; **via secondary** = another author's value as [B18] prints it (most
of Sec. 2.3's figures are from its refs. 47-48, not read).

## 0. What is wrong, missing or risky (read first)

1. **Nothing above about 200 kHz.** The highest-frequency hydrophone in [B18] is the F42D sphere (resonance read at
   about 170-200 kHz, Fig. 30); the self-noise example (H56) runs to 65 kHz. Every statement below about 120 kHz to
   2.72 MHz is our extrapolation of its formulas with our own design sensitivity (`ours`).
2. **[B18] parameterizes self-noise differently from the simulator.** The tree's option is Mellen's (1952) operating
   noise factor F/eta over the thermal floor, so its self-noise rises 20 dB a decade with the thermal spectrum.
   [B18]'s hydrophone-plus-preamplifier noise is a voltage noise referred to the water through the sensitivity: with
   a flat sensitivity and a flat preamplifier voltage noise (its Fig. 33 above about 10 kHz) the equivalent noise
   pressure is FLAT in frequency. Above a few hundred kHz the two shapes part by 10 to 30 dB (section 3).
3. **No receiving efficiency against frequency is printed.** [B18] names the electroacoustic efficiency eta_ea among
   the quantities measured from in-air and in-water admittance (p. 9) and says a piston small against the wavelength
   radiates little (low R_rad, "an inefficient projector", p. 8), but gives no eta for any hydrophone or band. The
   eta = 0.1 of the sonar files stays `ours, unconfirmed`.
4. **No tabulated self-noise of a high-frequency array element.** The numbers are for single measurement hydrophones
   (H56; with Chen et al. 2019, `docs/references/hydrophone_self_noise_chen_2019.md`, an RHSA30).

## 1. What [B18] prints (confirmed unless marked)

**Sensitivity** (pp. 18-19): M_o = V_out / p_in, RVS = 20 log M_o dB re 1 V/uPa (open circuit). "Typical hydrophone
transducers have a receiving voltage sensitivity level of -200 dB to -180 dB re 1V/uPa" (p. 19). AN/SQS-23 element:
-156 dB at 5 kHz; peak at the anti-resonance f_a (Fig. 25, about -150 dB near 6.8 kHz, read from figure).

**Capacitance and sensitivity relations** (pp. 21-23): below resonance the hydrophone is a Thevenin source V_out in
series with its free capacitance C_f; V_out = (C_x / (C_x + C_o)) E_p with C_o = C_f (1 - k^2) clamped, C_x = phi^2 C_c,
E_p = F_p / phi. "For two cylinders wired in parallel the sensitivity would stay the same but the capacitance would
double" (p. 22). Worked values:

| element | C_f | C_o | RVS (dB re 1 V/uPa) | f_r / f_a | page |
| --- | --- | --- | --- | --- | --- |
| PZT-5A radial cylinder, OD 50.8 mm, ID 45.7 mm, h 25.4 mm | 22.8 nF | 20.2 nF | -191.3 (circuit), -191.2 (M_o = g_31 a_m) | 18.6 / 19.8 kHz | 21-22 |
| PZT-4 sphere F42C, OD 2.54 cm, wall 3.2 mm | 5.5 nF | 3.7 nF | -198.4; -206 at the end of a 30 m cable (8 nF added) | 81.6 / 100.2 kHz | 23 |
| F42A / B / C / D (5, 3.81, 2.54, 1.27 cm) | - | - | about -194, -197, -206, -207 flat below resonance (read from figure, Fig. 30) | resonance peaks read at about 45, 60, 90 and 170-200 kHz | 23-24 |
| H56 measurement hydrophone (PZT, integral preamplifier, gain 12 dB) | about 100 pF (p. 25) | - | FFVS -171 with preamplifier (-183 without), rising to about -162 near 60 kHz (read, Fig. 32) | usable 10 Hz to 65 kHz | 25-26 |

Material constants printed: PZT-4 tan delta "0.01 typical" (p. 9), K^T 1300, k_33 0.7, d_33 285e-12 m/V; PZT-5A d_31
171e-12 m/V, s_11^E 16.4e-12 m^2/N, k_31 0.34, K^T 1700, g_31 11.4e-3 V m/N (pp. 9, 21-22).

**Self-noise** (pp. 24-25, Sec. 2.3):

- Noise sources named: sea environmental noise, ambient acoustic noise, hydrophone self-noise, amplifier self-noise.
  "The hydrophone self-noise is the electrical noise in the stiffness-controlled regime (below resonance) due to
  thermal agitation caused by electrical and mechanical losses of the hydrophone": Johnson noise E_n^2 = 4 K T Delta f
  R, K = 1.381e-23 J/K, T = 290 K, R "the radiation and loss resistances" (p. 24).
- At low frequency the loss is the equivalent series resistance of the dielectric loss, R_s = tan(delta) / (omega C)
  (p. 24); 20 log E_n = -198 dB + 10 log R_s + 10 log Delta f (p. 24; -198 dB = 10 log10(4 K T) at 290 K, -197.95, ours).
- **Equivalent noise pressure** (p. 25): p_n = E_n / M_o, so **20 log p_n = -198 dB + 10 log R_s + 10 log Delta f - RVS**
  (dB re 1 uPa in the band Delta f). Both the hydrophone's and the preamplifier's equivalent noise pressure "should be
  below that of the ambient ocean noise level".
- **H56 example** (p. 25): preamplifier voltage noise at 1 kHz -155 dB re 1 V/sqrt(Hz), "or 20 nV/sqrt(Hz) with a 100
  pF capacitor across the input. This is a typical noise level of some preamplifier designs (some are as low as 2
  nV/sqrt(Hz))". The H56 hydrophone's equivalent noise at 1 kHz is 25 dB re 1 uPa/sqrt(Hz), about 19 dB under sea state
  zero (44 dB re 1 uPa/sqrt(Hz)), for a sensitivity of -183 dB, 100 pF, tan delta 0.006 (R_s 10 kohm); the hydrophone's
  own equivalent voltage noise is -158 dB re 1 V/sqrt(Hz), "slightly lower than the preamplifier noise level" (refs.
  25, 47-50; via secondary for the measurement).

Read from figure (Figs. 33 and 34, from ref. 48, Henriquez; `read from figure`, +-2 dB):

| frequency | H56 amplifier noise voltage (dB re 1 V/sqrt(Hz), 100 pF source) | H56 equivalent noise pressure (dB re 1 uPa^2/Hz) | the figure's thermal limit | Mellen Eq. (3), ours |
| --- | --- | --- | --- | --- |
| 0.1 kHz | -144 | 40 | - | -35 |
| 1 kHz | -155 (printed) | 25 (printed) | - | -15 |
| 10 kHz | -161 | 18 | about 7 | 5 |
| 30 kHz | -162 | 16 | about 13 | 14.5 |
| 45-50 kHz | -163 | 16 (meets the sea-state-zero curve and the thermal line) | about 16 | 18.1-19.0 |
| 65-70 kHz (H56 near resonance) | -163 | about 10 (minimum) | about 18 | 21.3-21.9 |
| 100 kHz | - | about 15 | about 22 | 25.0 |

The figure's thermal line runs about 2-3 dB under Mellen's Eq. (3) (read; the convention of ref. 48 not read). The
noise voltage of the amplifier flattens above about 10 kHz (Fig. 33) while the theoretical thermal noise voltage of
the source falls (dashed line, Fig. 33).

## 2. What [B18] gives in Mellen's terms (ours)

Mellen's self-noise term is thermal x (F/eta - 1). Read against Mellen's Eq. (3), the H56 curve of Fig. 34 implies
(F/eta - 1) of about +13 dB at 10 kHz, +1.5 dB at 30 kHz and -11 dB near 65 kHz, i.e. F/eta about 13.2, 3.8 and 0.3 dB
(ours, from figure readings, +-2 dB). Below resonance the receiving efficiency is low and F/eta large; near resonance a
good measurement hydrophone with a low-noise preamplifier is at the thermal floor (F/eta under 1 dB). The 13.0 dB of
the sonar files is what this one hydrophone shows about a decade below its resonance, not at it.

## 3. Applied to our sonars (ours; formula from p. 25, inputs named)

Inputs: our design sensitivity -190 dB re 1 V/uPa (`receive.sensitivity_db` of `fls_120k` ... `sas_uhf_600k`, ours,
unconfirmed); [B18]'s preamplifier voltage noise e_n = 20 nV/sqrt(Hz) ("typical"), 2 nV/sqrt(Hz) ("as low as") and
about 7 nV/sqrt(Hz) (H56 above 10 kHz, read); for an element as insensitive as the F42C on a 30 m cable, -206 dB
(p. 23). Amplifier term: L = 20 log e_n - RVS, flat in frequency. Dielectric-loss term (below resonance only): with
tan delta 0.006-0.01 and 100 pF to 1 nF it is -12 to +13 dB re 1 uPa^2/Hz from 120 kHz to 2.72 MHz at -190 dB, at least
14 dB under the thermal floor at every band: negligible. The current-noise term is not printed in [B18] (Chen et al.
2019 print the full form).

| preamplifier e_n, element RVS | equivalent noise pressure (dB re 1 uPa^2/Hz) |
| --- | --- |
| 2 nV, -190 dB | 16 |
| 7 nV, -190 dB | 27 |
| 20 nV, -190 dB | 36 |
| 20 nV, -206 dB | 52 |

Self-noise over Mellen's thermal floor (dB), against the tree's general figure (+12.8 dB at every band):

| band | thermal (dB) | 16 (2 nV, -190) | 27 (7 nV, -190) | 36 (20 nV, -190) | 52 (20 nV, -206) | tree |
| --- | --- | --- | --- | --- | --- | --- |
| 120 kHz | 26.6 | -10.6 | +0.4 | +9.4 | +25.4 | +12.8 |
| 170 kHz | 29.6 | -13.6 | -2.6 | +6.4 | +22.4 | +12.8 |
| 300 kHz | 34.5 | -18.5 | -7.5 | +1.5 | +17.5 | +12.8 |
| 330 kHz | 35.4 | -19.4 | -8.4 | +0.6 | +16.6 | +12.8 |
| 400 kHz | 37.0 | -21.0 | -10.0 | -1.0 | +15.0 | +12.8 |
| 600 kHz | 40.6 | -24.6 | -13.6 | -4.6 | +11.4 | +12.8 |
| 750 kHz | 42.5 | -26.5 | -15.5 | -6.5 | +9.5 | +12.8 |
| 2.72 MHz | 53.7 | -37.7 | -26.7 | -17.7 | -1.7 | +12.8 |

Read plainly: with our own -190 dB design sensitivity and [B18]'s "typical" 20 nV/sqrt(Hz) preamplifier, the tree's
+12.8 dB is 3.4 dB too high at 120 kHz, 12.2 dB at 330 kHz, 19.3 dB at 750 kHz and 30.5 dB at 2.72 MHz; with the
quieter amplifiers it is too high everywhere; only a much less sensitive element (-206 dB) puts the self-noise above
the tree's at 120 to 600 kHz. The source fixes neither our sensitivity nor our preamplifier, so it cannot set the
number; it does say the shape (a flat equivalent noise pressure, not one rising with the thermal floor) for a
voltage-noise-limited front end below resonance.

## 4. What it closes, and what it does not

- Closes: the formula for the equivalent noise pressure spectrum level of a hydrophone plus preamplifier (p. 25), a
  typical and a best preamplifier voltage noise (p. 25), the sensitivity range of typical hydrophones (p. 19), the
  capacitance and sensitivity relations of cylinders and spheres (pp. 21-23), and one measured self-noise curve to
  100 kHz (Fig. 34, via secondary).
- Does not close: any self-noise, efficiency or preamplifier figure from 120 kHz to 2.72 MHz; the sensitivity and
  capacitance of our (unbuilt) array elements; cable and multiplexer losses of an array.
- Not verified: the Fig. 30, 32-34 readings (figures); refs. 47-50 not opened.
