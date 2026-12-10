# The thermal-noise limit: Mellen (1952), extracted for the simulator

**[M52]** R. H. Mellen, "The Thermal-Noise Limit in the Detection of Underwater Acoustic Signals", J. Acoust. Soc.
Am. 24 (5), 478-480 (September 1952); U.S. Navy Underwater Sound Laboratory, New London; received 11 March 1952 (all
printed on the pages). Supplied by the owner (2026-12-08, `sonar-lhd7`); not in the repository, never committed. Three
pages, read from the page images.

Status words as in `docs/REFERENCES.md`: **confirmed** = read on the page image of [M52]; **ours** = our conversion
or computation.

## 0. What is wrong, missing or risky (read first)

1. **Nothing to change in the tree's thermal term.** `sim/noise.py` `wenz_spectrum_db` has carried
   `thermal = -15 + 20 log10(f_kHz)` (dB re 1 uPa^2/Hz) since the four-term fit was added, from three secondary
   prints of Coates (1990). It equals [M52] Eq. (3) after the unit change below, to the printed digit: the term is now
   `confirmed`. No level set in `sonar-lhd7` moves.
2. **The constants of Eq. (2) do not give Eq. (3) exactly without a sound speed.** [M52] prints T, k and rho c but
   not c; with c = 1500 m/s (ours) Eq. (2) gives -114.77 dB re 1 dyne/cm^2 at 1 kc against the printed -115 (0.23 dB;
   Eq. (3) is printed with "approximately").
3. **Receiver self-noise is now in the tree as an option (`receiver.self_noise`, sonar-lhd7, section 4); its numbers are
   not from [M52].** [M52] p. 480 writes the signal needed for unit electrical S/N with an
   "operating noise factor" 1 + (T/T_a)(F/eta - 1), F the amplifier noise figure and eta the hydrophone's
   electroacoustic efficiency; at high frequency, where T_a approaches T, that factor is F/eta. A sonar file has no
   F or eta, and the simulator no such term: an opt-in candidate that needs hardware figures (`unconfirmed`).
4. Above about 100 kHz the thermal term is the ambient floor: [M52]'s abstract puts its crossing with the sea-noise
   curves "between 50 and 200 kc, depending on sea state" (confirmed); in the tree's fit at 5 m/s it is 3.8 dB of the
   total at 120 kHz and 17 to 33 dB at 300 to 750 kHz (ours, table in section 3).

## 1. What [M52] prints (confirmed)

- Eq. (1), p. 478: the density of compressional modes per unit volume, dN/df = 4 pi V_0 f^2 / c^3.
- Eq. (2), p. 478, the equipartition (Rayleigh-Jeans) result: <P^2> df = (4 pi f^2 / c^2) k T rho c df
  [(dynes/cm^2)^2 / sec], <P^2> the mean square noise pressure in a band one cycle wide, rho the density.
- Constants, p. 478: T = 283 deg Abs., k = 1.37 x 10^-16 ergs/degree Abs., rho c = 1.54 x 10^5 gm/cm^2 sec.
- Eq. (3), p. 478: **L_n = -115 + 20 log f (db // 1 dyne/cm^2)** (printed "L_n ≈"), f in kilocycles, L_n the
  thermal-noise level for a one-cycle band. Frequency dependence: +20 dB a decade, "+6 db/octave" (abstract).
- Abstract: measured sea noise exceeds thermal noise below 25 kc; the extrapolated sea-noise curves (-5 db/octave)
  meet the thermal spectrum between 50 and 200 kc, by sea state. Fig. 1 (p. 479): the comparison, 1 to 1000 kc.
- Eq. (4), p. 479: the ambient noise written with an equivalent acoustic temperature T_a(f) in place of T.
- Eqs. (5)-(8), pp. 479-480, and the last unnumbered equation of p. 480: the hydrophone's sensitivity from
  reciprocity, Nyquist's 4 K T df across the radiation resistance, and
  I_s(S/N=1) = D(theta, phi) (4 pi f^2 / c^2) K T_a Delta f [1 + (T/T_a)(F/eta - 1)].
  p. 480: "at 10 kc T_a/T ≈ 100 for sea state zero"; a 3 dB loss when F/eta is about 0.01 of that.

## 2. The unit change (ours)

1 dyne/cm^2 = 0.1 Pa = 10^5 uPa, so dB re 1 dyne/cm^2 + 100 = dB re 1 uPa; a one-cycle band is 1 Hz:
**NL_thermal = -15 + 20 log10(f_kHz) dB re 1 uPa^2/Hz.** This is `sim/noise.py`'s term bit for bit
(`tests/python/test_fls_receiver_noise.py` holds the two equal and Eq. (2) to Eq. (3) within 0.3 dB).

## 3. What it does to the FLS and SAS bands (ours; wind 5 m/s, shipping 0.5, at the centre frequency)

| sonar | f_c, kHz | Wenz total, dB re 1 uPa^2/Hz | without the thermal term | thermal alone |
| --- | --- | --- | --- | --- |
| `fls_120k` | 120 | 28.9 | 25.1 | 26.6 |
| `fls_170k` | 170 | 30.3 | 22.1 | 29.6 |
| `sas_auv` | 200 | 31.4 | 20.7 | 31.0 |
| `fls_300k` | 300 | 34.6 | 17.2 | 34.5 |
| `fls_330k`, `fls_330k_3d`, `sas_minsas120` | 330 | 35.4 | 16.4 | 35.4 |
| `fls_400k` | 400 | 37.1 | 14.7 | 37.0 |
| `sas_uhf_600k` | 600 | 40.6 | 11.2 | 40.6 |
| `fls_750k` | 750 | 42.5 | 9.3 | 42.5 |
| `sas_rail` | 2720 | 53.7 | -1.9 | 53.7 |

Every level the tree uses already includes the thermal term, so this table is a check, not a change.

## 4. The operating noise factor as the simulator uses it (sonar-lhd7)

[M52] p. 480 (confirmed): the amplifier output noise in pressure terms is (4 pi f^2 / c^2) K T_a Delta f
[1 + (T/T_a)(F/eta - 1)], T "room temperature", T_a the equivalent ambient temperature (Eq. (4)), F the amplifier noise
figure, eta = R_A / (R_A + R_L) the hydrophone's electroacoustic efficiency (Eq. (6)). Multiplied out, the term over the
ambient one is (4 pi f^2 / c^2) K T (F/eta - 1) Delta f: the thermal spectrum at the receiver's temperature times
(F/eta - 1), independent of T_a (ours, algebra). `sim/noise.py` `self_noise_level_db` is that, with Eq. (3) for the
thermal spectrum at 283 K and T/283 K for another T; the alternative form `{level_db}` is the same quantity given
directly as an input noise density. [M52] takes F, eta and T_a constant over a band with f >> Delta f; the simulator adds
the self-noise white at the record's centre frequency accordingly.

Numbers [M52] prints for the factor (confirmed, p. 480): at 10 kc, T_a/T is about 100 at sea state zero, and with a good
amplifier "the hydrophone efficiency need only be 1 percent" for a 3 dB loss. It gives no typical F or eta for a
high-frequency receiver. The figure in the FLS sonar files, F = 3 dB and eta = 0.1 (F/eta = 13.0 dB, self-noise
12.8 dB over the thermal floor), is **ours, unconfirmed**: a low-noise preamplifier and a broadband receive efficiency
of 10 %, inside a plausible range F/eta 3 to 23 dB (F 1 to 6 dB, eta 0.03 to 0.5). Generic searches (2026-12-08) found
no open data sheet or paper with a hydrophone/preamplifier noise figure, receive efficiency or equivalent self-noise
between 100 kHz and 3 MHz: published hydrophone self-noise data stop at 30 to 100 kHz, and one paper on Tonpilz
efficiency was behind a login.

Since `sonar-v6ax` (2026-12-09): two owner-supplied documents give the equivalent noise pressure of a hydrophone plus
preamplifier as amplifier noise over sensitivity, flat in frequency below resonance (`transducers_butler_2018.md`,
`hydrophone_self_noise_chen_2019.md`). With our -190 dB design sensitivity and a "typical" 20 nV/sqrt(Hz) preamplifier
that is 36 dB re 1 uPa^2/Hz, +9.4 dB over this floor at 120 kHz falling to -17.7 dB at 2.72 MHz, against the general
figure's constant +12.8 dB (ours; `docs/tasks/SAS_IMAGE_QUALITY.md` section 14). Neither reaches above about 200 kHz or
prints an efficiency; the general figure stays `ours, unconfirmed`.
