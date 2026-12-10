# Blondel, The Handbook of Sidescan Sonar (2009): read for man-made targets, shadows, systems and image conventions

**[B09]** P. Blondel, *The Handbook of Sidescan Sonar*, Springer / Praxis Publishing, Chichester, 2009 ("(c) Praxis
Publishing Ltd, Chichester, UK, 2009", ISBN 978-3-540-42641-7, LCCN 2008924629, imprint page). A copyrighted book: the
owner's copy (344 PDF pages), supplied 2026-12-09 (`sonar-v6ax`); never committed. Only specific values, relations and
short facts are copied here, with page, table, figure and equation; no passages, no figures. Supersedes the
cover-only note `sidescan_handbook_blondel_2009_cover.md` (`sonar-h5es`).

**Distribution (title and imprint pages, read first):** a commercial book with the publisher's copyright notice; no
distribution limitation, no classification marking. It is not the distribution-limited report named in
`docs/REFERENCES.md`. The book cites "APL-UW (1995)" for the Jackson/Williams model and for tabulated seabed values
(pp. 14, 18); that report was not opened.

**What was read** (page images; the text layer is unreadable): front matter and contents (pp. v-ix, list of tables);
Ch. 2 whole (pp. 7-33: acoustics, absorption, scattering, projectors, hydrophones, signal conditioning, new tools,
SAS, performance, Table 2.1); Ch. 3 pp. 35-41 (processing, slant range, backscatter strength); Ch. 4 pp. 62-76
(radiometric and geometric corrections, image statistics, histograms, speckle, sea-surface reflections); Ch. 8 pp.
189-192 (rock outcrops); Ch. 9 whole (pp. 201-222, man-made structures: pipelines, cables, dump sites, harbours,
wrecks, waste, mines); Ch. 10 pp. 223-247 (anomalies and artifacts); Ch. 11 pp. 270-275 (seabed characterisation).
Not read: Chs. 1, 5-7 (geology), most of 8 and 11, 12, references, index.

Status words as in `docs/REFERENCES.md`: **confirmed** = read on the page image of [B09]; **via secondary** = another
author's result as [B09] reports it; **read from figure**; **ours**.

## 0. What is wrong, missing or risky (read first)

1. **No number for any man-made target.** Ch. 9 is image interpretation: no target strength, no backscatter strength
   of steel, concrete, wood, pipe or cable, no per-area strength, no image level of a wreck or mine relative to the
   seabed, no effect of fouling or corrosion in dB. The diffuse placeholders (-20 / -20 / -25 dB) and hull roughness
   get nothing quantitative from it.
2. **No shadow contrast or depth in dB.** The book explains shadows and what fills them (section 3) but prints no
   shadow-to-background level. The only calibrated "dark region" contrast is an oil-patch experiment (9 to 14.4 dB,
   p. 216), absorbing patches on sand, not shadows. The one image-statistics example (TOBI, p. 70) is in 8-bit grey
   levels, not dB.
3. **No source level, receiver sensitivity, self-noise level, noise figure or efficiency of any system.** Self-noise
   is defined qualitatively (p. 21); "sensitivity" and "source level" are named as calibration quantities only
   (pp. 20-21). The book cannot speak to the owner's flat 36 dB self-noise.
4. **No seabed backscatter table.** The only curve is Fig. 2.7 (Briggs et al. 2002, via secondary), with no site,
   frequency or sediment stated in the caption; nothing to set against our Jackson-model rows.
5. **Two printed formulas are probably misprinted (ours):** Eq. (4.6), histogram stretching, prints
   (I_old - I_max) / (I_max + I_min) x (2^n - 1); the rescaling it describes is (I_old - I_min) / (I_max - I_min) x
   (2^n - 1). Lambert's law is described (p. 18) as "a linear function of the square cosine of the incidence angle"
   while Fig. 2.5 draws the incidence angle from the seabed (a grazing angle); the standard form, sin^2 of grazing
   (cos^2 from the normal), is the tree's. Neither is used.

## 1. Acoustics and systems (confirmed unless marked)

- Frequencies of sidescan sonars 1 kHz to 1 MHz (p. 9); "from 6.5 kHz to 1 MHz", resolutions "60 m down to 1 cm"
  (p. 8). Pulses: CW bursts "typically 0.1 ms to 10 ms", range resolution c T / 2 (0.75 m for 1 ms), chirps, Ricker
  (pp. 9-10).
- Absorption: Francois-Garrison, Eqs. (2.2)-(2.5) (pp. 11-12, as the tree's); "0.95 dB/km if transmitted at 10 kHz,
  compared with 124 dB/km at 500 kHz" for "an average depth of 100 m" (p. 12; temperature, salinity and pH not
  stated). Ours: the tree's `absorption_francois_garrison` at 10 C, 35 psu, 100 m, pH 8 gives 0.95 and 123.7 dB/km.
  TOBI's hardware TVG 40 log R + 2 alpha R with alpha = 3.65 dB/km at 30 kHz (p. 37).
- Sound speed: Medwin's quick formula, Eq. (2.6), and a Chen-Millero-Li equation, Eq. (2.7), "+-0.07 m/s" (pp. 13-14);
  not compared here (the tree's formulas are sourced from their originals).
- Beam: "typically ... very narrow in the horizontal dimension (~0.1 deg) and much wider (40 deg-60 deg) in the vertical
  dimension" (p. 20); TOBI's projectors at 30.37 and 32.15 kHz (Fig. 2.9). Far field R >= L^2 / (4 lambda), Eq. (2.8)
  (p. 21). Along-track resolution Delta x = R sin(theta_h), Eq. (2.10); across-track Delta y = c tau / 2 x 1 / cos(beta),
  Eq. (2.11) (p. 31).
- Hydrophones (p. 21): "self-noise is made of the internal noise of the receiver and the noise of any attached
  amplifier electronics"; sensitivity in dB re 1 V / 1 uPa; PZT "characterized by their good sensitivity and low
  self-noise". Additional noise "from the transducers themselves (self-noise) or from neighbouring instruments"
  (p. 22). Echoes "can show differences of 20 dB or more between near range and far range" before equalisation (p. 22).
- SAS (pp. 25-27): l_eq = 2 l_SA = 2 (N_SA - 1) v / PRF + l_r, Eq. (2.9); "typical resolutions are of the order of
  10 cm-15 cm, constant to ranges up to 300 m"; trajectory deviations to about 1/8 of the wavelength; processed SAS
  images "visually indistinguishable" from high-resolution sidescan apart from artefacts such as beam spreading.
- Systems (Table 2.1, p. 33; rows in or near 100 to 900 kHz, as printed):

  | | DSL-120 | Klein System 3000 |
  | --- | --- | --- |
  | operator | WHOI | L-3 Klein Associates Inc. |
  | type | deep-towed | deep-towed |
  | swath width | <= 1 km | 0.9 km and 0.3 km |
  | typical daily coverage | 90 km^2 | < 200 km^2 |
  | frequency (wavelength) | 120 kHz (1.25 cm) | 132 and 445 kHz (1.14 cm and 0.33 cm) |
  | footprint (along x across) | 3.3 x 0.33 m to 13.7 x 0.15 m | metric to sub-metric, depends on range setting |
  | product | imagery, bathymetry | imagery |

  Other systems named with a frequency (text): Klein-5500 at 455 kHz, "0.1 m resolution" (p. 23); Klein 5500-B
  interferometric at 455 kHz, 50 m range, 3.2 cm along x 10 cm across (pp. 215-216); Imagenex 881A "tunable from
  280 kHz to 1.1 MHz by 5 kHz steps" (p. 24); Klein 500 kHz (mines, p. 219); 380 and 384 kHz images (pp. 205, 207,
  213); 500 kHz wreck image (Fig. 9.14). No source level, pulse length, beamwidth or noise for any of them.

## 2. Man-made objects (confirmed, qualitative unless a number is quoted)

- Pipelines: "high acoustic reflectivity", easy to detect when proud; free spans cast shadows; snagged fishing nets
  give a "bright fuzzy acoustic texture" (pp. 202-203, Fig. 9.1; via secondary, Tian 2005). Buried pipelines faint:
  high-frequency penetration too small.
- Harbours: ballast and concrete blocks "will look like the rocks" of Sec. 8.3 (p. 206); sewage diffusers about 3 m
  high cast thin long shadows (p. 206).
- Shipwrecks (pp. 211-215): detected by "reflective pixels" and "the acoustic shadows projected by the portions of the
  shipwreck still proud above the seabed"; wrecks often first seen as "blips"; scour around a wreck leaves "a halo
  (i.e., an area of enhanced backscatter and rougher textures)". F/V Gaul (Barents Sea): at about 100 kHz "only a linear
  white shape, with no resolution"; at 500 kHz the intact hull, bridge, funnels and cranes; "fuzzy, bright structures"
  on the highest points are fishing nets snagged during 25 years on the seabed (p. 215, Fig. 9.14). A wooden Roman wreck
  is not visible at 384 kHz; its amphorae are (pp. 212-213).
- Mines (pp. 218-220, Fig. 9.17, Klein 500 kHz; via secondary, Kozak 1997, Blondel 2000): ground mines of
  glass-reinforced plastic or steel, cylindrical to multi-faceted, "generally difficult to detect". A conventional
  cylindrical mine about 1.4 m x 0.5 m at about 20 m range shows as "one or two very bright pixels at most" and "is
  detected mostly from its shadow"; a "stealth" plastic conical mine about 1 m across and 0.5 m high at about 25 m is
  "mainly detected from its long shadow". Moored mines 1 to 2 m^3 (p. 219).
- Underwater archaeology (p. 221; via secondary, Quinn et al. 2005): organic (wood, leather) and inorganic (metals,
  ceramics, glass, aggregate) materials "could be differentiated from their backscatter levels"; no levels printed.
- Oil patches (pp. 215-216, Fig. 9.15; via secondary, Parthiot et al. 2004): calibrated Klein 5500-B, 455 kHz, sand in
  8.5 m of water: "the acoustic contrast between oil patches and the sedimentary background" 9 dB to 14.4 dB; patches
  as small as 0.3 m detectable "as acoustically absorbent patches".

## 3. What fills shadows and darkens or brightens images (confirmed, qualitative)

- Sea-surface reflections: bright lines parallel to the track at a range about the water depth; multiples at (n + 1)
  times the depth minus the towfish depth (pp. 74-75, Fig. 4.21; Sec. 10.3.2, pp. 228-231). A target can appear two or
  three times (single- and double-surface paths, Fig. 10.5). In rough or rocky terrain strong backscatter "normally
  masks multiple reflections" (p. 231).
- Sidelobes "can also contribute to some unwanted effects, like reflections from the sea surface or strong reflectors
  along their direction" (p. 19); the near-nadir band of high backscatter on all sidescan images (near-normal specular
  and sub-bottom returns, p. 236, Fig. 10.11).
- Sub-surface penetration and volume reverberation: "a few centimeters" at 120 kHz (DSL-120) to several metres at
  6.5 kHz (p. 228); interference fringes (pp. 231-233).
- Noise: rain (raindrops loud at 1 to 50 kHz, seen as "irregular speckle"), other instruments and cross-talk, passing
  ships and icebergs as diffuse noise bands (pp. 227, 236). At maximum range the footprint's "contribution is mainly
  noise" (p. 224). Out-of-range echoes from very reflective targets of a previous ping (pp. 230, 234).
- Fish pens: shadows inverted (narrow near, wide far) when the scatterers are in the water column (p. 211).
- None of these is given a level; the book does not state how far below the seabed a real shadow sits.

## 4. Image conventions (confirmed)

- Display: highest backscatter white, lowest black (p. 63); most packages scale to 0-255 (8-bit) or 0-32,767
  (16-bit); Bell mu-law requantization new = C ln(1 + 2^n raw / 2^m), Eq. (4.2) (p. 62); "many sidescans are still
  uncalibrated" and images then "represent relative backscatter levels" (p. 63).
- TVG and AVG correct range and angle (pp. 63-65, Figs. 4.12-4.13); slant-range correction D = sqrt((c T / 2)^2 - h^2),
  Eqs. (3.2), (4.3), flat seabed assumed (pp. 38, 66); layover and foreshortening on slopes (pp. 243-244, displacements
  to 1,000 m on SeaMARC-II); anamorphosis to a 1:1 aspect (p. 66).
- Image statistics (p. 70, Fig. 4.18): dynamic range D = I_max - I_min, Eq. (4.4); contrast C = (I_max - I_min) /
  (I_max + I_min), Eq. (4.5); the TOBI example: I_min 54, I_max 251, D = 197 (77 % of 8 bits), C = 0.64, mean 122,
  median 116, standard deviation 52; its low-grey peak is the shadows. Histogram equalisation (pp. 72-73).
- Speckle (p. 73): coherent interference; local statistics "approximated by Gaussian or gamma statistics"; no generic
  despeckling; despeckling can lose targets at the resolution limit.

## 5. Against the tree (ours)

- Absorption: the book's two values equal the tree's Francois-Garrison at 10 C, 35 psu, 100 m (above). Agreement only:
  the book does not state its inputs.
- Gallery scaling (`docs/tasks/SAS_IMAGE_QUALITY.md` section 8): our figures are in dB re the seabed mean on a fixed
  -20 to +25 dB window; the book's images are uncalibrated relative grey levels after TVG/AVG and histogram operations,
  so its pictures cannot calibrate ours. It supports the conventions (white = strong, slant-range-corrected ground
  range, TVG-equalised range) the gallery already follows.
- Shadows: the book names multipath (surface bounce, sidelobes), volume/sub-surface returns, noise and out-of-range
  echoes as what makes real shadows non-black; our free-field scenes have only noise and sidelobes (section 8 item 2,
  section 14), as before. No number to hold us over.

## 6. What it closes, and what it does not

- Closes: Table 2.1 system rows near our bands; typical beamwidths, pulse lengths, SAS resolution; absorption check
  values; image-processing conventions; qualitative causes of shadow filling; the mine-from-shadow statement at 500 kHz.
- Does not close: any diffuse, roughness, target-strength, shadow-contrast, self-noise or seabed-backscatter number.
- Not verified: chapters not read (geology); the Fig. 2.7 site and frequency.
