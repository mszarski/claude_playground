# Rock outcrop scattering at 100 kHz: Olson, Lyons and Saebo (2016), read for the mesh diffuse layer

**[OLS16]** D. R. Olson, A. P. Lyons and T. O. Saebo, "Measurements of high-frequency acoustic scattering from
glacially-eroded rock outcrops", arXiv:1601.06078v3 (14 April 2016; dated on the page 13 October 2018), the author
version of J. Acoust. Soc. Am. 139, 1833 (2016) (footnote, p. 1). 17 pages. Supplied by the owner (2026-12-09,
`sonar-v6ax`); not in the repository, never committed. Read in full from the page images.

**Distribution (first page, read first):** an arXiv preprint with the Acoustical Society of America's copyright
footnote ("may be downloaded for personal use only"); no distribution limitation and no classification marking. It
is not the distribution-limited report named in `docs/REFERENCES.md`. The paper CITES that report ("APL-UW (1994)",
Technical Report TR-9407, reference list p. 16) for its "generic rock" column of Table II and for a rough-rock curve;
those values are recorded below only as this paper prints them, and the report itself was not opened.

Status words as in `docs/REFERENCES.md`: **confirmed** = read on the page image of [OLS16]; **read from figure** = a
value read off a printed curve; **ours** = our conversion or computation; **via secondary** = another author's value
as [OLS16] prints it. Earlier use in the tree: `configs/sediments.yaml` `rock` (Lambert range and the generic-rock
shear), `tools/boundary_models_study.py`, `python/gpusonar/sim/bottom.py` (the Lambert energy bound).

## 0. What is wrong, missing or risky (read first)

1. **It measures rock, not steel, concrete or a wreck.** Glacially abraded and glacially plucked monzonite outcrops at
   one frequency (100 kHz, HISAS 1030), 7 to 50 degrees grazing. It says nothing about the diffuse strength of a
   corroded, coated or fouled steel plate, a concrete block or a mine casing, nor about 120 to 750 kHz.
2. **The absolute levels rest on a model calibration, not a calibrated sonar.** The HISAS 1030 was "not calibrated in
   terms of its open-circuit receiver sensitivity, s_r, or the source strength, s_0" (p. 8); the product
   s = (s_r s_0)^2 = 7.03e-6 V^2 m^2 was fitted so that the first-order small-slope model of a calibration rock, with
   measured roughness and bounded geoacoustics, matches its data (pp. 10-11). Total uncertainty of each strength:
   about 61 % at 95 % confidence, 6 dB (+2 dB, -4 dB) (p. 12). Every number below carries that bias, the same for all
   sites (`confirmed`).
3. **The smooth (abraded) rock is not Lambertian**; its strength is flatter in angle than sin^2 (Figs. 9, 11), so its
   "equivalent mu" changes with the grazing angle (section 3). The rough (plucked) rock is fitted by Lambert's law.
4. **Two printed rms heights for the same height field:** 2.01 mm (p. 5) and 2.09 mm, kh = 0.86 (p. 10), for the
   high-resolution abraded measurement of Fig. 3(b). We copy both; the difference changes nothing here.

## 1. What [OLS16] measured (confirmed)

**Site and sonar** (p. 8): off Larvik and Sandefjord, Norway, April 2011 (FFI, HU Sverdrup II); HUGIN 1000 HUS AUV with
the HISAS 1030 interferometric SAS at 100 kHz; water about 30 m deep, vehicle about 10 m above the bed; sound speed
about 1452 m/s at the surface and 1456 m/s at the bed (refraction ignored). Seafloor: roches moutonnees in a sediment of
cobble (about 4 cm) in a mud matrix (pp. 8, 10). Resolutions: along-track delta_x 3.14 cm nominal (up to 5 % variation),
range delta_y 3.25 cm (p. 9), both defined as equivalent-power rectangular widths of the ambiguity function.

**Sonar equation** (p. 9, Eq. (4)): |q_i|^2 = (s_r s_0)^2 Gamma sigma_tilde delta_x delta_y cos(theta - theta_0) /
cos(theta), sigma_tilde the unaveraged scattering cross section (per unit area per unit solid angle), Gamma the
partially coherent relative signal gain (taken the same for all pixels by a van Cittert-Zernike argument, pp. 9-10),
theta the local grazing angle from the interferometric bathymetry (slope by a Savitzky-Golay finite difference, windows
of 55 pixels on plucked and 23 on abraded surfaces, p. 8). Spherical spreading and attenuation are removed before
imaging; the pixel q_i is Eq. (3), a weighted delay-and-sum with the beam patterns divided out. Ensembles are formed
in 1-degree grazing bins. Navigation assumed known to lambda/10: residual coherence bias 1 - exp(-pi^2 / 50), 18 %,
carried as an uncertainty (p. 12).

**Calibration rock** (pp. 10-12, Figs. 8-9): an abraded outcrop about 10 m x 5 m, about 0.5 m high, scattering about
7 dB below the surrounding cobble; six aspects (Ra-Rf). Model: first-order small-slope approximation (Voronovich), its
Kirchhoff integral after Gragg et al. (2001) and Drumheller and Gragg (2001), elastic, nine inputs (phi_2, gamma_2,
c_p, c_t, c_w, delta_p, delta_t, rho_b, rho_w), using the abraded roughness of the photogrammetry site (about 5 km
away; "not exactly the same", p. 11). Best fit s = 7.03e-6 V^2 m^2 (Fig. 9). The data show no critical-angle feature;
compressional and shear critical angles are 77 and 63 degrees (p. 11).

**Scattering strength** (Figs. 11, 12; pp. 12-15):

| surface | sites | grazing range measured (deg) | strength at 20 deg (dB) | model fit | ensemble size (pixels) |
| --- | --- | --- | --- | --- | --- |
| glacially abraded (smooth) | R (calibration rock, 6 aspects), S1a, S1b, S2, S3, S4 | about 7 to 42 | -33 to -26 | small-slope approximation agrees within the uncertainty; S1a, S1b, S3 sit above it | 220 to 737, mean 561 |
| glacially plucked (rough) | S1a, S1b, S2, S3, S4 (S1 at two aspects) | about 9 to 50 | -30 to -20 | Lambert, sigma = mu sin^2(theta): mu = -13.7 (S1), -17.4 (S2), -12.3 (S3), -19.0 dB (S4) (legends of Fig. 12) | 1148 to 2525, mean 2109 |
| dropstones on plucked areas | - | - | "about -23 dB", constant | not modelled | - |

- Abraded, 15-25 degrees: "all scattering strength measurements fall within +-4.5 dB of one another" (p. 12).
- Plucked: Lambert parameters "cluster at approximately -13 dB for S1 and S3, and -18 dB for S2 and S4" (p. 14);
  strength "tends to decrease as grazing angle decreases"; variability larger than on abraded surfaces, with correlated
  fluctuations and jumps put down to few facets in an ensemble and poor local slope estimates (p. 14).
- Models on plucked rock (pp. 14-15): kh about 20 and rms slope above 1, outside first-order validity; elastic
  perturbation theory gives -12 dB and the small-slope approximation -1 dB at 20 degrees; "perturbation theory
  overpredicts the scattering strength by 8 dB, and small-slope overpredicts by 19 dB" (p. 15). The authors suggest a
  two-scale (facet-modulated) model instead (p. 15); none is fitted.
- Comparison with earlier data (pp. 1, 15): earlier rock measurements lie between -15 and -22 dB at 20 degrees (Eyring
  et al. 1948 at 24 kHz, Urick 1954 at 55 kHz, McKinney and Anderson 1964 at 100 kHz, Soukup and Gragg 2003 at
  2-3.5 kHz; via secondary), except the APL-UW report's "rough rock", about -8 dB at 20 degrees, whose model curves
  "exceed the maximum possible Lambert's law curve" (p. 1; the report not read). Plucked rock overlaps the upper range
  of mud and sand data in Jackson and Richardson (2007) Ch. 12; abraded rock the lower end (p. 15).

Values read from figure (Figs. 11 and 12; `read from figure`, +-1 dB; bars are the stated 95 % uncertainty):

| site | about 10 deg | about 20 deg | about 30 deg | about 40-50 deg |
| --- | --- | --- | --- | --- |
| abraded R (Ra-Rf) | -32 (at 12) | -31 to -29 | -30 to -28 | - |
| abraded S1a / S1b | -32 / - | -29 / -27 | -28 / -25 | - |
| abraded S2 | -36 | -31 | -29 | -27 to -28 |
| abraded S3 | -28 | - (data 9-15 deg: -28 to -26) | - | - |
| abraded S4 | -32 | -29 | -28 | -28 |
| plucked S1 | -31 | -21 | -20 | -18 to -16 |
| plucked S2 | - | -24 | -26 | -22 to -21 |
| plucked S3 | -27 | -20 | -20 | - |
| plucked S4 | -34 | -25 | -25 | -26 to -26 |

## 2. Roughness and geoacoustics (confirmed)

**Roughness** by stereo photogrammetry of subaerial outcrops near Sandefjord, May 2013 (pp. 3-7). Two Nikon D7000
cameras at 0.5 m and 1 m baselines, 1 m and 2 m above the rock; nominal resolution (160, 158, 77.4) um and
(356, 357, 176) um; 7 x 7 correlation window, so realistic resolution about (1.12, 1.11) mm and (2.49, 2.45) mm,
Nyquist about 449 and 202 m^-1 (p. 4). Spectra by Thomson's multitaper method (NBW 6, 7 windows a direction, 49 in all),
mean plane removed (p. 4).

| surface | rms height | rms slope | 2-D spectrum Phi(u_r) = phi_2 / u_r^gamma_2 (Table III, p. 7) | relative uncertainty eta_Phi |
| --- | --- | --- | --- | --- |
| abraded, low-resolution (2 m) | 13.1 mm | 0.32 | phi_2 = 4.847e-8 m^(4 - gamma_2), gamma_2 = 2.73 | 4.5 % |
| abraded, high-resolution (1 m) | 2.01 mm (p. 5); 2.09 mm, kh = 0.86 (p. 10) | 0.37 | (same fit) | |
| plucked (low-resolution only) | 45.6 mm | 5.2 | phi_2 = 6.083e-3 m^(4 - gamma_2), gamma_2 = 4.36 | 6.2 % |

- Bragg spatial frequencies for the experiment: 105 to 135 m^-1 (2 u_w cos theta, p. 7). Abraded spectra are
  anisotropic below about 200 m^-1 (peaks at 0, -21 and 77 degrees: striae and undulations of about 50 cm), isotropic
  above (weathering pits under 5 mm, shallower than 0.5 mm, judged not to affect 100 kHz scattering since roughness
  below lambda/2 = 7.5 mm "cannot affect the scattered field" to first order, p. 5). Plucked: planar polygonal facets,
  anisotropic peaks at 90 and +-23 degrees up to 150 m^-1 over an isotropic power law (p. 6). Single power law fitted
  to the plucked spectrum though it "appears to have some curvature" (p. 7).
- The plucked spectrum exceeds the abraded by more than three orders of magnitude at low spatial frequency and
  approaches it at high (p. 7, Fig. 7).

**Geoacoustics** (Tables I-II, pp. 2-3): an effective-medium (Hashin-Shtrikman-Walpole) bound on the measured mineral
composition (albite 51 %, orthoclase 24 %, anorthite 9 %, ...; porosity 1.02 +- 0.43 % as water), Voigt averages of
the mineral moduli. Mean (lower-upper bound): c_p 6393 (5945-6842) m/s, c_t 3276 (3198-3353) m/s, rho_b 2708
(2696-2720) kg/m^3, delta_p 0.02 (from a measured Q of about 30 at 100 kHz in saturated granite, Coyner and Martin
1990, via secondary), delta_t 0.04 (= 2 delta_p). Table II also prints a "generic rock" column attributed to the
APL-UW report (already used, marked via secondary, in `configs/sediments.yaml` `rock`) and a generic-granite column
after Bourbie et al. (1987). The strength curve below the critical angle is "insensitive to the compressional and
shear wave speeds contrast, and more sensitive to the density contrast" (p. 12).

## 3. Against the mesh diffuse layer (ours)

The mesh diffuse layer returns mu + 10 log10(cos_in cos_out) per unit area per point
(`configs/materials/mesh_materials.yaml`, `python/gpusonar/sim/mesh_targets.py` `mesh_diffuse_settings`), the cosines
from the facet normal. Monostatic, cos_in = cos_out = sin(theta) with theta the grazing angle on the facet, so the
layer's strength is S(theta) = mu + 20 log10 sin(theta), exactly the Lambert form [OLS16] fits (sigma = mu sin^2 theta,
p. 14). A Lambert mu compares one to one; a measured strength S at grazing theta has the equivalent
mu_eq(theta) = S(theta) - 20 log10 sin(theta) (+9.3 dB at 20 degrees, +15.2 at 10, +6.0 at 30; ours).

| [OLS16] surface | mu or mu_eq (dB) | holds for |
| --- | --- | --- |
| plucked, Lambert fits | -19.0 to -12.3 (printed fits) | 9 to 50 deg grazing, 100 kHz |
| plucked, printed range at 20 deg | -20.7 to -10.7 | 20 deg |
| abraded, printed range at 20 deg | -23.7 to -16.7 | 20 deg only: not Lambertian |
| abraded, read from figure | about -20 to -13 at 10 deg; -25 to -19 at 30 deg; -21 to -18 at 40 deg (S2, S4) | those angles |
| dropstones (-23 dB, constant) | -13.7 at 20 deg | not Lambertian |

Against the placeholders (`ours, unconfirmed`): `corroded_steel` and `concrete` mu = -20 dB lie inside the rock bracket,
at the rough end of the smooth rock and 1 to 7 dB below the rough rock's fits; `smooth_casing` -25 dB lies below every
rock value at 20 degrees (1.3 dB under the smoothest abraded rock) and 5 to 12 dB below the plucked fits. The bracket
holds for 7 to 50 degrees grazing at 100 kHz. Steeper than 50 degrees [OLS16] has no data; below 7 degrees neither.

What it cannot say: the roughness of steel plates, rust scale, concretion or fouling (sigma, spectrum, slopes); the
effect of a much denser and stiffer scatterer (steel's density, about 7850 kg/m^3 as a handbook value not printed here (`unconfirmed`), is about 2.9 times this
rock's; [OLS16] says the level
below the critical angle is "more sensitive to the density contrast", p. 12, but gives no steel case); thin-plate
(elastic) response of a hull; frequency dependence (one frequency). If the abraded rock obeyed first-order
perturbation scaling sigma ~ k^(4 - gamma_2), 330 kHz would be +6.6 dB and 750 kHz +11.1 dB over 100 kHz (gamma_2 =
2.73; plucked, gamma_2 = 4.36: -1.9 and -3.2 dB; ours), but kh is 0.86 at 100 kHz and about 2.8 at 330 kHz, outside the
regime where [OLS16] and Thorsos et al. (2000, via secondary) expect first-order models to hold (p. 10): this
extrapolation is not supported by the paper.

## 4. What it closes, and what it does not

- Closes: a published, open, per-area backscatter strength of a hard rough natural surface at a SAS frequency with
  measured roughness, which brackets the -20 dB placeholders; the plucked-rock Lambert fits already underlie the `rock`
  seabed row (`configs/sediments.yaml`, mu -16 dB, range -23 to -10 dB).
- Does not close: a diffuse strength for any man-made surface (still `ours, unconfirmed`); a roughness of steel; any
  value above 100 kHz. Proposed for the owner in `docs/tasks/SAS_IMAGE_QUALITY.md` section 14: no value change.
- Not verified: the Fig. 11/12 readings (figure); the effect of the calibration rock's assumed roughness (5 km from
  where it was measured) on the absolute level, which the paper folds into its +2/-4 dB.
