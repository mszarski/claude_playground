# Munitions near a sediment: SERDP MR-2231 final report (Kargl 2015), read for target levels

**[K15]** S. Kargl, "Acoustic Response of Underwater Munitions near a Sediment Interface: Measurement Model
Comparisons and Classification Schemes", Final Report, SERDP Project MR-2231, University of Washington (APL-UW),
April 2015 (title, project, author and date as printed on the cover; the PDF's metadata title reads "SERDP MR-1665
Final Report", a leftover from the predecessor project). **Distribution Statement A** on the cover (approved for
public release). Supplied by the owner (2026-12-09; not in the repository). 112 PDF pages; report page n is PDF page
n + 8. Read: cover, contents, lists of figures and tables, abstract and background (pp. 1-2), the target and image
passages of Sec. II (pp. 12-15, 21-22), all of Sec. III.A-C (pp. 22-36), the conclusion (pp. 41-43) and Table B1
(p. 54); the rest (experiment logs, Appendices A-C configuration notes, classification ROC details) skimmed in the
text layer only. Issue `sonar-h5es`.

Status words as in `docs/REFERENCES.md`; **read from figure** = a value read off a printed curve or colour scale,
never a printed number.

## 0. What matters for the simulator (read first)

1. **Its band is not ours.** The calibrated target-strength work is at 1-30 kHz (GULFEX12, TREX13; a 30-50 kHz source
   failed, p. 12); a 110-190 kHz band was used only in BAYEX14 for an image (Fig. 9(a), p. 22), with no target
   strength. Our mesh scenes run at 120-750 kHz.
2. **Its targets are small elastic munitions on or in sand and mud**, not hulls: 100- to 155-mm shells, a 152-mm
   round, an 81-mm mortar, solid and hollow aluminium cylinders, a pipe, scuba tanks, drums, a rock, a tyre (Table B1,
   p. 54; list p. 21). Their responses are dominated by elastic resonances and by the bottom paths (Eq. (2)), which a
   rigid physical-optics mesh does not model.
3. **Almost every level is a colour scale or a curve**, so nothing is transcribed as a printed number. The one printed
   absolute-level comparison is Fig. 6 (broadside TS of the solid 2:1 aluminium cylinder, 1-30 kHz). We compared our
   mesh with it in section 3 (`ours`, read from figure).
4. **No diffuse or per-area strength** of any man-made surface, and the SAS images are not calibrated in scattering
   strength (Fig. 5's scale is 94-154 "dB" with no reference).
5. Physical statements worth keeping (`confirmed`): fine surface features (grooves and ridges of a few millimetres,
   spaced about a wavelength) change the acoustic colour above about 15 kHz (p. 27); an air-filled and a water-filled
   105-mm shell of the same geometry differ strongly near 90 degrees (nose at the rail; p. 35); targets in mud bury
   and the smaller ones vanish from the 110-190 kHz image (p. 22).

## 1. The model as printed (`confirmed`)

- Far field of a free target: p_t ~ p0 f(theta, phi, omega) exp(i k1 r) / r; f has units of length (p. 30, via
  secondary: Williams et al.).
- Target near a flat interface, ray paths with at most one bottom interaction each way, source and receiver
  co-located (p. 31, Eq. (2)): P(omega) = [f1 e^{i omega t0} / d0^2 + 2 L(theta2) f2 e^{i omega t2} / (d0 d1) +
  L^2(theta4) f4 e^{i omega t4} / d1^2] r0 P_src(omega), t0 = 2 d0 / c1, t2 = (d0 + d1) / c1, t4 = 2 d1 / c1. The four
  paths: direct, two reciprocal bistatic paths through the bottom, and the double-bottom backscatter.
- Fluid-sediment reflection (p. 31, Eq. (3)): L(theta) = [rho sin theta - sqrt(K^2 - cos^2 theta)] /
  [rho sin theta + sqrt(K^2 - cos^2 theta)], rho = rho2 / rho1, K = (1 + i delta) / nu, nu = c2 / c1.
- Monostatic angles for an axisymmetric target parallel to the bottom (p. 32, Eq. (6)): phi_cyl = asin(cos theta_g
  sin psi), theta_cyl = acos[cos theta_g cos psi / (1 - cos^2 theta_g sin^2 psi)^{1/2}] (via secondary: Williams).
- Hybrid FE: N x 2-D azimuthal Fourier modes plus a Helmholtz-Kirchhoff integral; tabulated 1-30 kHz in 200 Hz
  steps, incidence -90 to 90 degrees in 1 degree, receivers 0-180 degrees (p. 32).

Our simulator has the four-path structure in kind (a mesh above a seabed with image paths, `sas_auv_mesh_multipath`),
not this formula; nothing is adopted from it.

## 2. Values printed (`confirmed`)

Materials and environment:

| Quantity | Value | Page |
| --- | --- | --- |
| Aluminium (FE) | rho = 2700 kg/m^3, c_l = 6568 m/s, c_s = 3149 m/s | 26 |
| Mild steel (FE) | rho = 7710 kg/m^3, c_l = 5890 m/s, c_s = 3240 m/s | 27 |
| Sand sediment (FE, PondEx10) | rho1 = 2000 kg/m^3, c1 = 1694 + i 13.55 m/s (viscous fluid) | 26 |
| Water | 1464 m/s (PondEx10); 1530 m/s (TREX13, GULFEX12); 1000 kg/m^3 | 31 |
| Mud (BAYEX14, initial comparison) | 1300 kg/m^3, 1550 m/s (from measurements near the TREX13 site); layer 15 to more than 30 cm over hard sand; water about 8 m, sound speed about 1524 m/s at the sonar | 21 |

Targets with dimensions as printed (p. 21): solid 5:1 aluminium cylinder 38.1 cm x 7.62 cm diameter; solid 3:1
aluminium cylinder 91.4 cm x 30.5 cm; 2:1 aluminium pipe 61 cm x 30.5 cm, 0.95 cm wall; solid 2:1 aluminium cylinder
61 cm x 30.5 cm; a 30 cm radius stainless-steel spherical shell. Wavelength about 4.9 cm at 30 kHz; groove depth,
height and width "on the order of a few millimeters" (p. 27).

Geometry and imaging: SAS images 30 x 40 m^2, cells 6.67 x 6.67 cm^2 (TREX13, p. 13); sonar mast pivot 3.3 m above
the bed, 10 degree depression (p. 14-15); targets at 5-50 m horizontal range (abstract).

## 3. Levels (read from figure) and our mesh against them (`ours`)

Colour scales of the acoustic-colour figures (dB, reference not printed; the y-axis of Fig. 6 reads "TS (dB)"):
Fig. 11 -40 to 0 (signal) and -30 to +5 (templates); Fig. 13 -45 to -5; Fig. 14 -40 to -5; Fig. 17 -33 to -5;
Fig. 18 -35 to +5; Fig. 19 -30 to 0. The strongest bands reach the top of each scale: around 90 and 270 degrees in Fig. 13
(aluminium 100-mm UXO replica; the figure does not say which angle is broadside) and around 0 and 180 degrees in
Fig. 19, which the caption calls broadside (read from figure).

Fig. 6 (p. 15): broadside TS of the solid 2:1 aluminium cylinder (61 cm x 30.5 cm), proud on sand, 1-30 kHz: the
fast-ray model (black, FE scattering amplitude plus Eq. (2)) and the calibrated ADAS data (blue) lie mostly between
about -10 and +5 dB above 3 kHz, with nulls to about -20 dB (data) and -70 dB (model, near 19 kHz); the uncalibrated
recorder is 10 dB high (red) and agrees after a 10 dB gain reduction (green) (read from figure; the reference distance
is not printed, re 1 m assumed: `unconfirmed`).

Our rigid physical-optics mesh of that cylinder in the free field at broadside (`ours`, script `serdp_cyl.py` in the
session scratchpad; `TriangleMesh.cylinder_hull(0.61, 0.1525, caps=True)`, sagitta lambda/256, c = 1530 m/s, NumPy
engine), against Urick Table 9.1 a L^2 / (2 lambda):

| f (kHz) | ka | mesh, free field (dB re 1 m) | Urick a L^2 / 2 lambda | free field + 12.0 dB (four paths in phase, |L| = 1: upper bound) |
| --- | --- | --- | --- | --- |
| 5 | 3.1 | -10.6 | -10.3 | +1.4 |
| 10 | 6.3 | -7.4 | -7.3 | +4.7 |
| 15 | 9.4 | -5.6 | -5.6 | +6.5 |
| 20 | 12.5 | -4.3 | -4.3 | +7.7 |
| 25 | 15.7 | -3.4 | -3.3 | +8.7 |
| 30 | 18.8 | -2.6 | -2.6 | +9.5 |

Verdict (ours): Fig. 6's levels (-10 to +5 dB) lie between our free-field broadside value and the four-path upper
bound, as the bottom paths of Eq. (2) predict for a proud target; the deep nulls are elastic and interference
features a rigid model will not reproduce. This is a consistency check at 1-30 kHz on one small elastic target, not a
validation at our frequencies, and it does not bear on the hull roughness or the diffuse placeholders.

## 4. What [K15] does not give

- No target strength at 100 kHz or above (the 110-190 kHz data appear only as an uncalibrated image, Fig. 9(a)).
- No hull, wreck or mine-sized target; no surface roughness of any target; no diffuse, Lambert or per-area strength.
- No calibrated SAS image levels of objects or shadows (Figs. 1, 5, 9 and B2-B20 are relative or uncalibrated).
- The acoustic-colour templates exist only as colour figures; nothing there is transcribed.
