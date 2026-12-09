# Simulation of sidescan sonar images: Bell and Linnett (1997), read for the mesh targets

**[BL97]** J. M. Bell and L. M. Linnett, "Simulation and analysis of synthetic sidescan sonar images", IEE Proc.-Radar,
Sonar Navig., Vol. 144, No. 4, August 1997, pp. 219-226 (title, authors, journal, volume, issue and page numbers as
printed on the pages; "IEE Proceedings online no. 19971311"; Heriot-Watt University). Supplied by the owner; all
rights reserved; not in the repository. 8 pages, read from the text layer of the scan (`pdftotext`) and the page
images. Issue `sonar-r6hk`.

Status words as in `docs/REFERENCES.md`.

## 0. What matters for the simulator (read first)

1. **No target strength or diffuse strength for man-made objects.** [BL97] gives no numeric scattering strength for
   any object. Objects (spheres, cylinders, a tethered object built from cylinders, Fig. 4) are procedural
   primitives intersected by rays, and the energy returned at any intersection, seabed or object, is computed with
   **Jackson's bistatic seabed model** using the intersected facet's surface normal (p. 221, `confirmed`). So in
   [BL97] an object scatters like the seabed material it is given; there is no separate target law to adopt.
2. **The seabed law is Jackson's, not Lambert's.** S_b(theta_i, theta_s, phi_s) = 10 log10 [sigma_br + sigma_bv]
   (eqn. 12, p. 221, `confirmed`): roughness interface cross-section from a Kirchhoff solution near normal incidence
   and the specular direction and from perturbation theory elsewhere (interpolated between), plus a perturbation
   volume term; fractal descriptions of the roughness and of the inhomogeneities. The suite already has these models
   (`python/gpusonar/sim/bottom.py`, the `fluid_sediment` seafloor; Jackson-Briggs reading notes in this folder).
3. **Image statistics:** the simulated seabed regions fit Rayleigh amplitude statistics (chi-square 0.205, 0.0126
   and 0.035 for three roughness cases, p. 223, `confirmed`), as diffuse scattering predicts; specular reflection is
   neglected in that argument (p. 223). The same holds for our point-scatterer seabed and diffuse mesh layer once the
   density gives several scatterers per resolution cell (`docs/tasks/SAS_IMAGE_QUALITY.md` section 1).
4. What can be adopted with a source: **nothing new for the mesh materials.** The idea that a man-made surface takes
   a seabed-like rough-surface law through its local normal is what our diffuse layer already does (Lambert points
   with the facet normal), and [BL97] supports that structure (`via secondary` for Jackson's model). It does not
   give a strength for steel, concrete or a casing, so the material placeholders stay `ours, unconfirmed`.

## 1. The model as printed (`confirmed` unless marked)

- Rays emitted at preset angles from the transducer; per ray the two-way travel time and intensity form one A-scan
  line (p. 219). Rays traced through layers of constant sound-speed gradient as circular arcs, radius
  R = c / (g cos theta) (p. 219-220); intersections with a fractal height field represented by triangular facets
  (p. 221, Fig. 3).
- Intensity per ray from the sonar equation, signal = SL - DI - TL + TS (eqn. 4, p. 220); transmission loss from
  layer-wise absorption (Francois and Garrison, `via secondary`) and spreading, with a return-path divergence
  factor (eqn. 9); noise and volume reverberation neglected (p. 220).
- Seabed relief: fractal, power spectral density rolling off as f^-beta (eqn. 10), D = E + (3 - beta)/2 (p. 221),
  dimensions 0.2 to 0.3 above the Euclidean dimension "tend to produce the most realistic natural scenes" (p. 221).
- Transducer directivity: product of two orthogonal line arrays of finite elements, far field, from a look-up table
  (p. 221).
- Visual comparison with real sidescan records (Figs. 6-8) and a statistical (Rayleigh chi-square) comparison
  (Figs. 9-11, pp. 222-224).
