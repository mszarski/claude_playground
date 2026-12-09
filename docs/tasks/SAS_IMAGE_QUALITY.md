# Why the simulated MinSAS images do not look like SAS images (sonar-6w61)

Written 2026-12-08 for issue `sonar-6w61`. Investigation only: no shipped scene, record or committed figure was
changed. **Since `sonar-2djs` (section 7) the shipped SAS scenes carry dense seabeds and receiver noise and the SAS
figures are scaled to the seabed mean; sections 1 to 6 describe the state before.** One opt-in option was added (`diffuse:` on a `type: mesh` scene item, section 4). Every number below is
`ours` (measured here, on small CPU runs of the scenes named) unless it is marked `confirmed` (read in the
ApertureLab data set card or in the metadata files of its swath `si_0940`).

## 1. What is wrong, worst first

1. **The seabed is not speckle: it is a field of separate points.** The SAS scenes put 0.003 to 0.12 seabed
   scatterers in each resolution cell (table below). Fully developed speckle needs several per cell. With fewer,
   each point is imaged as its own point spread function on a near-empty floor: the "starfield" texture and the
   "+" crosses of `sas_minsas_survey`, `wreck_sas`, `minefield_sas`, `sas_minsas_boulder_field` and
   `sas_minsas_rocky_ripples`, and the grainy, high-contrast bed of the two mesh shipwrecks. Only
   `sas_minsas_speckle` (5000 per square metre) has a speckled bed. This is a scene fault (the densities were
   chosen to keep the CPU synthesis short), not a reconstruction fault.
2. **Mesh targets are mirrors.** A `type: mesh` target is Kirchhoff (physical-optics) facets only
   (`python/gpusonar/sim/mesh_targets.py`, `MeshShape._po_evaluate`). A facet many wavelengths across returns only
   near its specular direction, so a deck, a hatch cover or a mine's top seen at 15 to 30 degrees grazing is dark:
   the wreck's deck and the mines' tops look like holes in the image, and the hull shows only its sunlit side
   wall as a saturated band (+83.7 dB re the seabed median on `sas_minsas_mesh_shipwreck`, +100.9 dB on
   `sas_uhf_mesh_shipwreck`, the showcase figures' own titles). A real or well-simulated wreck is rough and
   scatters diffusely from every lit surface. Simulation fault (a missing term).
3. **No receiver noise in any SAS scene** (`receiver: {noise_rms: 0.0}` in all eight scenes looked at). Shadows
   are bounded only by the point spread function's sidelobes (-24 to -26 dB re the bare-seabed mean, below), so
   they are blacker and sharper-edged than any recorded or published SAS shadow, and there is no fall of
   signal-to-noise ratio with range. Scene choice.
4. **The seabed is flat and uniform.** No relief, ripples, patches or slope variation in the mesh scenes: after
   fix 1 the floor is uniform speckle with no texture at metre scales. Scene choice; the suite already has
   `bathymetry`, `slope` and `ripples` on `type: seafloor` items.
5. **The figures' display mapping hides the cause and inflates the dynamic range.** The gallery and showcase
   figures plot dB relative to the median of the seabed. On a sparse seabed the median sits in the sidelobe floor
   (13.9 dB below the mean at 300 per square metre, 27.4 dB below at 30, table in section 3), so the seabed's own
   mean shows at +14 to +27 dB on a -12/-15 to +30 dB colour bar, the bright points saturate, and their sidelobes
   become visible crosses. The showcase's "shadow -5.8 dB re sunlit seabed" on `sas_uhf_mesh_shipwreck` is a
   ratio of two sidelobe floors, not a shadow depth. The gallery's 2 cm pixels are 0.83 x 0.57 of our speckle
   grain (section 2), slightly coarser than the reference's 0.68 x 0.45: a minor point. Display only.
6. **Glints are far brighter than the bed** (+33.5 dB re bare-seabed mean on a Manta mine, section 3; up to
   +84 dB re the median on the hull), and the along-track sidelobes of such a glint more than a metre away are
   -26 dB below it (section 3, E6), so a horizontal streak at about +8 dB over the bed runs through each mine
   and along the hull. Follows from 2 (smooth facets) and 1 (a weak, sparse bed).

What was tested and is **not** a cause: the interpolation (linear against 8-tap sinc moves the shadow by 0.2 dB
and the speckle contrast by 0.03), the facet size for along-track focus (a 0.5 m plate in two facets images
0.51 m long with 94 % of its energy in its own box, against 99.97 % at 2 cm facets), the 2-bounce SBR term (no
change on the Manta mine), the along-track sampling (0.544 m per ping is half the array; the ghosts are -47 to
-54 dB, `tests/python/test_minsas_resolution.py`), motion (the `wreck_sas` figure's true-motion panel shows the
same texture) and single-precision samples.

### Seabed scatterers per resolution cell (ours: density x along-track cell D/2 x ground-range cell c/2B/cos(grazing))

| scene | sonar | density (per m^2) | cell (cm^2) | scatterers per cell |
| --- | --- | --- | --- | --- |
| `sas_minsas_survey` | `sas_minsas120` | 8 | 4.0 | 0.003 |
| `sas_minsas_boulder_field`, `sas_minsas_rocky_ripples` | `sas_minsas120` | 18 | 4.0 | 0.007 |
| `wreck_sas` | `sas_auv` | 25 | 4.0 | 0.010 |
| `minefield_sas` | `sas_auv` | 30 | 4.0 | 0.012 |
| `sas_uhf_mesh_shipwreck` | `sas_uhf_600k` | 420 | 0.8 | 0.033 |
| `sas_minsas_mesh_shipwreck` | `sas_minsas120` | 300 | 4.1 | 0.12 |
| `sas_minsas_speckle` | `sas_minsas120` | 5000 | 4.0 | 2.0 |
| ApertureLab v1.1 (for comparison) | HISAS-1030 class | 10000 (`confirmed`) | about 5.7 | about 5.7 |

The ApertureLab cell is ours from its card's figures: 4 cm channels (D/2 = 2 cm along track) and 30 kHz
bandwidth (2.5 cm slant range) at about 29 degrees grazing; the Hamming replica the gallery uses widens our
ground-range cell by about 1.37 (2.6 cm against 1.9 cm, `tests/python/test_minsas_resolution.py`).

## 2. The reference: ApertureLab Synthetic SAS Dataset v1.1

`idg101/Aperture_Lab_Synthetic_Aperture_Sonar_v1_1` on the Hugging Face hub (Gerg, I., 2026, ApertureLab
Synthetic SAS Dataset, version 1.1). Licence ALSD-1.0: free use with attribution, except by the parties its
Exclusion clause names, and redistributed copies must carry the licence and the Exclusion (`confirmed`, its
`LICENSE.md`). Nothing of it is committed here: no image, crop or figure of it; only the numbers below.

What it is (`confirmed`, card and the swath's metadata): **simulated, not recorded** (its licence section 5:
"entirely simulated"); 1000 swaths 80 m along track by 200 m ground range from a HISAS 1030-class sonar,
100 kHz centre, 30 kHz bandwidth, 32 receive channels 4 cm apart, 4 ms pulse; time-domain backprojection with a
Hann beam window and 8-fold range upsampling; 10,000 point scatterers per square metre on a composed seafloor
(fractal relief, sand waves, ripple zones, gravel patches) with shadowing on a 5 cm height grid; meshes for
targets and clutter; receiver noise and a small residual motion per swath; images delivered as 8-bit
dynamic-range-compressed GeoTIFFs at 2.5 cm pixels (Schlick tone map, brightness 0.25, median-normalised),
not complex or magnitude data. **It holds no shipwreck**: its object kinds are four target shapes, boulders
and 22 clutter kinds (the largest a 2.9 m ship propeller). The comparison below uses swath `si_0940` (flat
sand, two truncated cones at 48 and 57 m ground range, a ship propeller at 111 m; 23 MB, the one file read).

Measured on that swath (ours; display values 0 to 255, because only the compressed image is published):

| quantity | ApertureLab `si_0940` | ours, shipped (`sas_minsas_mesh_shipwreck` bed, 300 per m^2) | ours, 5000 per m^2 + `diffuse` |
| --- | --- | --- | --- |
| seabed amplitude std / mean (Rayleigh speckle: 0.52) | 0.46 at 40 to 50 m, 0.52 at 107 m (display values, compressive map) | 1.36 to 1.39 | 0.58 to 0.60 |
| seabed pixels clipped at full scale | 0 % (99th percentile 125 to 198 of 255) | figure clips at +30 dB re median | - |
| speckle grain (amplitude autocorrelation half-width) | 3.7 cm along x 5.5 cm range (1.5 x 2.2 pixels) | 3.1 x 4.3 cm (point spread function of isolated points) | 2.4 x 3.5 cm |
| pixel spacing over grain (along x range) | 0.68 x 0.45 | - | gallery 2 cm: 0.83 x 0.57; showcase 1.5 cm: 0.63 x 0.43 |
| shadow behind a 1.5 m object | display mean 34 against 74 of the bed: -6.7 dB in display units, noise-filled | -26.1 dB re bed mean (intensity), no noise | -25.9 dB, no noise |
| object (lit surface) against bed | propeller and cone rims textured, 99th percentile 209 against 169 of the bed | mine top median -24.9 dB re bed mean, 9 % of its pixels above the bed mean | median -1.3 dB, 49 % above |

What the reference has that ours lacks: a continuous speckled floor (5.7 scatterers per cell); diffusely lit
objects whose whole lit surface is textured, with specular rims; metre-scale seabed texture from relief, ripples
and patches; noise in the shadows and a range-dependent signal-to-noise ratio; a display mapping that keeps the
bed in the middle of the grey scale with no clipping, at pixels smaller than the speckle grain.

## 3. The experiments (ours, CPU host backend, one core)

- **E2, seabed density** (`sas_minsas_speckle` geometry, 9 m x 5 m bed, a 0.6 m box, 44 pings, 0.5 cm pixels,
  Hamming replica, 1.6 beamwidths, beam-weighted): amplitude std/mean 3.62 / 1.39 / 0.79 / 0.60 and intensity
  median over mean -27.4 / -13.9 / -3.9 / -2.3 dB at 30 / 300 / 1250 / 5000 per square metre (Rayleigh: 0.52 and
  -1.6 dB). Box shadow -23.7 / -25.7 / -25.5 / -24.6 dB re the bed mean; box +27.0 to +28.4 dB. Synthesis took
  27 / 85 / 289 / 1074 s: the cost is proportional to the scatterer count.
- **E1, interpolation** (the same runs): linear against sinc changes the contrast by at most 0.03 and the shadow
  by at most 0.3 dB. The 60 kHz baseband sampling of a 40 kHz band is adequate for linear interpolation here.
- **E3, mine** (the fore Manta mine of `sas_minsas_mesh_shipwreck`, 6 m x 5 m bed, 30 pings), figure
  `docs/figures/sas_quality/mine_density_diffuse.png`: as shipped, the mine top's median pixel is -24.9 dB re the
  bare-seabed mean; a 5000 per square metre bed alone leaves it at -23.9 dB; adding `diffuse: {mu_db: -15.0,
  density: 5000.0}` brings it to -1.3 dB (49 % of its pixels above the bed mean). Glint peaks +33.5 / +33.8 /
  +36.9 dB; shadow -26.1 / -25.8 / -25.9 dB.
- **E5, facet size**: a 0.5 m x 0.5 m plate facing the middle of the aperture, at `max_edge_m` 0.5 / 0.1 /
  0.02 m: 94.0 / 99.8 / 99.97 % of the image energy inside its box, along-track extent at -10 dB 0.51 / 0.50 /
  0.50 m. A far-field facet's response across aspect carries its along-track extent, so coarse facets still focus.
  Its range extent is not carried (one wavenumber per facet), which is the few per cent that leaks. The scenes
  warn about this themselves ("range 47.6 m is inside L^2/lambda = 55.4 m") at 0.75 m facets.
- **E6, SBR and the streak** (the mine alone): 2-bounce SBR adds nothing on the mine; energy beyond 1 m along
  track is 2.1 % at 0.18 m facets and 1.6 % at 3 cm, peaking -26.1 and -30.6 dB below the glint.

## 4. The opt-in diffuse term (added, sonar-6w61)

`diffuse: {mu_db: <dB>, density: <per m^2>, lift_m: 0.002}` on a `type: mesh` scene item adds Lambert points on
the mesh's facets (area-weighted, `mesh_surface_points` in `python/gpusonar/sim/mesh_targets.py`), with the
facet normals, through the same `Scene.add_surface` the point-sampled box, sphere and cylinder already use. The
cosine law comes from each point's normal (a facet turned away returns nothing); points behind other parts of
the mesh are hidden by the mesh's own shadow test when it casts shadows (`cast_shadow: true`). It is the
point-scatterer model of a rough surface (`ours`), the same one the seabed uses; the Kirchhoff facets stay as
they are, so a smooth mirror-like facet keeps its glint. Static meshes only. Without the key nothing changes
(`tests/python/test_sas_image_quality.py`). Values for a wreck are not known here: `mu_db` -15 dB was used in E3
as an illustration (`ours`), not a measured strength.

## 5. The same faults in the other chains

They share `python/gpusonar/sim/scene.py`, `python/gpusonar/sim/mesh_targets.py`, the synthesis kernel and the
backprojection kernel.

- **FLS, seabed density: present, milder.** Seabed points per FLS resolution cell (range c/2B by 0.886 lambda/L
  at the patch's mid range, ours): 0.013 (`fls_120k_cluttered_seabed`) to 1.4 (`fls_120k_mesh_shipwreck`);
  `fls_400k_mesh_shipwreck` 0.50, `fls_750k_mesh_harbour_hull` 0.86, `harbour_fls_750k` 0.10. Measured (E4, one
  `fls_400k_cross` ping, fan image, seabed points only): amplitude std/mean 0.81 at the shipped 125 per square
  metre, 0.63 at 2000 (Rayleigh 0.52). Most FLS scenes also carry boundary reverberation (a Gaussian series per
  sector, `python/gpusonar/sim/reverb.py`), which is fully developed by construction and fills in.
- **FLS, specular-only meshes: present, same code.** The four FLS mesh scenes use the same `MeshShape`. Measured
  (the test above, `fls_400k_mesh_shipwreck` geometry): a 1 m flat deck seen off specular returns 19.5 dB more
  echo energy with `diffuse` than with the Kirchhoff facets only (20.9 dB in the SAS geometry).
- **FLS, noise and display:** not checked here.
- **Long-range active:** the bed and surface are reverberation items, not points, so the density fault does not
  apply. One mesh scene (`flank_trial_sea_state_bubble`, 1.5 m facets) is specular-only too, but at 4 to 6 kHz a
  1.5 m facet is 4 to 6 wavelengths, so its lobes are wide; the effect is small and was not measured.
- **Passive:** no scatterers, meshes or backprojected images of a seabed; none of these faults applies.

## 6. Recommended fixes, ranked (benefit, then cost)

1. **Seabed density of at least 2 scatterers per resolution cell, 5 for Rayleigh** (5000 to 12,500 per square
   metre on `sas_minsas120` and `sas_auv`, about 25,000 to 60,000 on `sas_uhf_600k`). Largest benefit (E2:
   std/mean 1.39 -> 0.60). Moves every SAS record: owner decision; GPU re-render (synthesis time is
   proportional to the count: the 32 m x 34 m shipwreck bed at 5000 per square metre is 5.4 million points). A
   cheaper middle way is to image smaller areas.
2. **Turn on `diffuse` on the mesh targets** (wreck hull, mines), with an owner-chosen `mu_db`. Second benefit
   (E3: mine top -24 -> -1 dB). Cost proportional to the mesh area times the density; GPU re-render. Done in
   sonar-r6hk through `material` (section 7).
3. **Receiver noise in the SAS scenes** at a stated signal-to-noise ratio. Shadows become realistic. Free in
   compute; moves records.
4. **Display: dB re the bare-seabed mean (or a median-normalised compressive map like the reference's), pixels of
   1.5 cm or finer on `sas_minsas120`, shadow depth measured against the mean.** Display only; changes committed
   figures when they are next rendered.
5. **Seabed relief and texture** in the mesh scenes (`bathymetry`, `ripples`, patches of other `lambert_mu_db`).
   Medium benefit, small cost once 1 is done.
6. **A rough-surface coherent loss on Kirchhoff facets** (the specular reflection of a plate whose rms roughness
   is comparable to a wavelength is weaker). Reduces the +34 to +84 dB glints and their streaks. Needs the
   C++ and NumPy mesh engines changed together (held to 1e-12): a package of its own. Built opt-in in sonar-r6hk
   (`roughness_rms_m`, applied after either engine's PO sum; section 7).
7. **Facets no larger than the far-field limit** (`max_edge_m` such that L^2/lambda is below the range: about
   0.4 m at 330 kHz and 45 m) to silence the scenes' own warning and carry the range extent. Small benefit. (sonar-r6hk refines curved
   surfaces by sagitta instead, `max_sagitta_m`, section 7; `max_edge_m` is unchanged.)

## 7. Mesh quality: materials, tessellation, a closed mine, distinct hulls (sonar-r6hk)

Owner's decision of 2026-12-08: the diffuse term on by default for the wreck and mine meshes, finer facets where the
surface is curved, the cracked mine closed, and some variety of hulls. What got worse or is not done, first:

- **Mine echoes moved up and scintillate more in two FLS scenes.** The finer azimuth tessellation lets a facet face
  the sonar where 24 to 32 coarse facets left a gap between lobes, so the mines' mean echo over the track rose by
  0.4 to 6.4 dB (worst: `sas_auv_mesh_multipath` -26.5 -> -20.1 dB) and their spread over the track rose in
  `fls_330k_mesh_shipwreck` (6.8 -> 8.1 dB) and `fls_400k_mesh_shipwreck` (6.9 -> 9.2 dB). The table below.
- **The diffuse strengths are not sourced.** A search of the open literature (arXiv and open-access papers, generic
  terms) found no measured diffuse or Lambert backscatter strength of corroded steel, concrete or mine casings at 100
  to 750 kHz. The table `configs/materials/mesh_materials.yaml` holds the owner's placeholders, `ours, unconfirmed`:
  `corroded_steel` and `concrete` -20 dB, `smooth_casing` -25 dB.
- **No edge-diffraction term.** No readable source was found for a first-order wedge diffraction coefficient in
  time to ground one. The physical-optics integral already carries the physical-optics part of an edge's return at
  the mesh's real edges (where facets end, not between neighbours); the fringe (PTD/GTD) correction is not modelled.
- **Facet roughness is opt-in only.** The coherent loss is sourced (below) but no roughness of these surfaces is:
  at 330 kHz 1 mm rms takes 33 dB from a normal-incidence glint, 0.3 mm takes 3 dB (`ours`, from the formula).
- **The three FLS shipwreck scenes keep the same 18 m hull** on purpose: `docs/figures/mesh_showcase/fls_multiband_mesh_comparison.png` compares
  bands on one wreck. Every hull remains illustrative: procedural, not a surveyed or published wreck.
- **Cost:** the diffuse layer on the 18 m hull at 1000 points per square metre is about 0.3 million points (the
  seabed of `fls_400k_mesh_shipwreck` is 0.27 million); on the SAS pair's 22 m hull at 2500 per square metre about
  1.0 million (the SAS seabed 0.33 million as shipped). Synthesis time is proportional to the point count. Facets at
  lambda/8: 18 m hull 3979 -> 9279 (120 kHz) to 41,770 (750 kHz); mines 728 to 952 -> 1040 to 2314; the mesh build
  takes under 0.5 s; one ping's evaluation and shadow test of a hull with its diffuse points took 1 to 21 s on one CPU core (21 s: the UHF hull, 1.1 million points).

What was built:

1. **Materials** (`material:` on a `type: mesh` item, `mesh_diffuse_settings` in
   `python/gpusonar/sim/mesh_targets.py`): a name in `configs/materials/mesh_materials.yaml` or an inline mapping
   gives the diffuse Lambert layer of section 4 (`diffuse_mu_db`, density `diffuse_density`, default 1000 per square
   metre); an item's own `diffuse:` overrides it and `diffuse: false` switches it off. No points on facets facing
   down (cosine above 0.9: a mine's base, a wreck's keel strip on the bed), and none lifted below the mesh's lowest
   vertex. The wreck and mine meshes of the eight scenes in the table carry `corroded_steel` / `smooth_casing`; the
   harbour quay corner carries `concrete`. The two thermocline mesh scenes and the long-range vessel hull are unchanged.
2. **Tessellation by sagitta** (`max_sagitta_m`): `manta_mine` and `cylinder_hull` raise their azimuth count so a
   chord departs from the circle by at most that; `ship_hull` bisects its station/waterline grid where the surface
   leaves the chord by more (`_refine_tensor_grid`, intervals no shorter than 1e-4 of the parameter at the sharp
   stem); the mast and yard follow. The shipped scenes use lambda/8 at the sonar's centre frequency (1.5 mm at
   120 kHz to 0.25 mm at 750 kHz). Subdividing a flat facet changes nothing (its integral is exact); only a finer
   approximation of the curved surface spreads the specular return over aspect.
3. **The crack.** `subdivide` splits each triangle on its own, so a neighbour that does not split the shared edge
   leaves a T-junction; the mines of `sas_uhf_mesh_shipwreck` had 3 open edges. A repair after `subdivide` splits
   every face with a hanging vertex on its edge; meshes without T-junctions are returned face for face (all other
   shipped mines, boxes and the OBJ). The hulls had 22 such junctions, now split (their open edges are the thin walls
   and plates, open by design). `tests/python/test_mesh_quality.py` checks every shipped mesh: no edge used by more
   than two faces, and the solids (mines, boxes, OBJ) closed with outward normals.
4. **Opt-in facet roughness** (`roughness_rms_m`, per item or material): the coherent facet return is multiplied by
   exp(-(k sigma n.(s + r))^2 / 2), i.e. the coherent intensity by exp(-g), g = k^2 sigma^2 C^2,
   C = -(cos theta_1 + cos theta_2) (Jafari et al. 2005, arXiv:physics/0504149, eqs. 2 and 11, `confirmed`; after
   Ogilvy, `via secondary`), per facet at its centroid, both mesh engines (applied after the C++ or NumPy PO sum).
   Not applied to SBR bounces. The energy taken is not handed to the diffuse layer.
5. **Hull variety:** `ship_hull` takes `deckhouse_position: midship` (a bridge amidships in place of the hold). The
   SAS pair (`sas_minsas_mesh_shipwreck`, `sas_uhf_mesh_shipwreck`) now carries a 22 m x 5.6 m x 3.2 m midship-bridge
   wreck with no hold instead of the 18 m FLS hull; the harbour hull (14 m) and the long-range vessel (10 m) were
   already distinct.

Before -> after (`ours`; one CPU core, each wreck or mine item alone, monostatic, 9 sonar positions along the scene's
own track; level: mean over positions of the echo energy, path loss removed, dB re 1 m^2; spread: its standard
deviation; body: share of the target's 10 cm ground cells whose echo exceeds the bare seabed's mean in a cell at the
scene's `lambert_mu_db`, middle position). The SAS hull rows compare two different hulls.

| scene / item | level (dB) | spread (dB) | body |
| --- | --- | --- | --- |
| `sas_auv_mesh_multipath` mine | -26.5 -> -20.1 | 0.6 -> 0.8 | 0.41 -> 0.68 |
| `sas_minsas_mesh_shipwreck` mine aft | -7.8 -> -4.0 | 7.1 -> 4.1 | 0.24 -> 0.53 |
| `sas_minsas_mesh_shipwreck` mine fore | -9.2 -> -6.7 | 5.9 -> 4.3 | 0.16 -> 0.52 |
| `sas_uhf_mesh_shipwreck` mine aft | -11.6 -> -5.9 | 4.6 -> 5.4 | 0.13 -> 0.58 |
| `sas_uhf_mesh_shipwreck` mine fore | -10.1 -> -9.4 | 3.9 -> 5.9 | 0.18 -> 0.57 |
| `fls_330k_mesh_shipwreck` mines | -16.2 / -15.8 -> -12.5 / -11.9 | 6.8 / 6.0 -> 8.1 / 6.7 | 0.18 / 0.17 -> 0.69 / 0.67 |
| `fls_400k_mesh_shipwreck` mines | -18.1 / -16.7 -> -14.1 / -13.3 | 6.9 / 6.0 -> 9.2 / 7.7 | 0.16 / 0.17 -> 0.65 / 0.64 |
| `fls_120k_mesh_shipwreck` mines | -9.1 / -10.1 -> -8.7 / -9.0 | 7.0 / 3.5 -> 4.8 / 4.2 | 0.21 / 0.24 -> 0.65 / 0.69 |
| `fls_120k_sea_state_mine` mine | -21.4 -> -20.0 | 0.0 -> 0.0 | 0.35 -> 0.67 |
| `fls_750k_mesh_harbour_hull` hull | 1.2 -> 3.4 | 7.7 -> 5.2 | 0.04 -> 0.49 |
| `fls_400k_mesh_shipwreck` hull | 16.3 -> 16.5 | 4.1 -> 4.0 | 0.03 -> 0.58 |
| `fls_330k_mesh_shipwreck` hull | 17.8 -> 18.1 | 3.0 -> 2.8 | 0.04 -> 0.63 |
| `fls_120k_mesh_shipwreck` hull | 15.5 -> 15.5 | 1.0 -> 1.0 | 0.08 -> 0.68 |
| `sas_uhf_mesh_shipwreck` hull (18 m -> 22 m) | -1.0 -> 3.0 | 13.3 -> 9.8 | 0.03 -> 0.89 |
| `sas_minsas_mesh_shipwreck` hull (18 m -> 22 m) | -0.1 -> 2.8 | 11.8 -> 8.9 | 0.04 -> 0.90 |

The hulls' total echo is set by their few large specular walls and barely moves (FLS: -0.0 to +0.3 dB; harbour
+2.2 dB); what changes is the body: from 3 to 8 % of the hull's ground cells above the seabed to 49 to 90 %. The
images themselves are owed to a GPU re-render (`GPUSONAR_JOB=gallery` with `--only` on these eight scenes, and
`tools/mesh_scenarios_showcase.py --backend cuda`); the committed figures still show the specular-only meshes.

## 8. Done in `sonar-2djs`: dense seabeds, receiver noise, mean-scaled figures, and what the ghosts are

The owner approved these default moves on 2026-12-08. Every number is `ours` (measured here) unless marked.

**What is not fixed, first.**

1. **The along-track ghosts remain, fainter.** They are the receive array's along-track grating lobe, and their level
   for an extended object was understated (below). On a reduced survey strip (a 2 m x 0.7 m x 1.5 m box, 17 dB over
   a developed bed) the copy 10.3 m up the track fell from +26.1 dB over the image median (8 per square metre, no
   noise) to +4.6 dB over the median, which is **+2.8 dB over the bed mean**: still a faint smear beside a bright object.
2. **Noise does not fill the shadows at these ranges.** At 50 m the MINSAS image's Wenz noise floor is 28.5 dB under
   the bed mean (`wreck_sas`'s `sas_auv` 46.9 dB under); the box's shadow is -24.0 dB re the bed mean on the dense bed with noise
   (-22.8 dB on the sparse bed without): sidelobe-limited either way. Real shadows at this range are filled mostly by multipath and volume
   returns, which the free-field scenes leave out (section 1, item 3; `image_source` is the follow-up).
3. **Not changed:** the multipath and thermocline SAS scenes keep their sparse seabeds (`sas_auv_multipath` and its
   free twin 4, `sas_auv_thermocline` and its twin 1 per square metre): their point targets and multipath or refraction
   copies are what they show, on tiers whose cost is the scatterer count times the paths. `sas_uhf_mesh_shipwreck` has
   one scatterer per cell, not two (two would be 27 million points). The buried-object volume figures keep their
   reference (the sediment clutter: there is no seabed in a slice under the interface). The `diffuse` mesh term is not
   switched on here (another package).
4. **The committed figures, `docs/figures/gallery.json` and the tables of `docs/handoff/OUTPUTS.md` 1.4 and 1.5 are the
   old state until the GPU re-render** (`GPUSONAR_JOB=gallery`, and `tools/mesh_scenarios_showcase.py --backend cuda`
   for the mesh shipwrecks): the dense scenes cannot be synthesised on one CPU core in a test's time.

**Seabed density chosen per scene** (resolution cell `ours`: along-track D/2 by c/2B/cos(grazing) on the ground):

| scene | sonar | cell | before (per m^2) | after (per m^2) | per cell | bed points |
| --- | --- | --- | --- | --- | --- | --- |
| `sas_minsas_survey` | `sas_minsas120` | 4.0 cm^2 | 8 | 5000 | 2.0 | 6.2 M |
| `sas_minsas_boulder_field`, `sas_minsas_rocky_ripples` | `sas_minsas120` | 4.0 cm^2 | 18 | 5000 | 2.0 | 5.2 M each |
| `sas_minsas_mesh_shipwreck` | `sas_minsas120` | 4.1 cm^2 | 300 | 5000 | 2.0 | 5.4 M |
| `sas_minsas_speckle` | `sas_minsas120` | 4.0 cm^2 | 5000 | 5000 | 2.0 | 0.39 M |
| `sas_uhf_mesh_shipwreck` | `sas_uhf_600k` | 0.8 cm^2 | 420 | 12,500 | 1.0 | 13.6 M |
| `wreck_sas`, `minefield_sas` | `sas_auv` | 4.0 cm^2 | 25, 30 | 5000 | 2.0 | 2.4 M each |
| `rail_objects` | `sas_rail` | about 0.65 mm^2 (0.38 mm by 1.7 mm along the 0.3 m rail) | 40,000 | 3.0e+6 | about 2 | 0.28 M |
| `buried_objects` (interface) | `subbottom` | about 13 cm^2 (3.6 cm square) | 400 | 1500 | about 2 | 10,000 |

The owner's number is 5000 per square metre on the MINSAS scenes; two per cell is the "several" we chose elsewhere
where a GPU run stays near the cost of the 5.4 M-point mesh shipwreck. Tests and the quick gallery and scene pages keep
the thin seabeds they had (`tools/gallery.py` `_cap_seabed`, `gpusonar.viz.catalogue.QUICK_SEABED`,
`tools/mesh_scenarios_showcase.py` at most 30 per square metre in `--quick`).

**Receiver noise in all 22 SAS scenes**, the FLS scenes' two models:

| sonars | model | level | source |
| --- | --- | --- | --- |
| `sas_minsas120` (5 scenes), `sas_uhf_600k` (1) | `receiver.ambient_noise: {model: wenz}` | 35.4 dB re 1 uPa^2/Hz at 330 kHz, 40.6 at 600 kHz (thermal dominates); 5 m/s wind and shipping 0.5, the stated defaults (the environments name none) | Wenz four-term fit `via secondary` (`python/gpusonar/sim/noise.py`); through the design source level and sensitivity of the sonar config (`ours`, `unconfirmed`) |
| `sas_auv` (8 scenes) | `receiver.noise_rms` | 1.5e-7 (100 kHz baseband), 3.3e-7 (500 kHz real band) | the same fit at 200 kHz (31.4 dB) through the SAS design source level 215 dB re 1 uPa at 1 m (`sas_minsas120`, `ours`), in this uncalibrated chain's units |
| `sas_rail` (5 scenes) | `receiver.noise_rms` | 3.0e-5 | the same rule at 2.72 MHz (53.7 dB). Two ADC steps (1.0e-3, as `pool_fls_p4_2v`) were tried first and buried the rail floor: the pipe fell from over 30 to 15 dB over the image median |
| `subbottom` (2 scenes) | `receiver.noise_rms` | 4.2e-7 | the same rule at 20 kHz (40.4 dB) |

The per-scene levels are in each scene's header: no new key. `noise_rms` per real component, sigma = sqrt(N(fc) B) /
10^(SL/20) / sqrt(2), B the record's band (the sample rate at baseband, half of it real), as the FLS package uses.

**Figures** (display only): the SAS figures of `tools/gallery.py` (wreck, minefield, MINSAS survey, boulder, ripple,
speckle, rail) and the SAS panels of `tools/mesh_scenarios_showcase.py` are in dB re the seabed mean (pixels over 20
times the median left out: `seabed_mean`; on developed speckle the mean is 1.6 dB over the median), -20 to +25 dB on
the gallery. The metrics keep their median reference (`object_over_median_db`), and a new `seabed_mean_over_median_db`
is reported beside them; the showcase's shadow and peak numbers are now read against the sunlit seabed mean.

**The ghosts: cause found.** The copy lies R tan(asin(lambda / pitch)) up and down the track: the 48 receive elements
are 2.27 cm apart, 5 wavelengths at 330 kHz, so the array's grating lobe is at 11.6 degrees, 10.4 to 10.9 m at the
survey's 50 to 53 m (measured 10.44 m for a point at 50.6 m ground range, 10.72 m for a cloud; predicted 10.58 m).
It is not the ping spacing (0.544 m, half the array: its ambiguity would be 0.2 m away), and not the synthesis beam
floor (a point's copy is -54.5 dB with the -40 dB floor and without it). What was missing is the level for extended
objects: a point's copy is defocused, **-54.3 dB at its peak but -29.6 dB in energy** against the point's main lobe;
an object larger than the resolution sums the copies of its parts, so its copy shows at about that energy: -33 to
-38 dB under the peak of a 2 m x 0.7 m cloud of points, -31 dB in energy, and on the box -14.2 dB in mean intensity
over the copy region against the box's own region (`tests/python/test_sas_scene_realism.py`). The point-target figure
"-47 to -54 dB" quoted in sections 1 and 3 and in `docs/handoff/OUTPUTS.md` holds for points only.

Before -> after on the reduced survey strip (leg 1 geometry, 56 pings, seabed strip 13.3 m x 1.5 m, gallery imaging):

| quantity | 8 per m^2, no noise | 5000 per m^2, Wenz noise |
| --- | --- | --- |
| copy region over image median | +26.1 dB | +4.6 dB |
| copy region over bed mean | +6.5 dB (a sparse bed's mean is its few points) | +2.8 dB |
| bed mean over median | +19.6 dB | +1.8 dB (Rayleigh 1.6) |
| bare-bed intensity std / mean | 20.5 | 1.19 (1.0 developed) |
| box shadow over bed mean | -22.8 dB | -24.0 dB |
| box over bed mean | +18.1 dB | +17.0 dB |
| synthesis on one core | 20 s | 548 s |

What would remove the copies (not done; each moves the design or the processing): receive elements at most a
wavelength or so apart (the grating lobe moves out of the transmit beam: at 32 elements and 3.4 cm it was at 7.6
degrees and -42 dB on a point, `tests/python/test_minsas_resolution.py`), a narrower transmit beam, or an
along-track ambiguity suppression in the processing. The element pitch is a design value (`ours`,
`configs/sonars/sas_minsas120.yaml`), so this is the owner's choice.

**Tests.** `tests/python/test_sas_scene_realism.py` (16): 22 SAS scenes and every one has noise; the density per scene
(table above) and the MINSAS 5000; the sparse ones are the named ones; quick runs keep thin seabeds; `seabed_mean` on
exponential speckle; the extended-object copy at the grating-lobe offset with energy between -36 and -24 dB.
Changed: `tests/python/test_sas_image_quality.py` (its no-noise deck test now drops the scene's ambient noise, as it
says), `tests/python/test_surface_frame.py` (`wreck_sas` thinned to 0.005 of its density, 25 per square metre: cost
only; the bound is unchanged).


## 9. Why dense SAS scenes are slow, and the opt-in convolution seabed (sonar-43ov)

Every number here is `ours` (measured in this package with `tools/sas_synth_cost.py` and the stage timers of
`python/gpusonar/sim/stage_timer.py`) unless marked. "One CPU core" is this shared 4-core machine; "A10G" is one GPU
job (an A10G box, the CUDA kernel as it was at the start of wave 10, before the `cpp` agent's restructuring).

**What is still slow or not done, first** (updated in `sonar-lnnh`, section 9.4): the convolution seabed now runs
whole on the C++ engine and on CUDA (a survey ping 0.8 s on an A10G against 14.3 s with the point bed); its record
error against the point kernel off the transmit main lobe was -19 to -25 dB with the two band knots of this section
and is -58 dB or better since `sonar-lnnh` (section 9.4); the Metal path is in source only. The point bed stays the
default and the reference; nothing shipped changed.

### 9.1 Where the time goes (the cost model)

The point bed is raw element-level time-domain synthesis: every seabed point, every receive element, every ping,
every sample of the pulse. Per ping:

- host (NumPy): evaluate the scene (6.2 M points on `sas_minsas_survey`, with the occluder shadow test), pair the
  paths, apply the beam floor: about 4.9 us a point a ping (survey: 27.7 s `scene_evaluate`, 0.85 s `paths`,
  1.7 s `beam_floor` a ping, A10G box's host);
- echo kernel: kept paths x elements x T fs sample updates (T fs = 2.5 ms x 60 kHz = 150 on the MINSAS scenes),
  each with its own delay warp, phase recurrence and 16-knot amplitude; per pair a set-up of 17 knots x (two sinc
  patterns and one power).

| quantity | `sas_minsas_speckle` (390 k bed points) | `sas_minsas_survey` (6.16 M bed points) |
| --- | --- | --- |
| paths kept by the -40 dB beam floor | 358 k (93 %) | 2.77 M (45 %) |
| sample updates a ping (paths x 48 x 150) | 2.6e+9 | 2.0e+10 |
| echo kernel, one CPU core | 66 to 80 s a ping, 30.5 ns an update | (about 600 s a ping, extrapolated) |
| echo kernel, A10G (old CUDA kernel) | 13.5 s a ping, 5.6 ns an update | 52.8 s a ping, 2.6 ns an update |
| host stages, A10G box | 2.4 s a ping | 30.2 s a ping |
| whole ping, A10G | 16.0 s | 83.1 s (160 pings: 3.7 h) |

The -40 dB floor of two sinc^2 patterns keeps points out to about +-27 degrees off broadside (+-26 m at 50 m), so it
culls little on these strips. Reading of `libs/sim/src/synth_cuda.cu` at the start of the wave: pair preparation
(stage A) is on the device, but in batches of 262,144 pairs (5461 paths x 48 elements; about 500 batches, three
launches each, a survey ping); the tile kernel's grid is 5 tiles x 48 elements = 240 blocks of 64 threads, and inside
a block a 150-sample pair keeps about 10 of the 64 threads busy, pair after pair; pings are not batched; the same
6.2 M still points are evaluated, shadow-tested and paired again on the host every ping. `nvidia-smi` showed 100 %
in bursts and 0 % for about half the samples, at most 760 MiB (job log, `sasfast1`). The `cpp` agent's restructured
kernel (several pairs a tile, batches from device memory; not this package) gave 41 s a survey ping with the device
27 % busy: most of a ping is now the host NumPy.

**What an image-domain simulator does instead** (general description, `ours`): it never forms element samples. It
writes the seabed reflectivity (a random complex field) straight onto the image grid and convolves it with the
system's point spread function, or computes each image pixel from the scatterers near it, so its cost scales with
the number of pixels (or scatterers) once, not with scatterers x elements x pings x pulse samples. It cannot show what
happens before the image (motion errors, element errors, grating-lobe ghosts, multipath, noise through the chain) and
it needs the point spread function as an input. Our chain synthesises the raw element records and runs the real
backprojection on them; that is why a dense bed costs 10^10 to 10^12 sample updates a scene.

**ApertureLab (the owner's look target).** From its public data card only (`idg101/Aperture_Lab_Synthetic_Aperture_Sonar_v1_1`,
read 2026-12-09; nothing downloaded): the images are "beamformed by time-domain back-projection at 10,000 scatterers
per square metre" (`confirmed`, the card), and image file names carry `simtype=ps`, `pm2=10000` and `tdbp`. The card
does not say whether element-level echoes are simulated before the back-projection, how long a swath takes, or on what
hardware; it distributes 8-bit images, labels, terrain and scene files, not raw or complex data. So we could not
establish why it is fast, or whether it is: a swath's compute time is not published. (`ps` may mean point scatterers;
that reading is ours, unconfirmed.)

### 9.2 The fast seabed: `synthesis: convolution` (opt-in)

A statistical generator of the reverberation-machinery kind (`python/gpusonar/sim/reverb.py`: a power against time
and angle with new Gaussian draws every ping, a `WorldTexture` multiplying the power) cannot make a SAS image: the
speckle of a SAS image is the coherent sum of the same scatterers seen from every ping and element, so the bed must
be a fixed world field sampled consistently by every ping, and its phase history must follow each scatterer's range
across the aperture. Any generator with the right element-to-element and ping-to-ping coherence is a deterministic
function of such a field, i.e. scatterers at least at the resolution's Nyquist density. So the fast path keeps the
point bed's scatterers (the same draws, the same positions and complex amplitudes) and makes each one cheap:

- per (scatterer, element) pair: one delay (the arrival of the pulse's middle, three passes for the element's
  motion), the amplitude at the two band edges (transmit and element sinc patterns and absorption at f_start and
  f_stop, linear across the pulse, as the kernel's knots), Lambert's law, spreading, and the time compression within
  the pulse kappa = -(v_tx . u_out + v_rx . u_back) / c;
- four complex weights (a cubic Lagrange fractional delay) into that element's impulse train on a grid U times finer
  than the record (U = ceil(16 f_half / fs): 6 on MINSAS);
- scatterers sorted into bins of kappa (width 0.15 / (pi f_mid T)); each bin's trains convolved once by FFT with that
  bin's compressed pulse, the remainder inside the bin carried to first order by a second train; decimated to the
  record's samples.

The cost per pair no longer grows with the pulse length. The trains are C++ (`sim_seabed_trains`,
`python/bindings/bind_seabed.cpp`, OpenMP over the elements) or NumPy (`engine: numpy`); the two agree to 6e-16.
The beam floor culls exactly the points the point bed drops, and the shadow test is the scene's own, each occluder
tested only on the points inside the cone that holds it (the same answer, `tests/python/test_fast_seabed.py`).

**Record-level agreement with the point kernel** (sparse bed, 48 points over 4 m x 6 m, two pings, the speckle
scene's sonar and motion; error energy over the record's energy): -33 dB with one delay and one amplitude a pair;
-40.8 dB with the two band-edge knots and the first-order time compression; -59.0 / -59.4 dB with the kappa bins
(-78.6 dB with the platform still: what remains is the motion within the pulse).

**Image-level validation** (the speckle scene's sonar, a 5 m x 4 m bed at 5000 per square metre, 100,000 points,
a 0.4 m x 0.4 m x 0.5 m cube, 15 pings, no noise; gallery imaging: linear interpolation, 1.6 beamwidths,
directivity weighting, Hamming replica, 1 cm pixels):

| quantity | point bed | convolution bed |
| --- | --- | --- |
| simulation, one CPU core | 160.9 s | 18.9 s (the cube still by the point kernel) |
| bare-bed intensity std / mean (exponential: 1.0) | 1.221 | 1.221 |
| bare-bed amplitude std / mean (Rayleigh: 0.52) | 0.592 | 0.592 |
| bed median over mean | -2.21 dB | -2.21 dB |
| speckle grain, amplitude autocorrelation half-width along track x range | 1.24 x 1.77 cm | 1.23 x 1.77 cm |
| shadow behind the cube, over the bed mean | -20.33 dB | -20.33 dB |
| shadow edge, 10 % to 90 % across track | 5 cm | 5 cm |
| cube over the bed mean | +20.05 dB | +20.04 dB |
| bed mean, convolution over point | | +0.007 dB |
| complex image correlation; difference energy | | 0.9999998; -75.3 dB |

The two beds are the same scatterers, so focusing, the decorrelation of the speckle with aspect across the aperture,
the grain and the shadow geometry are the point bed's by construction; the table shows the synthesis does not
change them.

**What it cannot reproduce** (stated limits; the point bed remains the reference): any tier but `free_field`
(multipath, refraction: refused); time-varying or moving beds, `model: fluid_sediment` (refused); frequency dependence
across the band beyond two knots; motion within the pulse beyond the kappa bins (second-order remainder); the INS
trajectory table, rotation-rate lever-arm velocity, board clock errors and element position errors (the last two
refused); coded transmit, steered transmit lines, sampled pulses, basin reverberation (refused); wake curtains and
cross-ping echoes for the bed; the per-path shadow treatment (straight lines from the projector and the array centre,
as the point bed without it).

### 9.3 Timing per shipped SAS scene (for the owner's choice)

Columns: (a) the point bed as shipped (5000 per square metre; 12,500 on UHF), old CUDA kernel on the A10G; (b) the
same at a quarter of the density (1250 per square metre, 0.5 per resolution cell: not developed speckle, amplitude
std / mean 0.79 in E2); (c) the convolution bed, one CPU core of this machine. "m" measured; "x" extrapolated from
the measured constants (host 4.9 us a bed point a ping; kernel 2.64 ns a sample update; convolution 14 us a kept point
a ping for 48 elements, scaled by elements; kept fraction 0.45 where a -40 dB floor is set and not measured, 1.0
without a floor); L4 taken equal to the A10G (not measured). Objects other than the bed are left out of (c).

| scene | bed points | pings | (a) points, A10G | (b) quarter density, A10G | (c) convolution, 1 CPU core | (c) convolution, A10G box (whole ping) |
| --- | --- | --- | --- | --- | --- | --- |
| `sas_minsas_survey` | 6.16 M | 160 | 3.7 h (m: 83 s a ping) | 0.9 h (x) | 1.8 h (m: 39.5 s a ping) | 66 min (m: 24.7 s a ping, 19.1 s of it the NumPy cull before the cone test) |
| `sas_minsas_speckle` | 0.39 M | 44 | 12 min (m: 16 s a ping) | 3 min (x) | 3 min (m: 4.4 s a ping) | 3.0 min (m: 4.0 s a ping) |
| `sas_minsas_boulder_field`, `sas_minsas_rocky_ripples` | 5.22 M | 64 | 1.3 h each (x) | 0.3 h (x) | 0.6 h each (x) | about 25 min each (x) |
| `sas_minsas_mesh_shipwreck` | 5.44 M | 64 | 1.3 h (x, plus the mesh) | 0.33 h (x) | 0.6 h (x, plus the mesh) | about 25 min plus the mesh (x) |
| `sas_uhf_mesh_shipwreck` | 13.6 M | 64 | 11.5 h (x, 96 elements x 375 samples) | 2.9 h (x) | 3.0 h (x) | 52 min (m: 49 s a ping; the bed 18.6 s, the mesh hull and its diffuse layer 27.2 s on the old kernel) |
| `wreck_sas`, `minefield_sas` (no beam floor) | 2.38 M | 80 | 42 min each (x) | 11 min (x) | 15 min each (x) | under 10 min each (x) |
| `rail_objects` | 0.28 M | 151 | 11 min (m: 667 s on an L4) | 3 min (x) | 13 min (x): no gain | not measured |

The A10G-box column (jobs `sasfast2` at 6e42538 and `sasfast3` at 88aa21c, 48 host cores, NumPy cull and FFTs on one
of them, the trains on all) predates the cone-limited shadow test, which took the survey's cull from 19 to 20 s to
7.7 s a ping on one core here; a rerun at the final head is owed. With the `cpp` agent's restructured kernel the
survey's point bed was 41 s a ping (1.8 h). The device kernel specified in the package report (one thread per pair,
atomic adds into the trains, batched FFTs; the static bed uploaded once, the cull and shadows on the device) is what
brings a survey to minutes.

### 9.4 The SAS default, the device kernel, the accuracy limit found and fixed, and the owner's table (`sonar-lnnh`)

Every number `ours`; A10G timings and images from the GPU job logs named (`convgpu2` at 75c1612; `convgpu4`, `convgpu5`,
`convgpu6` at 8c00499; `convgpu8` and `convgpu8base` at 2ab0546 and a4dd4b9); record errors on one core of this machine
(`tests/python/test_fast_seabed.py`).

**The known limit, first.** The convolution bed's raw element records are not the point bed's off the transmit main
lobe: with the ramp of this package they differ by -58 to -67 dB of a bed patch's own record energy there (-71 dB at
broadside); before it (4 knots, first-order ramp; what `convgpu5` imaged) by about -37 dB, and with the two knots of
section 9.2 by -19 to -25 dB. The SAS image agrees to -80 dB or better either way (below). Anyone using raw
off-broadside element records should set `synthesis: points`.

**The default (the owner, 2026-12-09: "make the fast seabed the default for sas").** In a SAS-mode scenario (the
sonar's `mode: sas`) a `type: seafloor` item without `synthesis` takes the convolution bed where the scenario allows it
(`fast_seabed.unsupported_reason`: the `free_field` tier, no basin reverberation, a still Lambert bed, an analytic
pulse, no transmit beam plan, no board clock errors, no cross-ping echoes, no INS pose table, no wake curtain) and the
point bed otherwise, with one log line (`gpusonar.sim.fast_seabed`) naming the bed and why. `synthesis: points` and
`synthesis: convolution` stay explicit; an explicit `convolution` the scenario cannot take refuses by name. Shipped SAS
scenes on the convolution bed: `sas_minsas_survey`, `sas_minsas_speckle`, `sas_minsas_boulder_field`,
`sas_minsas_rocky_ripples`, `sas_minsas_mesh_shipwreck`, `sas_uhf_mesh_shipwreck`, `wreck_sas`, `minefield_sas`,
`rail_objects`; on the point bed with the log line: `sas_auv_multipath` (image_source), `sas_auv_thermocline`,
`sas_auv_thermocline_iso`, `sas_auv_multipath_realenv` (refracted), `buried_objects` (sediment). FLS and long-range
scenes are untouched: record digests of `seafloor_objects_fls`, `fls_120k_mesh_shipwreck` and `flank_12km` (2 pings
each, CUDA) are identical before and after (`convgpu8` against `convgpu8base`).

**Record error by where a patch sits in the beam** (the `sas_minsas_speckle` geometry, one ping at x = -5 m, the
platform at 2.176 m/s, a 50 per square metre bed; error energy over that patch's own record energy):

| bed patch (x, m; broadside at x = -5) | 2 knots, first-order ramp on the constant term (`sonar-43ov`) | 4 knots, same ramp | 4 knots, second-order ramp on the whole polynomial, bins twice as wide (now) |
| --- | --- | --- | --- |
| broadside patch (ping at x = 2, bed 0 to 4) | -60.4 dB | -60.4 dB | -70.9 dB |
| 0 to 4 (5 to 9 m ahead) | -24.9 dB | not measured | -67.3 dB |
| 4 to 8 | -22.7 dB | -36.9 dB | -60.9 dB |
| 8 to 13 | -19.3 dB | not measured | -58.5 dB |

What the -37 dB was (single scatterers; the point kernel against the exact two-way delay solved here matches it, and the
convolution path's linear delay warp matches it to 2e-4 rad): inside a time-compression bin the remainder of the
compression (kappa less the bin's: up to half a bin plus the spread across the 1.07 m array, 2e-5) was applied to
first order to the amplitude polynomial's constant term only. Missing: the rest of the polynomial (near a pattern null
the amplitude changes fast across the band, so the x, x^2 and x^3 coefficients are as large as the constant one) and
the chirp's frequency change across the pulse (the remainder's phase is 2 pi kappa (u - T/2) f(u), not f_mid). Now the
whole polynomial is multiplied by exp(-i (theta1 x + theta2 x^2)) to second order (theta1 = 2 pi f_mid kappa T, theta2
= 2 pi B kappa T): BAND_KNOTS + RAMP_ORDER = 6 trains, bins twice as wide (KAPPA_BIN_PHASE 0.15 -> 0.3). Single
scatterers 0 to 14 m off broadside, moving: -56.9 to -79.7 dB; the worst (-56.9 dB at 10 m) is the platform-still floor
there (-57.3 dB). Two knots still fail off broadside (-15 to -29 dB with the new ramp), so the knots stay at four.
The Metal kernel keeps the first-order ramp until it is ported (`ramp_order: 0` forced in the binding).

**Why the image agrees when the record does not** (verified here): `sas_minsas_speckle` at 5 % density, 44 pings,
host, the first-order ramp: image difference energy -81.7 dB with the gallery's 1.6 beamwidths of aperture and still
-81.5 dB with 8 beamwidths, so it is not that the aperture leaves the sidelobe pings out. The off-lobe patches carry
24 to 36 dB less record energy than the broadside one (the table's runs: 9e-5, 5e-6 and 7e-6 against 0.02), and the
imaging's directivity weighting lowers them further, so their -20 to -37 dB error is -60 to -80 dB of the image's
energy (`ours`, reasoning on these measurements).

**Image level, `tools/conv_bed_image_check.py` on CUDA (`convgpu5`, 4 knots and the first-order ramp)**, first leg in
full, receiver noise off, the gallery's imaging, 2 cm pixels:

| quantity | `sas_minsas_survey` (80 pings) point / convolution | `sas_minsas_mesh_shipwreck` (64) | `sas_minsas_speckle` (44) |
| --- | --- | --- | --- |
| bare-bed intensity std / mean | 1.916 / 1.916 | 9.876 / 9.874 | 1.233 / 1.233 |
| amplitude std / mean | 0.966 / 0.966 | 1.292 / 1.292 | 0.604 / 0.604 |
| median over mean | -5.68 / -5.68 dB | -6.57 / -6.57 dB | -2.33 / -2.33 dB |
| darkest 10 % of 0.5 m cells over the bed mean (shadows) | -34.05 / -34.05 dB | -41.93 / -41.93 dB | -1.85 / -1.85 dB |
| objects over the bed mean | hull +12.02, deckhouse +5.49, mast -22.49, cable +29.02, rocks +19.74, cube +23.64 (both) | hull +15.61, mines +13.63 / +22.92, trihedral +47.10 (both) | cube +26.81, cable +18.61, rocks +21.49, pipe +24.23 (both) |
| bed mean, convolution over point | +0.001 dB | +0.001 dB | +0.001 dB |
| complex correlation | 0.9999999 | 0.9999999 | 1.0000002 (float32 sums; complex128 since) |
| difference energy | -79.5 dB | -101.4 dB | -81.9 dB |
| simulation wall, point / convolution | 1387 / 79 s | 1199 / 382 s | 112 / 12 s |

The "bare bed" here is pixels more than 1 m from every non-seafloor scatterer; on the mesh wreck it holds hull
shadows, hence the large std / mean (the same on both beds). The grain printed in `convgpu5` is wrong on the mesh
wreck (taken over non-bare pixels; fixed since). The remaining scenes and the second-order ramp: GPU job `convgpu9`
(owed).

**Timing per shipped dense SAS scene, A10G, later-ping wall** (point bed `rows`; convolution as the default runs it now,
6 trains, `convgpu8`; earlier forms in brackets):

| scene | path now | point bed | convolution | run, point | run, convolution | log |
| --- | --- | --- | --- | --- | --- | --- |
| `sas_uhf_mesh_shipwreck` (64 pings) | convolution | 137 s | 16.7 s | 2.4 h | 18 min | convgpu6, convgpu8 |
| `sas_minsas_boulder_field` (64) | convolution | 15.6 s | 1.38 s (4 knots 0.88) | 17 min | 1.5 min | convgpu6, convgpu8 |
| `sas_minsas_mesh_shipwreck` (64) | convolution | 14.7 s | 3.66 s (4.05) | 16 min | 3.9 min | convgpu6, convgpu8 |
| `sas_minsas_survey` (160) | convolution | 14.29 s | 1.26 s (0.81; 2 knots 0.48) | 38 min | 3.4 min | convgpu2, convgpu8 |
| `sas_minsas_rocky_ripples` (64) | convolution | 11.1 s | 1.37 s | 12 min | 1.5 min | convgpu8 |
| `wreck_sas` (80) | convolution | 5.9 s | 0.33 s | 7.9 min | 27 s | convgpu6, convgpu8 |
| `minefield_sas` (80) | convolution | 5.3 s | 0.36 s | 7.1 min | 29 s | convgpu8 |
| `sas_minsas_speckle` (44) | convolution | 2.23-2.38 s | 0.31 s | 1.7 min | 14 s | convgpu6, convgpu8 |
| `rail_objects` (151) | convolution | 1.25 s | 0.25 s | 3.1 min | 38 s | convgpu6, convgpu8 |

The six trains cost about 1.6x the four-train bed on the device (survey bed 0.76 -> 1.21 s). The mesh wrecks'
convolution pings are mostly not the bed: on `sas_uhf_mesh_shipwreck` 6.7 s is the point kernel for the hull's, mines'
and trihedral's own scatterers (211,362 kept paths x 96 channels x 375 pulse samples, 0.88 ns an update), 3.2 s the
mesh physical optics and 6.0 s the bed (96 elements); the mesh shadow test of the bed went 3.2 -> 0.008 s with the C++
test (`conv_seabed_mesh_hidden`; minsas wreck 1.20 -> 0.009 s).

What the convolution bed refuses when named: any tier but `free_field`; moving beds and beds with a `model`; analytic
records; arbitrary or sampled pulses; element position errors and board clock errors; steered transmit lines; coded
transmit; basin reverberation. What it does not model: the INS trajectory table, the rotation-rate lever-arm velocity,
wake curtains and cross-ping echoes for the bed (the default falls back to the point bed for these).

## 9. Along-track ambiguity suppression (`sonar-v6rn`): the grating-lobe copies, weighted out in the processing

The owner chose suppression in the processing on 2026-12-08 ("use ambiguity suppression"), not a change of the array
pitch or transmit beam. Every number here is `ours`, measured on the reduced survey strip of section 8 (leg 1
geometry, 56 pings, 50.5 to 54.5 m of range, host backend, one core) unless marked.

**What is not suppressed, or got worse, first.**

0. **The `sas_auv` scenes are not suppressed at all** (`wreck_sas`, `minefield_sas`, `stripmap_points`,
   `point_grid_sas_auv`, `sas_auv_multipath`, `sas_auv_mesh_multipath`, `sas_auv_thermocline`,
   `sas_auv_thermocline_iso`). That array's element, pitch and projector are all 4 cm, so its grating lobe
   (lambda / pitch = 0.19 in direction cosine) sits where the transmit beam is still up: at the processed band's edge
   the ambiguity equals the signal, and its copies are far stronger than MINSAS's (about -16 dB in energy one side,
   predicted by the pattern model, `ours`; not measured on a scene here). Weighting them out costs resolution beyond
   the tolerance: the main lobe would go from 2.0 to 3.4 cm (1.7 x D/2, predicted) at -20 dB, and in a quick gallery
   run with the weight forced on, `minefield_sas`'s sphere fell from 4.1 to -24.0 dB over the median (lost) and
   `wreck_sas`'s sharpness with estimated motion from 310 to 246. So the default leaves an array alone when the
   predicted main lobe with the weight exceeds `max_widening` (1.2) x D/2 (`recon.sas.predicted_width`), and these
   eight scenes image as before, bit for bit. Suppressing their copies needs the owner: a finer receive pitch or a
   narrower transmit beam (a design change), or accepting the resolution (`{max_widening: null}` forces the weight).
1. **The copy is weaker, not gone.** With the default (`ambiguity_suppression: weight`, `level_db: -20`) a copy keeps
   about -36 dB of its object's energy (it had about -31). Beside the 2 m box 18 dB over a 5000-per-m^2 bed, the
   copy region now reads +1.6 dB over the bed mean (+3.5 dB before): the copy itself is about 3.5 dB under the bed
   mean, a faint lift of the speckle where it was a visible smear. A stronger level removes more and costs more
   resolution (table below); no linear processing removes it without that cost (theory below).
2. **Along-track resolution is coarser.** The main lobe widens from 1.84 cm to 2.35 cm with the gallery's imaging
   (`fov_factor: 1.6`, directivity weighting), from 1.92 cm to 2.26 cm with `recon.sas_image`'s own defaults: 1.12
   and 1.08 times the design D/2 = 2.1 cm. The stated tolerance for the default was 1.2 x D/2 (2.52 cm).
3. **The along-track peak sidelobe rises** with gallery imaging, -34.1 to -30.4 dB (integrated -28.2 to -25.3 dB),
   because the weight narrows the band the directivity taper shaped; with the plain defaults it falls, -25.8 to
   -29.7 dB (integrated -17.5 to -23.7).
4. **Image levels drop by about 1 dB** (the bed mean -1.07 dB with gallery imaging): the weight removes energy from the
   band's edges. Levels against the bed or the median (`object_over_median_db`, the box 18.1 dB over the bed) do not
   move. Figures are scaled to the seabed mean (section 8), so they do not change from that.
5. **The full scenes are not re-measured here** (they are GPU scenes): the gallery metrics
   (`ghost.*.at_copy_over_bare_seabed_db` and the rest of `docs/figures/gallery.json`, `docs/handoff/OUTPUTS.md`
   1.4 and 1.5) are the state before until the GPU re-render (`GPUSONAR_JOB=gallery`).

**The mechanism, confirmed on one point and on a 2 m object.** The copy is formed in the backprojection itself: for
each ping the kernel sums the 48 elements with the delays of the pixel, which steers the receive array to the pixel's
look angle; an element pitch d of 5 wavelengths gives that receive beam grating lobes at sin(theta) = sin(theta_p) +-
lambda / d, so a scatterer at that angle on the same range ring adds in phase. Over the pings the copies do not focus
(the scatterer's range history is not the pixel's), so a point's copy is -52.8 dB at its peak but -30.8 dB in energy
(measured here; section 8 had -54.3 and -29.6 on its grid). In the displaced-phase-centre view the same thing is the
along-track sampling: each transmit-element pair acts as one phase centre midway between them (the phase centre
approximation, `confirmed` in Zhang & Yang 2021, *Remote Sensing* 13, 5008, open access: "a virtual element located
midway between the transmitter and receiver transmits and receives the signal"), so the phase centres lie d/2 = 1.13
cm apart and the two-way along-track wavenumber 2 k sin(theta) is sampled at 2 pi / (d/2): energy from sin(theta) +-
lambda / d aliases onto sin(theta) (that an along-track sampling below Nyquist gives ambiguous targets: `confirmed`
in the same paper; the grating-lobe relation for a uniform line, `confirmed` in this repository's earlier rows of
`docs/REFERENCES.md`; the aliasing of the transmit-times-element pattern onto the processed band: `ours`). Only the
two-way pattern P(u) = tx(u) element(u) at the aliased directions decides the copy's level: with the transmit
aperture 4.2 cm and the element 2.2 cm, P is -52 dB at u = 0.199 (the element's null nearly on the lobe) but -23 dB
at the edge of the processed band, so the copy's energy comes from the looks near the band's edges. A pattern model of
that (`ours`, P from `sonar::directivity`) predicts -29 dB one side for gallery imaging, measured -30.8 dB.

What follows for the remedies (`ours`): once the data are sampled, the copy's energy sits inside the processed band,
so no filter before or after imaging can separate it (remedy b); a taper over the receive array does not lower a
grating lobe and, with each ping advancing half the array, modulates the phase-centre sequence every ping (0.544 m),
which makes ambiguities 0.2 m from every target (remedy c); a coherent estimate of the copy from the main image would
need the scene's reflectivity at the look angle 11.5 degrees away, which the image does not hold for anything with
more than one scatterer per resolution cell (a bed, an extended object), so it can cancel isolated points only (remedy
d, not built). What is left is to weight each look by how much ambiguity it lets in (remedy a).

**The weight** (`libs/recon/include/sonar/recon/backproject_kernel.hpp` `ambiguity_weight`, `ours`): each ping's look
at a pixel, at direction cosine u along the transmit's azimuth axis, is weighted by
w = s^2 rho^2 / (s^2 rho^2 + a^2), s = P(u), a^2 = P(u + du)^2 + P(u - du)^2, du = lambda / d (the records' centre
frequency and sound speed, the elements' pitch along track; `recon.grating_spacing`), rho = 10^(level_db / 20). It is
1 where the pattern holds the grating lobe far under rho, 1/2 where the ambiguity-to-signal ratio a/s equals rho, and
goes to 0 beyond: a smooth limit of each pixel's processed azimuth band to the looks that are unambiguous to that
level. It multiplies whatever weighting the call has (`directivity_weight`, `fov_factor`). It is computed per ping and
pixel in the kernel, so the host (OpenMP), CUDA (the same header) and Metal (`backproject_metal.metal`, mirrored) apply
it alike; the NumPy mirror is `recon.ambiguity_weight`. Arrays with no grating lobe in view (one element along track,
or du of 1 or more: the rail SAS at 0.3 mm pitch and 2.72 MHz, the sub-bottom array) are imaged as before, bit for bit.

**The remedies, measured** (gallery imaging unless marked; copy = against the object's own, peak and energy; width =
along-track -3 dB; PSLR, ISLR along track; speckle on a bare 5000-per-m^2 bed, Rayleigh 1.0 and 1.6 dB):

| method | point copy peak / energy, dB | 2 m cloud copy peak / energy, dB | box: copy region over bed mean, dB | width, cm (x D/2) | PSLR / ISLR, dB | bed std/mean, mean/median dB | cost (grid of 750 x 70 pixels) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| none (before) | -52.8 / -30.8 | -37.9 / -31.1 | +3.52 | 1.84 (0.88) | -34.1 / -28.2 | 1.165, 2.13 | 2.0 s |
| (a) weight, -15 dB | -53.9 / -33.4 | -38.9 / -33.7 | +2.39 | 2.08 (0.99) | -32.2 / -27.2 | 1.148, 2.08 | 2.0 s |
| **(a) weight, -20 dB (the default)** | -54.7 / -36.3 | -40.3 / -36.1 | +1.61 | 2.35 (1.12) | -30.4 / -25.3 | 1.135, 2.02 | 2.4 s |
| (a) weight, -25 dB | -56.8 / -40.7 | -42.6 / -39.6 | +0.93 | 2.76 (1.31) | -27.7 / -23.0 | 1.121, 2.00 | 1.8 s |
| (a) weight, -30 dB | -60.5 / -46.1 | -45.6 / -43.7 | +0.51 | 3.37 (1.60) | -24.8 / -20.2 | 1.101, 1.93 | 1.9 s |
| (b) hard band limit, `fov_factor` 1.0 | -51.6 / -34.1 | -38.8 / -34.4 | +2.04 | 2.41 (1.15) | -22.6 / -19.0 | 1.125, 1.98 | 1.3 s |
| (b) hard band limit, `fov_factor` 0.8 | -51.6 / -38.6 | -38.6 / -37.2 | +1.24 | 2.94 (1.40) | -20.2 / -16.7 | 1.103, 1.91 | 0.8 s |
| (c) Hann taper over the 48 elements | -49.0 / -30.7 | -36.4 / -31.3 | +3.49 | 1.84 (0.88) | -6.8 / -3.8 | 1.095, 1.87 | 2.2 s |
| (e) the multipath sub-aperture coherence gate (`multipath_suppression: subaperture`, D-368) | -72.8 / -55.7 | -54.4 / -55.1 | +1.91 | 1.84 (0.88) | -36.5 / -31.2 | **1.606, 3.81** | 4.2 s |
| `recon.sas_image` defaults (`fov_factor` 1.13, no directivity): none | -49.2 / -30.5 | -36.8 / -31.1 | +3.40 | 1.92 (0.91) | -25.8 / -17.5 | 1.147, 2.04 | 1.0 s |
| the same, weight -20 dB | -53.6 / -34.7 | -39.3 / -34.8 | +1.96 | 2.26 (1.08) | -29.7 / -23.7 | 1.135, 2.02 | 0.9 s |

Reading it: (a) gives about 1 dB less copy energy per 0.1 cm of main lobe, and at equal width 2 to 3 dB less copy
and 8 dB lower sidelobes than a hard band limit (b); (c) leaves the copy and raises 0.2 m ambiguities to -6.8 dB;
(e) hides isolated copies but is a coherence gate: it darkens the speckle unevenly (std/mean 1.61 against 1.0 for
developed speckle) and leaves the box's copy region at +1.9 dB. The default is (a) at -20 dB: the most suppression
within the 1.2 x D/2 tolerance. `level_db: -25` (1.31 x D/2; the class's published sheet gives 3.3 cm before post-processing, `configs/sonars/sas_minsas120.yaml` header)
puts the box's copy at +0.9 dB over the bed and is the next step if the owner prefers it; `none` is the image before.
The point copy's "at" offset (10.4 to 10.5 m) is the predicted 10.58 m within the grid; the cloud's 10.72 m.

**Before -> after on the shipped scenes, reduced** (`tools/gallery.py --quick --backend host`: thinned seabeds of 4 to
9 per m^2, 40 to 80 pings; the full scenes are GPU work). Worst first. The thin quick seabeds are points, not speckle,
so the image median is a sidelobe floor and every `object_over_median_db` rises with the lower sidelobe floor; read
the differences, not the levels.

| scene | quantity | before | after |
| --- | --- | --- | --- |
| `sas_minsas_speckle` | seabed over median (the only quick scene whose bed is speckle) | 30.8 dB | 29.8 dB (-1.0) |
| `sas_minsas_speckle` | calibration cube over median | 46.1 dB | 45.4 dB (-0.7) |
| `sas_minsas_speckle` | speckle contrast (1.0 developed) | 4.11 | 3.83 |
| `sas_minsas_speckle` | the cube's copy over bare seabed | -0.5 dB | -4.2 dB |
| `sas_minsas_speckle` | the cable's copy over bare seabed | +0.1 dB | +0.0 dB |
| `sas_minsas_survey` leg 2 | wreck mast over median | 3.2 dB | 2.9 dB (-0.3) |
| `sas_minsas_survey` legs 1, 2 | wreck hull, deckhouse, cable, rocks, cube over median | 28.8 to 49.5 dB | +1.3 to +2.4 dB each |
| `sas_minsas_survey` legs 1, 2 | shadow beyond the wreck (far strip over near strip) | -32.2, -42.4 dB | -38.5, -46.1 dB |
| `sas_minsas_survey` leg 2 | deckhouse copy over the deckhouse (`ghost`: copy and object over bare seabed) | -8.2 dB | -7.7 dB (the quick bed is too thin for this measure: its "bare seabed" is a few points) |
| `sas_minsas_boulder_field`, `sas_minsas_rocky_ripples` | every object over median | 34.6 to 44.9 dB | +1.3 to +2.1 dB each |
| `wreck_sas`, `minefield_sas` (and the other six `sas_auv` scenes) | everything | | unchanged, bit for bit (the guard; with the weight forced, `minefield_sas`'s sphere was lost: item 0) |
| `rail_objects` (and the other rail and the sub-bottom scenes) | everything | | unchanged, bit for bit (no grating lobe in view) |
| `sas_minsas_mesh_shipwreck`, `sas_uhf_mesh_shipwreck` | | | not run (mesh scenes on a CPU); `sas_uhf_600k` is weighted (predicted width 0.88 -> 1.08 cm, 1.08 x D/2) |

No object was lost on the MINSAS scenes; the mast, the faintest object, lost 0.3 dB on one leg and gained 1.5 on the
other. CPU time per quick scene is unchanged within run-to-run noise (79 to 86 s for the survey).

**Keys** (new): `ambiguity_suppression` of `recon.sas_image` and `recon.sas_multipath_gate` and of the chain's
`{stage: sas_image}`: `weight` (default), `none` (or `null` / `false`), or
`{method: weight | none, level_db: -20.0, max_widening: 1.2}` (`max_widening: null`: no resolution guard). A call's
`stats["ambiguity_suppression"]` says whether the weight was applied and, if not, why.
`core.backproject(..., ambiguity=(du, rho))` and `BackprojectSession.backproject(..., ambiguity=)` underneath.

**Tests.** `tests/python/test_sas_ambiguity.py`: the grating spacing is lambda / pitch and none for one element; the
NumPy weight is 1/2 where the ratio equals the level; the kernel applies the NumPy weight ping by ping (one ping,
ratio of images); `none` is the image before bit for bit; the cloud's copy energy falls at least 3.5 dB and under
-34.5 dB; the along-track width stays within 1.2 x D/2; the width model matches the measured widths; a `sas_auv`
strip is left as it was, bit for bit, and says why; CUDA and Metal match the host (device-gated). The physics tests
of section 8 (`test_sas_scene_realism.py` copy test, `test_minsas_resolution.py` pitch test) now name `none`.
Pins moved by the default (`tests/python/test_minsas_resolution.py`): the point's along-track width 2.1 +- 0.2 cm ->
2.35 +- 0.15 cm (2.34 measured; 2.1 cm still pinned with `none`), the same in the uneven-phase-centre test, and the
display-weighting test's 2.0 +- 0.2 cm -> 2.35 +- 0.15 cm (2.38 measured); the largest along-track sidelobe beyond
0.2 m < -30 dB -> < -28.5 dB (-29.1 measured; < -30 still pinned with `none`), and the display test's near
sidelobe < -32.5 dB -> < -29.0 dB (-29.9 measured). `tests/python/test_multigpu.py` spells out the weight in the
tiled call that is held equal to `sas_image`.
