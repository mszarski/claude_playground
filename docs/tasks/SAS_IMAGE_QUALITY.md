# Why the simulated MinSAS images do not look like SAS images (sonar-6w61)

Written 2026-12-08 for issue `sonar-6w61`. Investigation only: no shipped scene, record or committed figure was
changed. **Since `sonar-2djs` (section 8) the shipped SAS scenes carry dense seabeds and receiver noise and the SAS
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
- **No edge-diffraction term by default.** (Since added opt-in, section 10, from a source the owner supplied.) No
  readable source was found at first for a first-order wedge diffraction coefficient in time to ground one. The physical-optics integral already carries the physical-optics part of an edge's return at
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
   Not applied to SBR bounces by default (opt-in `roughness_bounces: all` since sonar-h5es, section 12.1). The energy
   taken is not handed to the diffuse layer.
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

## 9. Against Urick's target strengths, and the diffuse placeholders revisited (sonar-r6hk)

Sources (owner's copies, reading notes): Urick, *Principles of Underwater Sound*, chapter 9, Tables 9.1 and 9.3
(`docs/references/target_strength_urick.md`; edition not shown on the pages); Bell and Linnett (1997)
(`docs/references/sidescan_simulation_bell_linnett_1997.md`). Every comparison number below is `ours`.

What disagrees, worst first:

1. **Our hulls at exact horizontal beam aspect are 35 to 51 dB above Urick's nominal ship value.** Physical optics
   on a smooth hull side gives 59 to 75 dB re 1 m coherently at horizontal beam aspect (120 to 750 kHz), 49 to 65 dB
   averaged over +-5 degrees of aspect, against +25 dB re 1 yd (+24.2 re 1 m, "highly uncertain") for surface ships
   at beam (Table 9.3). The side of a smooth mesh acts as a large plate; a real hull is plated, dented, fouled and
   framed. The shipped scenes never look at a hull horizontally (the sonars are 4 to 16 m above the bed), so their
   in-scene levels are lower (FLS 15.5 to 18.1 dB, harbour 3.4 dB, SAS 2.8 to 3.0 dB, section 7) and within or below
   the nominal range; but any scene with horizontal incidence on a hull would be implausible. The opt-in facet
   roughness reduces exactly this (1 mm rms takes 33 dB from a normal-incidence glint at 330 kHz); no roughness value
   has a source (since sonar-h5es: named hull conditions from Schultz 2007, opt-in; they do not
   close this gap, section 13).
2. **The diffuse layer is 3 to 5 dB below Urick's lowest mine value, and 16 to 19 dB below the ships' off-beam
   value.** Its expected target strength (mu x sum of lit area x cos^2, shadowing ignored): mines -28.8 to -30.4 dB
   re 1 m (horizontal and 20 degrees grazing) against Urick's mines off-beam +10 to -25 dB re 1 yd (+9.2 to -25.8 re
   1 m); hulls -1.3 to -4.7 dB against ships off-beam +15 re 1 yd (+14.2 re 1 m).
3. **Our Manta mines at horizontal incidence are below Urick's whole mine range** (-36 to -51 dB re 1 m from physical
   optics): a truncated cone's sloping casing has no specular normal in the horizontal plane, while Table 9.3's mines
   are "quasi-cylindrical" (p. 315) with a beam-aspect glint of +10 dB re 1 yd. Different shapes; not a fault of the
   model, but the Manta is not Urick's mine. In-scene (seen from above) the mines' levels are -20 to -4 dB re 1 m
   (section 7), inside Urick's off-beam range.

The physical-optics model itself agrees with Table 9.1 (`tests/python/test_mesh_urick_forms.py`, both engines, 100
kHz, far field; measured error, then the test's bound): rectangular plate normal and at 0.5 to 9.8 degrees 0.00 dB
(0.05); circular plate normal and at 0.5 to 4 degrees 0.0001 dB (0.05); large sphere a^2/4 at three directions,
81,920 facets, -0.09 to +0.05 dB (0.25; 20,480 facets were 0.5 dB low on axis); ellipsoid (bc/2a)^2 along two axes
+0.09 and -0.12 dB (0.3); finite cylinder aL^2/2lambda at broadside and three roll angles, sagitta lambda/512, -0.17
to +0.15 dB (0.3; coarser tessellation errs by up to 0.5 dB) and off broadside with (sin beta / beta)^2 cos^2 theta
within 0.5 dB; triangular corner reflector L^4 / 3 lambda^2 on axis (three-bounce SBR) -0.18 dB (0.3). Forms outside
physical optics (ka << 1), infinite forms, aspect averages and the conical tip are not tested (the test's docstring).

**The diffuse placeholders: kept, not moved.** Neither source gives a diffuse strength for a man-made surface:
Urick's Table 9.3 gives whole-target values (specular and structure included; mines off-beam a 35 dB range; ships
"highly uncertain"), and Bell and Linnett give objects the seabed's Jackson law through their facet normals, with no
object values. A target-strength budget does not fix one either: matching the diffuse layer alone to the bottom of
Urick's mine off-beam range would need mu about -21 dB for a casing (+4 dB on the placeholder), and matching the ships'
off-beam +14 dB re 1 m would need mu about -4 dB for corroded steel, above a perfectly diffuse (Lambert) surface's
1/pi (-5 dB), so the ship value cannot be a diffuse-only value. The table keeps -20 / -20 / -25 dB as
`ours, unconfirmed`, now with this check stated in `configs/materials/mesh_materials.yaml`. No default moved.

## 10. Opt-in edge diffraction (Svensson, Fred and Vanderkooy 1999; sonar-r6hk)

Source: `docs/references/edge_diffraction_svensson_1999.md`. Code: `python/gpusonar/sim/edge_diffraction.py`, the
`edge_diffraction` mode of `MeshShape`; tests `tests/python/test_edge_diffraction.py`. Off by default: no shipped record
moves. What is missing or worse, first:

- **First order only.** Edge-to-edge diffraction ([SFV99] eq. (37)) is not built; the paper needs it for plates at
  large receiver angles and for thick plates. No elastic faces: the wedges are rigid; the faces' `reflection` scales
  the edge term (`ours`).
- **It replaces physical optics, it does not add to it.** The paper's field is geometric acoustics plus edge
  diffraction; physical optics already carries a (Kirchhoff) edge contribution, so adding the edge term to it would
  count the edges twice. With the option on, a mesh returns each facet's specular image (1 / (m + l)) plus its
  edges' secondary sources; SBR bounces (second order) stay as they were.
- **NumPy only** for the edge kernel (the shadow test of images and edge elements uses the mesh BVH, C++ when built):
  a note for the C++ parity agent.
- **Cost:** about a quarter-wavelength element (`edge_element_m`) plus 2 x 31 graded elements per edge. The 18 m
  hull at 120 kHz (9279 facets, edges above 0.5 degrees of dihedral) is 1.14 million edge points against 19,876 PO
  points (57 times), 3.7 s a ping on one core; the Manta mine at 330 kHz 76,581 against 15,544 (0.1 s a ping).

Validation (`ours`, both mesh engines for the mesh mode):

- **Rigid disc on axis against [SFV99] eq. (47) and Table I** (radius 1 m, 720-gon, its open boundary as edges):
  -1.2377 / -1.2936 / -1.2487 / -1.1729 / -1.0940 at heights 1.1 / 1.5 / 3 / 5 / 10 m, normalized to the specular
  reflection: equal to eq. (47) to four digits and -1.37 to -0.10 % from the paper's T-matrix reference, the same
  errors the paper prints for eq. (47) (Table I is reproduced; the paper bounds them by 2.3 %).
- **Against the Biot-Tolstoy impulse response eq. (1)** (the paper's Fig. 5(a) geometry, thin plate and a 90-degree
  solid corner, 0.2 to 10 kHz): within 0.0084 dB and 0.012 degrees (an implementation check).
- **Reciprocity** (source and receiver swapped, a box): equal to 1e-9; the two branches either side of the apex
  equal within 2 % ([SFV99] eq. (20)).
- **Continuity across the reflection boundary** of a half-plane (geometric reflection plus edge, 0.3 degrees either
  side): the jump is below 5 % of the reflection's amplitude, where geometric acoustics alone jumps by 100 %.
- **Plates in the far field:** a box's top face at normal incidence gives (A / lambda)^2 of Urick Table 9.1 within
  0.1 dB (the image of the infinite plane, R / 2, and the four edges cancel); a 0.5 m x 0.3 m plate at 0.5 and 1.2
  degrees off normal equals the physical-optics form within 0.3 dB. Further off specular the two models part:
  +0.02 dB at 3.9 degrees, +0.17 dB at 9.8 degrees (plate); +3 to +10 dB and -5 dB on a cylinder and a box at larger
  angles. No citable reference value there (the paper's plate example, Fig. 12, is a figure); physical optics is the
  approximation the paper calls wrong off specular, first-order diffraction the one that misses higher orders.

Effect on two scenes with the option on (`ours`; one CPU core; the item alone, monostatic; level = coherent echo,
referred to the target's centre, dB re 1 m, mean over the track positions; spread = its standard deviation; body =
share of the target's 10 cm ground cells whose coherent sum exceeds the bare seabed's mean in a cell; these coherent
metrics differ from section 7's incoherent ones, so the numbers are not comparable with that table):

| scene / item | model | level (dB) | spread (dB) | body |
| --- | --- | --- | --- | --- |
| `sas_minsas_mesh_shipwreck` fore mine (9 positions) | PO, no diffuse | -16.0 | 9.5 | 0.22 |
| | GA + edges, no diffuse | -15.5 | 9.0 | 0.07 |
| | PO + diffuse (shipped) | -14.7 | 8.7 | 0.47 |
| | GA + edges + diffuse | -14.5 | 8.6 | 0.43 |
| `fls_120k_mesh_shipwreck` hull (3 positions) | PO, no diffuse | 21.5 | 1.1 | 0.15 |
| | GA + edges, no diffuse | 21.5 | 1.0 | 0.12 |
| | PO + diffuse (shipped) | 21.3 | 1.1 | 0.59 |
| | GA + edges + diffuse | 21.3 | 1.0 | 0.61 |

Worst first: the specular part's body falls (mine 0.22 -> 0.07, hull 0.15 -> 0.12): the edge sources concentrate the
off-specular return on the edges, where physical optics spread it over the facets. The echo level moves by at most
0.5 dB; with the diffuse layer the body barely changes (0.47 -> 0.43, 0.59 -> 0.61). The option does not fix the
look of the images; the diffuse layer does that.
## 11. Receiver self-noise in the SAS scenes (`sonar-2djs`, owner 2026-12-08: shadows are not to stay dark)

The option is `sonar-lhd7`'s (`receive.self_noise` on the sonar, `receiver.self_noise` on the scene; `self_noise_level_db` in
`python/gpusonar/sim/noise.py`, the reading note `docs/references/thermal_noise_mellen_1952.md`). Approved default move.

**Unsourced, first.** The figure is a GENERAL one, `ours` and `unconfirmed` for every SAS sonar here: amplifier noise
figure F = 3 dB and broadband receive efficiency eta = 10 %, so F/eta = 13.0 dB and the self-noise is
10 log10(F/eta - 1) = 12.8 dB over Mellen's (1952) thermal floor (`confirmed`: his p. 480 factor and Eq. (3), read by
`sonar-lhd7`). No open source gave a figure for 20 kHz to 2.7 MHz; the plausible range is F/eta 3 to 23 dB. The
uncalibrated chains (`sas_auv`, `sas_rail`) take `reference_source_level_db: 215.0`, the SAS design source level
their Wenz-rule noise already uses (`ours`). The subbottom pair (`buried_cylinder`, `buried_objects`) is left
without it: at 20 kHz wind noise dominates and self-noise would add 0.1 dB.

**What it did (CPU, reduced, ours):**

| measure | Wenz only | Wenz + self-noise |
| --- | --- | --- |
| MinSAS image noise floor re bed mean, 50 m (`sas_minsas_survey` strip) | -28.5 dB | -15.8 dB |
| `wreck_sas` image noise floor re bed mean | -46.9 dB | -34.5 dB |
| box shadow re bed mean, survey strip (5000 per m^2) | -24.0 dB (sidelobes) | -15.1 dB (noise: the floor is -15.0 dB) |
| box over bed mean | +17.0 dB | +16.9 dB |
| along-track copy over bed mean | +2.8 dB | +2.8 dB |
| bed intensity std / mean | 1.19 | 1.18 |

So on MinSAS the shadows now sit at the noise, about 15 dB under the bed at 50 m and less at the far edge; on
`sas_auv` they stay sidelobe-limited (noise 34.5 dB under the bed). On the rail (2.72 MHz, uncalibrated) the
thinned gallery image's median is noise and rises 7.7 dB, so every object's level over the median falls 7.7 dB
(pipe 37.8 -> 30.0, brick 34.3 -> 26.6, ball 30.8 -> 23.1, pebbles 32.2 -> 24.5) while objects over the floor do not
move (pipe 2.7 dB over the floor before and after): no object is lost, so the rail keeps the self-noise; in ADC terms
the total noise (1.3e-4) is still a quarter of a 12-bit step. Re-pinned: `test_rail_sas_over_a_floor_with_objects`
(30/28/25/25 -> 22/20/17/17, the measured shift with the margins kept).

**Still owed.** The dense full-scene figures: the 8-scene gallery job hit the L4's 3 h limit before finishing the survey
(over about 2.5 h alone); they wait for the dense-seabed speed work (`sasfast`). The along-track copies of section 8
wait for the ambiguity suppression in the reconstruction (`sasambig`, owner's decision). Neither is in this package.


## 12. Along-track ambiguity suppression (`sonar-v6rn`): the grating-lobe copies, weighted out in the processing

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
## 13. Sourced hull roughness, and five target-strength documents (sonar-h5es)

Sources (owner's copies of 2026-12-09, reading notes in `docs/references/`): Schultz (2007), hull coating and fouling
roughness (`hull_roughness_schultz_2007.md`); Kargl (2015), SERDP MR-2231 final report, Distribution A
(`munitions_scattering_serdp_mr2231_kargl_2015.md`); Urick and Pryce (1956), AD105842, declassified and approved for
public release in 1998 (`sonar_parameters_urick_pryce_1956.md`); Kim, Na, Choi and Lim (2010), ICA 2010
(`cylinder_array_scattering_kim_2010.md`); Blondel (2009), the cover only (`sidescan_handbook_blondel_2009_cover.md`).
None of the five is the distribution-limited report named in `docs/REFERENCES.md`. Every comparison number below is
`ours`.

What does not work or is not sourced, worst first:

1. **A sourced roughness does not bring the hulls to Urick's ship value, at any band, by itself.** Urick's ships were
   measured at 20 to 30 kHz. There our smooth hulls at exact horizontal beam aspect are +12.6 to +21.7 dB above
   +24.2 dB re 1 m (18 m, 22 m and 14 m hulls; incoherent mean over +-5 degrees +2.6 to +11.3 dB), and no Schultz
   condition changes that by more than 2.4 dB (heavy calcareous fouling) at 25 kHz: the residual is the flat-sided
   procedural hull, not roughness. At the scenes' own bands the coherent loss grows as f^2 sigma^2, so the condition
   that comes nearest Urick changes with the band: medium calcareous fouling gives +5.6 dB (330 kHz FLS hull), +6.2
   (330 kHz SAS hull) and -4.8 dB (400 kHz), but +30.1 dB at 120 kHz and -52 to -57 dB at 600 and 750 kHz. No single
   condition fits all bands (the table below).
2. **The roughness does not reach the in-scene hull level as built.** It acts on the single-bounce physical-optics
   facets only; the shipped hulls' in-scene echo is carried by their two-bounce SBR returns (deck and deckhouse
   corners), which the factor does not touch (section 7, item 4). As built, the strongest condition moves the in-scene
   level by -0.1 to -0.2 dB on the wrecks and -1.1 dB on the harbour hull, and the image-peak proxy not at all. The
   column "SBR rough" estimates what a per-bounce roughness would do; it is not implemented.
3. **No rms height has a source.** Schultz gives the average hull roughness Rt50 (maximum peak-to-trough height over
   50 mm; for fouling the likely maximum) and the hydrodynamic equivalent sand roughness ks, and no relation to an rms.
   The factor `roughness_rt50_to_rms` = 0.354 (a sinusoid) is `ours, unconfirmed`; its bracket 0.20 to 0.5 scales
   every loss in dB by 0.32 to 2.0. The ships of the paper are in service: a wreck after years on the bed is beyond
   its table.
4. **No diffuse strength anywhere.** None of the five documents gives a diffuse, Lambert or per-area strength of a
   man-made surface, or data from which one follows with stated assumptions (SERDP levels exist only as colour scales
   and an uncalibrated image; Kim et al. are 5 mm rods at ka 0.6-2.7; Urick and Pryce are qualitative). The diffuse
   placeholders (-20 / -20 / -25 dB) stay `ours, unconfirmed`. Once fouling removes the glints (medium or heavy
   calcareous, with roughness on every bounce), the hull's in-scene level is the diffuse layer's alone (-2.8 to
   -5.6 dB here), so that placeholder would set it.
5. **The image peak is a proxy.** "Peak" below is the strongest 10 cm ground cell of the hull's footprint, incoherent
   energy at the track's middle position, in dB above the bare seabed's mean cell; a focused SAS or FLS image peak is
   owed to a GPU render of scene copies carrying `roughness:` on the hull (not run; no shipped scene changes; measured
   since in section 13.2, D-417).

What was built (opt-in; no shipped scene, material or default changes):

- `roughness_conditions` in `configs/materials/mesh_materials.yaml`: Schultz (2007) Table I (p. 336, `confirmed`) as
  printed, seven conditions with NSTM rating, ks (um) and Rt50 (um); `roughness_rt50_to_rms: 0.354` (`ours`).
- `roughness: <condition>` on a `type: mesh` item or a material (`python/gpusonar/sim/mesh_targets.py`
  `hull_roughness_rms`, `mesh_roughness`): rms = Rt50 x 1e-6 x factor; the item's own value wins over its
  material's; `roughness` and `roughness_rms_m` together are an error. Key registered in
  `python/gpusonar/config_keys.py`; `docs/CONFIGURATION.md`.
- Tests (`tests/python/test_mesh_quality.py`): the table equals Table I; every name sets the model's rms (item,
  material, precedence, errors) and reaches the `MeshShape` a scene item builds, whose normal-incidence return falls
  by exp(-2 (k sigma)^2); no shipped scene or material sets a roughness.

Coated and slimed hulls keep their glints: at normal incidence the loss is under 0.5 dB for an as-applied antifouling
coating and under 2.2 dB for heavy slime below 750 kHz (7.7 dB at 750 kHz); small calcareous fouling 0.55 to 21 dB from
120 to 750 kHz; medium and heavy calcareous fouling remove the coherent return at 330 kHz and above
(`hull_roughness_schultz_2007.md` section 1.1).

**For the owner: before -> after of a sourced roughness as the DEFAULT on the shipped hulls** (`ours`; one CPU core;
each hull item alone, monostatic, 9 positions on the scene's own track as in section 7; rms in um at factor 0.354).
Level: mean over positions of the incoherent echo energy, path loss removed, dB re 1 m^2, as built (roughness on the
PO facets) and, in brackets, the change from today. SBR rough: the same if each bounce of a 90-degree corner took the
roughness factor (estimate, `ours`: for a 90-degree corner the two bounces' C^2 sum to that of a normal-incidence glint,
so the SBR energy takes the normal-incidence loss; not implemented). Spread: the level's standard deviation over the
track, as built / SBR rough. Peak: proxy as above, as built / SBR rough. Beam: horizontal beam aspect, far field, PO
only (as section 9), exact / mean over +-5 degrees, dB re 1 m; and exact beam minus Urick's +24.2 dB re 1 m. Scenes
ordered by the largest SBR-rough change, worst first. Body (section 7) moves by at most 0.002 in every row: the diffuse
layer alone keeps 49 to 90 % of the hull cells above the seabed.

| scene | condition (rms um) | level, as built | level, SBR rough | spread | peak | beam exact / +-5 | beam - Urick |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fls_330k_mesh_shipwreck` 330 kHz | smooth (today) (0) | 18.1 (+0.0) | 18.1 (+0.0) | 2.8 / 2.8 | 77.8 / 77.8 | 67.2 / 56.8 | +43.0 |
|  | AF coating (53) | 18.1 (+0.0) | 18.0 (-0.1) | 2.8 / 2.8 | 77.8 / 77.7 | 67.1 / 56.7 | +42.9 |
|  | heavy slime (212) | 18.1 (-0.0) | 16.6 (-1.5) | 2.8 / 2.8 | 77.8 / 76.3 | 65.7 / 55.3 | +41.5 |
|  | small calcareous (354) | 18.0 (-0.0) | 14.0 (-4.1) | 2.8 / 2.8 | 77.8 / 73.7 | 63.1 / 52.6 | +38.9 |
|  | medium calcareous (1062) | 18.0 (-0.1) | -2.8 (-20.9) | 2.8 / 0.1 | 77.8 / 40.7 | 29.8 / 19.4 | +5.6 |
|  | heavy calcareous (3540) | 18.0 (-0.1) | -2.9 (-21.0) | 2.8 / 0.1 | 77.8 / 33.9 | -49.8 / -39.9 | -74.0 |
| `fls_400k_mesh_shipwreck` 400 kHz | smooth (today) (0) | 16.5 (+0.0) | 16.5 (+0.0) | 4.0 / 4.0 | 70.4 / 70.4 | 74.4 / 64.0 | +50.2 |
|  | AF coating (53) | 16.5 (+0.0) | 16.3 (-0.1) | 4.0 / 4.0 | 70.4 / 70.3 | 74.3 / 63.9 | +50.1 |
|  | heavy slime (212) | 16.5 (-0.0) | 14.3 (-2.2) | 4.0 / 3.9 | 70.4 / 68.2 | 72.2 / 61.8 | +48.0 |
|  | small calcareous (354) | 16.4 (-0.0) | 10.6 (-5.9) | 4.0 / 3.8 | 70.4 / 64.3 | 68.3 / 57.9 | +44.1 |
|  | medium calcareous (1062) | 16.4 (-0.0) | -3.0 (-19.5) | 4.0 / 0.2 | 70.4 / 33.9 | 19.4 / 9.0 | -4.8 |
|  | heavy calcareous (3540) | 16.4 (-0.0) | -3.0 (-19.5) | 4.0 / 0.2 | 70.4 / 33.9 | -47.6 / -40.9 | -71.8 |
| `fls_120k_mesh_shipwreck` 120 kHz | smooth (today) (0) | 15.4 (+0.0) | 15.4 (+0.0) | 1.0 / 1.0 | 72.5 / 72.5 | 59.2 / 48.8 | +35.0 |
|  | AF coating (53) | 15.4 (+0.0) | 15.4 (-0.0) | 1.0 / 1.0 | 72.5 / 72.5 | 59.2 / 48.8 | +35.0 |
|  | heavy slime (212) | 15.4 (+0.0) | 15.3 (-0.2) | 1.0 / 1.0 | 72.5 / 72.3 | 59.0 / 48.6 | +34.8 |
|  | small calcareous (354) | 15.4 (-0.0) | 14.9 (-0.5) | 1.0 / 1.0 | 72.5 / 72.0 | 58.7 / 48.3 | +34.5 |
|  | medium calcareous (1062) | 15.4 (-0.1) | 10.7 (-4.8) | 1.0 / 0.9 | 72.5 / 67.6 | 54.3 / 43.9 | +30.1 |
|  | heavy calcareous (3540) | 15.3 (-0.1) | -2.8 (-18.3) | 1.0 / 0.1 | 72.5 / 34.5 | 4.1 / -6.3 | -20.1 |
| `fls_750k_mesh_harbour_hull` 750 kHz | smooth (today) (0) | 3.4 (+0.0) | 3.4 (+0.0) | 5.2 / 5.2 | 70.1 / 70.1 | 75.0 / 64.6 | +50.8 |
|  | AF coating (53) | 3.4 (-0.1) | 3.1 (-0.4) | 5.3 / 5.1 | 70.1 / 69.7 | 74.5 / 64.1 | +50.3 |
|  | heavy slime (212) | 2.6 (-0.9) | -1.5 (-5.0) | 5.9 / 3.2 | 70.1 / 62.4 | 67.3 / 56.9 | +43.1 |
|  | small calcareous (354) | 2.3 (-1.1) | -5.2 (-8.6) | 6.1 / 0.5 | 70.1 / 48.7 | 53.5 / 43.1 | +29.3 |
|  | medium calcareous (1062) | 2.3 (-1.1) | -5.6 (-9.1) | 6.1 / 0.2 | 70.1 / 35.1 | -32.6 / -33.5 | -56.8 |
|  | heavy calcareous (3540) | 2.3 (-1.1) | -5.6 (-9.1) | 6.1 / 0.2 | 70.1 / 35.1 | -44.0 / -44.8 | -68.2 |
| `sas_uhf_mesh_shipwreck` 600 kHz | smooth (today) (0) | 3.0 (+0.0) | 3.0 (+0.0) | 9.8 / 9.8 | 69.9 / 69.9 | 62.5 / 52.1 | +38.3 |
|  | AF coating (53) | 3.0 (+0.0) | 2.9 (-0.1) | 9.8 / 9.7 | 69.9 / 69.6 | 62.2 / 51.8 | +38.0 |
|  | heavy slime (212) | 3.0 (-0.1) | 1.5 (-1.5) | 9.8 / 7.9 | 69.9 / 64.9 | 57.5 / 47.1 | +33.3 |
|  | small calcareous (354) | 2.9 (-0.1) | -0.6 (-3.7) | 9.8 / 4.5 | 69.9 / 56.1 | 48.7 / 38.3 | +24.5 |
|  | medium calcareous (1062) | 2.9 (-0.1) | -3.1 (-6.1) | 9.8 / 0.2 | 69.9 / 27.5 | -27.6 / -34.3 | -51.8 |
|  | heavy calcareous (3540) | 2.9 (-0.1) | -3.1 (-6.1) | 9.8 / 0.2 | 69.9 / 27.5 | -50.9 / -40.0 | -75.1 |
| `sas_minsas_mesh_shipwreck` 330 kHz | smooth (today) (0) | 2.8 (+0.0) | 2.8 (+0.0) | 8.8 / 8.8 | 65.8 / 65.8 | 67.8 / 57.4 | +43.6 |
|  | AF coating (53) | 2.8 (+0.0) | 2.7 (-0.0) | 8.8 / 8.8 | 65.8 / 65.7 | 67.7 / 57.3 | +43.5 |
|  | heavy slime (212) | 2.7 (-0.0) | 2.2 (-0.5) | 8.9 / 8.3 | 65.8 / 64.3 | 66.3 / 55.9 | +42.1 |
|  | small calcareous (354) | 2.6 (-0.1) | 1.4 (-1.4) | 8.9 / 7.4 | 65.8 / 61.7 | 63.6 / 53.2 | +39.4 |
|  | medium calcareous (1062) | 2.5 (-0.2) | -3.0 (-5.8) | 9.0 / 0.3 | 65.8 / 30.7 | 30.4 / 19.9 | +6.2 |
|  | heavy calcareous (3540) | 2.5 (-0.2) | -3.1 (-5.8) | 9.0 / 0.2 | 65.8 / 27.7 | -38.5 / -41.4 | -62.7 |

At 25 kHz (Urick's band; PO, far field, exact beam / mean over +-5 degrees, dB re 1 m): 18 m FLS hull 36.8 / 26.8
smooth, 34.4 / 24.4 heavy calcareous; 22 m SAS hull 45.9 / 35.5 and 43.5 / 33.2; 14 m harbour hull 40.8 / 30.5 and
38.4 / 28.2; every other condition within 0.2 dB of smooth.

Read plainly (ours): a default `roughness` on the hulls, as built, would move no shipped in-scene result by more than
1.1 dB (the harbour hull) and leave the image-peak proxy unchanged; it would change only horizontal-aspect cases,
which no shipped scene has. To matter in-scene it needs roughness on the SBR bounces as well, and then for medium or
heavy calcareous fouling the hull becomes its unsourced diffuse layer (-3 to -6 dB; spread over the track 1 to 10 dB
-> 0.1 to 0.3 dB; peak proxy down 35 to 44 dB with heavy calcareous fouling). No default is proposed by this package; the owner chooses.

Other comparisons (`ours`): SERDP MR-2231 Fig. 6, the proud solid 2:1 aluminium cylinder (61 cm x 30.5 cm) at 1-30
kHz, lies at about -10 to +5 dB (read from figure) between our rigid mesh's free-field broadside value (-10.6 dB at
5 kHz to -2.6 dB at 30 kHz, equal to Urick's a L^2 / 2 lambda within 0.3 dB) and that plus 12 dB (four bottom paths in
phase); Kim et al.'s nine 5 mm rods (-23 to -10 dB at ka 0.6-2.7) are outside physical optics. Urick and Pryce (1956)
report submarine beam-aspect values of 12 to 37 dB re 1 yd and no surface-ship data since the war, consistent with
Urick's "highly uncertain". No document disagrees with Urick's tables in the repository.

### 13.1 Per-bounce roughness, measured (`roughness_bounces: all`, sonar-h5es; the owner's "build both as opt-in", 2026-12-09)

Built: `roughness_bounces` on a mesh item or material, `first` (default: the single-bounce PO facets only, today's
result to the bit) or `all` (also every bounce of every SBR ray tube). Each bounce b takes the single-bounce factor at
its own geometry, exp(-(k sigma n_b.(k_out,b - k_in,b))^2 / 2), the last bounce's out direction being the receiver's;
at a specular bounce that is exp(-2 (k sigma cos theta_b)^2). The per-bounce form is the single-bounce form the code
already used (Jafari et al. 2005 eq. 2, `confirmed`); multiplying the bounces' factors is `ours`. In the NumPy engine
(`_sbr_evaluate`), the C++ host kernel (`MeshBvh::sbr_evaluate`, `rough_sigma`) and the CUDA kernel (`SbrKernel`),
binding argument `roughness_rms_m` of `sim_mesh_sbr_evaluate`. Tests: `tests/python/test_mesh_roughness_bounces.py`
(default and `first` bit for bit; a dihedral's tubes lose exp(-2 (k sigma)^2 cos^2 elevation) and a trihedral's
three-bounce tubes exp(-2 (k sigma)^2), each the product of the bounces' own factors; NumPy and C++ equal to 1e-12);
the CUDA kernel against the host in `tests/python/test_mesh_cuda.py` (device-gated, not run here).

What got worse or is not done, first:

- **With heavy calcareous fouling (and medium at 330 kHz and above) the hull IS the unsourced diffuse layer.**
  Measured in-scene, 97 to 100 % of the hull's energy then comes from the -20 dB placeholder; the level drops 6 to
  21 dB and its spread over the track collapses to 0.1-0.3 dB. At 120 kHz medium fouling leaves SBR carrying 93 %
  (-4.8 dB). Any default built on these rows is a default on the placeholder.
- **At Urick's band nothing changes.** At 25 kHz the beam-aspect excess stays +10.2 to +21.7 dB for every condition:
  the flat-sided procedural hull, not roughness, sets it.
- **No single condition fits Urick across bands** at the scenes' own frequency (medium calcareous: +5.6 / +6.2 dB at
  330 kHz, -4.8 at 400, +30.1 at 120, -52 to -57 at 600-750 kHz).
- **The image part is not measured here**: the formed-image object level over the bed needs the GPU (job line below;
  measured in section 13.2, D-417).
- Light slime (Schultz "deteriorated coating or light slime", 106 um rms) moves every scene by 0.0 to -1.4 dB.

Measured (`ours`; one CPU core; each hull item alone, monostatic, 9 positions on the scene's own track as in section
7; rms in um at factor 0.354; roughness on every bounce). Level: mean over positions of the incoherent echo energy,
path loss removed, dB re 1 m^2 (change from today). Carried by: share of the energy summed over the 9 positions (PO
single-bounce facets, SBR multi-bounce tubes, diffuse layer; edge diffraction is off in all six scenes, so it carries
nothing). Beam: exact horizontal beam aspect, far field, coherent, the item's own `sbr_bounces`, dB re 1 m, total
(PO and SBR parts) / minus Urick's +24.2 dB re 1 m, at the scene's band and at 25 kHz. Worst first by level change.

| scene | condition (rms um) | in-scene level | spread | carried by | beam at band / - Urick | beam at 25 kHz / - Urick |
| --- | --- | --- | --- | --- | --- | --- |
| `fls_330k_mesh_shipwreck` 330 kHz | smooth (today) (0) | 18.1 (+0.0) | 2.8 | SBR 98 %, PO 1 %, diffuse 1 % | 67.2 (PO 67.2, SBR -5.9) / +43.0 | 36.8 (SBR -27.0) / +12.6 |
|  | light slime (106) | 17.7 (-0.4) | 2.8 | SBR 98 %, PO 1 %, diffuse 1 % | 66.8 (PO 66.8, SBR -6.3) / +42.6 | 36.8 (SBR -27.0) / +12.6 |
|  | medium calcareous (1062) | -2.8 (-20.9) | 0.1 | diffuse 97 %, SBR 3 % | 29.8 (PO 29.8, SBR -43.0) / +5.6 | 36.6 (SBR -27.2) / +12.4 |
|  | heavy calcareous (3540) | -2.9 (-21.0) | 0.1 | diffuse 100 % | -49.8 (PO -49.8, SBR below -99) / -74.0 | 34.4 (SBR -29.4) / +10.2 |
| `fls_400k_mesh_shipwreck` 400 kHz | smooth (today) (0) | 16.5 (+0.0) | 4.0 | SBR 99 %, diffuse 1 %, PO 1 % | 74.4 (PO 74.4, SBR -4.8) / +50.2 | 36.8 (SBR -27.0) / +12.6 |
|  | light slime (106) | 15.9 (-0.5) | 4.0 | SBR 99 %, diffuse 1 %, PO 1 % | 73.9 (PO 73.9, SBR -5.4) / +49.7 | 36.8 (SBR -27.0) / +12.6 |
|  | medium calcareous (1062) | -3.0 (-19.5) | 0.2 | diffuse 100 % | 19.4 (PO 19.4, SBR -59.3) / -4.8 | 36.6 (SBR -27.2) / +12.4 |
|  | heavy calcareous (3540) | -3.0 (-19.5) | 0.2 | diffuse 100 % | -47.6 (PO -47.6, SBR below -99) / -71.8 | 34.4 (SBR -29.4) / +10.2 |
| `fls_120k_mesh_shipwreck` 120 kHz | smooth (today) (0) | 15.4 (+0.0) | 1.0 | SBR 96 %, PO 3 %, diffuse 2 % | 59.2 (PO 59.2, SBR -9.4) / +35.0 | 36.8 (SBR -22.7) / +12.6 |
|  | light slime (106) | 15.4 (-0.0) | 1.0 | SBR 96 %, PO 3 %, diffuse 2 % | 59.2 (PO 59.2, SBR -9.5) / +35.0 | 36.8 (SBR -22.7) / +12.6 |
|  | medium calcareous (1062) | 10.7 (-4.8) | 0.9 | SBR 93 %, diffuse 4 %, PO 3 % | 54.3 (PO 54.3, SBR -14.3) / +30.1 | 36.6 (SBR -22.9) / +12.4 |
|  | heavy calcareous (3540) | -2.8 (-18.3) | 0.1 | diffuse 100 % | 4.1 (PO 4.1, SBR -63.9) / -20.1 | 34.4 (SBR -25.1) / +10.2 |
| `fls_750k_mesh_harbour_hull` 750 kHz | smooth (today) (0) | 3.4 (+0.0) | 5.2 | SBR 86 %, PO 7 %, diffuse 6 % | 75.0 (PO 75.0, SBR -5.2) / +50.8 | 40.8 (SBR -31.4) / +16.6 |
|  | light slime (106) | 2.0 (-1.4) | 4.8 | SBR 83 %, diffuse 10 %, PO 7 % | 73.1 (PO 73.1, SBR -7.1) / +48.9 | 40.8 (SBR -31.4) / +16.6 |
|  | medium calcareous (1062) | -5.6 (-9.1) | 0.2 | diffuse 100 % | -32.6 (PO -32.6, SBR below -99) / -56.8 | 40.6 (SBR -31.7) / +16.4 |
|  | heavy calcareous (3540) | -5.6 (-9.1) | 0.2 | diffuse 100 % | -44.0 (PO -44.0, SBR below -99) / -68.2 | 38.4 (SBR -33.8) / +14.2 |
| `sas_uhf_mesh_shipwreck` 600 kHz | smooth (today) (0) | 3.0 (+0.0) | 9.8 | SBR 98 %, diffuse 2 % | 62.5 (PO 62.5, SBR 1.9) / +38.3 | 45.9 (SBR -22.9) / +21.7 |
|  | light slime (106) | 2.6 (-0.4) | 9.3 | SBR 98 %, diffuse 2 % | 61.3 (PO 61.3, SBR 0.7) / +37.1 | 45.9 (SBR -22.9) / +21.7 |
|  | medium calcareous (1062) | -3.1 (-6.1) | 0.2 | diffuse 100 % | -27.6 (PO -27.6, SBR below -99) / -51.8 | 45.7 (SBR -23.1) / +21.5 |
|  | heavy calcareous (3540) | -3.1 (-6.1) | 0.2 | diffuse 100 % | -50.9 (PO -50.9, SBR below -99) / -75.1 | 43.5 (SBR -25.2) / +19.3 |
| `sas_minsas_mesh_shipwreck` 330 kHz | smooth (today) (0) | 2.8 (+0.0) | 8.8 | SBR 97 %, diffuse 3 % | 67.8 (PO 67.8, SBR -1.3) / +43.6 | 45.9 (SBR -22.7) / +21.7 |
|  | light slime (106) | 2.6 (-0.1) | 8.7 | SBR 97 %, diffuse 3 % | 67.4 (PO 67.4, SBR -1.6) / +43.2 | 45.9 (SBR -22.7) / +21.7 |
|  | medium calcareous (1062) | -3.0 (-5.8) | 0.3 | diffuse 99 %, SBR 1 % | 30.4 (PO 30.4, SBR -38.4) / +6.2 | 45.7 (SBR -22.9) / +21.5 |
|  | heavy calcareous (3540) | -3.1 (-5.8) | 0.2 | diffuse 100 % | -38.5 (PO -38.5, SBR below -99) / -62.7 | 43.5 (SBR -25.1) / +19.3 |

The measured medium and heavy rows equal section 12's 90-degree-corner estimate to 0.1 dB: the hulls' SBR returns are
two-bounce corners close to 90 degrees.

**GPU job (the formed-image object level over the bed; run, section 13.2).** `tools/mesh_scenarios_showcase.py` now takes
`--hull-roughness CONDITION --roughness-bounces all` (opt-in, scene copies in memory; nothing shipped changes); its
JSON gives `wreck_peak_db` / `wreck_p995_db` (SAS, over the sunlit seabed's mean) and `peak_db_mid` / `peak_db_close`
(FLS, over the sunlit seabed's median). Run four times on the device, once without the two flags and once with each of
`deteriorated_coating_or_light_slime`, `medium_calcareous_fouling`, `heavy_calcareous_fouling`:
`python3 tools/mesh_scenarios_showcase.py --backend cuda --only sas_minsas_mesh_shipwreck,sas_uhf_mesh_shipwreck,fls_120k_mesh_shipwreck,fls_330k_mesh_shipwreck,fls_400k_mesh_shipwreck,fls_750k_mesh_harbour_hull --hull-roughness <condition> --roughness-bounces all --out-dir /work/hullrough/<condition> --json /work/hullrough/<condition>.json`.

### 13.2 The formed-image object level, measured on the GPU (D-417)

Run (`ours`): the four commands above, one HF L4 job (`l4x1`) per condition at commit `09b3a883`, each after
`tests/python/test_mesh_roughness_bounces.py` passed in the same job (`bash tools/gpu_job.sh`, Bellhop off). A first
single job running all four in turn (`6b19f6c927757469b970f8a1`) hit the 3 h limit on the third condition and gave
nothing; the four split jobs took 1 h 10 to 1 h 11 min each. Jobs: smooth (today) `6b1b3ae27e960a4a633550a7`, light
slime `6b1b3ae31d2c2e31c0b348ac`, medium calcareous `6b1b3ae41d2c2e31c0b348b3`, heavy calcareous
`6b1b3ae57e960a4a633550b5`. JSONs and figures: dataset `hullrough-w11/<condition>/`.

What got worse or is unexplained, first:

- **Medium and heavy fouling take 18 to 41 dB off the formed-image hull peak in 14 of 20 peak cells**; the worst is
  the 330 kHz FLS close cell, 76.8 -> 36.1 dB (-40.8). The six smaller drops: 120 kHz at medium fouling (-5.0 dB mid
  and close), the 750 kHz close cell (-4.2 dB) and the 400 kHz mid cell (-7.4 dB), the last two at both medium and
  heavy. Inferred, not measured in the image: with the glints gone the level left is set by the unsourced -20 dB
  diffuse placeholder (section 13.1, first bullet), so these rows are numbers on the placeholder.
- **Medium and heavy give the same image to 0.01 dB in 7 of the 12 level cells** (both `sas_uhf` levels, the
  330 kHz FLS mid cell and all four 400 kHz and 750 kHz FLS cells): the glints are already gone at medium fouling there, matching
  section 13.1's "diffuse 100 %" rows.
- **The 400 kHz FLS chain confirms more tracks, not fewer, as the hull loses 20 dB** (91 -> 97 / 101 / 98 confirmed
  tracks; last-ping detections 71 -> 74 / 83 / 84). Not traced; one run each, no seeds varied.
- The 120 kHz FLS loses 2 of 10 confirmed tracks at medium and heavy fouling; 750 kHz 2 to 4 of 32.
- Light slime moves every peak by -0.05 to -1.94 dB (worst `fls_750k_mesh_harbour_hull` mid, 74.67 -> 72.73 dB).
- The SAS shadow median (the shadow's level over the bed) moves by at most 0.02 dB in any condition: the bed and
  the shadow are not the hull, so roughness leaves them alone, as expected.
- Simulation time does not change with the condition (within 0.4 % on SAS, 2.7 % on FLS); `sas_uhf_mesh_shipwreck`
  alone takes 3326 to 3339 s a run on the L4.

Measured (`ours`, CUDA, `quick: false`). SAS: `wreck_peak_db` / `wreck_p995_db`, dB over the sunlit seabed's mean;
FLS: `peak_db_mid` / `peak_db_close`, dB over the sunlit seabed's median, then confirmed tracks / last-ping detections.
Change from smooth in brackets. Worst first by the largest heavy-fouling drop.

| scene | metric | smooth (today) `6b1b3ae2` | light slime `6b1b3ae3` | medium calcareous `6b1b3ae4` | heavy calcareous `6b1b3ae5` |
| --- | --- | --- | --- | --- | --- |
| `fls_330k_mesh_shipwreck` | peak close | 76.82 | 76.45 (-0.37) | 36.70 (-40.12) | 36.06 (-40.76) |
|  | peak mid | 69.63 | 69.25 (-0.38) | 51.64 (-17.99) | 51.64 (-17.99) |
|  | tracks / detections | 9 / 6 | 8 / 6 | 9 / 7 | 9 / 7 |
| `sas_uhf_mesh_shipwreck` | wreck peak | 73.25 | 71.99 (-1.26) | 36.49 (-36.76) | 36.49 (-36.76) |
|  | wreck p99.5 | 27.98 | 27.63 (-0.35) | 25.16 (-2.82) | 25.16 (-2.82) |
| `sas_minsas_mesh_shipwreck` | wreck peak | 67.39 | 67.01 (-0.38) | 35.01 (-32.38) | 32.71 (-34.68) |
|  | wreck p99.5 | 26.32 | 26.09 (-0.23) | 22.36 (-3.96) | 22.23 (-4.09) |
| `fls_120k_mesh_shipwreck` | peak mid | 69.48 | 69.43 (-0.05) | 64.48 (-5.00) | 35.78 (-33.70) |
|  | peak close | 71.24 | 71.19 (-0.05) | 66.28 (-4.96) | 38.02 (-33.22) |
|  | tracks / detections | 10 / 14 | 10 / 13 | 8 / 16 | 8 / 8 |
| `fls_750k_mesh_harbour_hull` | peak mid | 74.67 | 72.73 (-1.94) | 51.24 (-23.43) | 51.24 (-23.43) |
|  | peak close | 57.26 | 55.37 (-1.89) | 53.10 (-4.16) | 53.10 (-4.16) |
|  | tracks / detections | 32 / 25 | 30 / 25 | 28 / 26 | 28 / 26 |
| `fls_400k_mesh_shipwreck` | peak close | 83.27 | 82.71 (-0.56) | 62.95 (-20.32) | 62.95 (-20.32) |
|  | peak mid | 74.40 | 73.84 (-0.56) | 67.01 (-7.39) | 67.01 (-7.39) |
|  | tracks / detections | 91 / 71 | 97 / 74 | 101 / 83 | 98 / 84 |

The image follows section 13.1's in-scene ranking (120 kHz keeps its glints at medium fouling, the others do not).
Most peak drops are larger than the in-scene level drops of section 13.1 (-4.8 to -21.0 dB); a likely reason (`ours`,
not tested) is that a peak is set by the strongest glint, which roughness removes first, while the in-scene level is
an energy mean. No default moved; nothing shipped changed.

## 14. Receiver self-noise and diffuse strength against four more documents (sonar-v6ax)

Sources (owner's copies of 2026-12-09, reading notes in `docs/references/`): Butler (2018), NUWC-NPT TD 12,289,
transducers, hydrophones, preamplifiers and self-noise, approved for public release (`transducers_butler_2018.md`);
Chen et al. (2019), MATEC Web of Conferences 283, 05004, hydrophone-plus-preamplifier self-noise, CC BY
(`hydrophone_self_noise_chen_2019.md`); Olson, Lyons and Saebo (2016), arXiv:1601.06078, rock outcrop scattering at
100 kHz (`rock_outcrop_scattering_olson_2016.md`); Haghighat et al. (2016), forward-scan image segmentation
(`fls_image_segmentation_haghighat_2016.md`). Urick and Pryce (1956) came again, byte-identical; its noise passage was
added to `sonar_parameters_urick_pryce_1956.md` (qualitative, nothing for these questions). None is the
distribution-limited report named in `docs/REFERENCES.md` (Olson et al. cite it; it was not opened). Every comparison
number below is `ours`. No value, default, scene or code moved.

What the sources do not support, worst first:

1. **The self-noise figure's frequency shape is not the sources'.** The tree adds thermal x (F/eta - 1), +12.8 dB over
   Mellen's floor at every band, so it rises 20 dB a decade. Butler (p. 25) and Chen et al. (Eq. (2)) refer a
   hydrophone's and preamplifier's noise to the water through the sensitivity: below resonance, with a flat
   sensitivity and a preamplifier voltage noise flat above a few kHz (Butler Fig. 33, Chen Figs. 5-6), the equivalent
   noise pressure is FLAT. Neither source has data above about 200 kHz (Butler's smallest sphere) or 100 kHz (Chen,
   and Butler's self-noise curve), and neither prints a receive efficiency, so neither can set F/eta for our bands.
2. **With our own design sensitivity the sources put self-noise far under the tree's above 120 kHz.** Butler's formula
   with `receive.sensitivity_db: -190.0` (ours, design) and his "typical" 20 nV/sqrt(Hz) preamplifier gives 36 dB re
   1 uPa^2/Hz; 7 nV/sqrt(Hz) (his H56 above 10 kHz, read from figure) 27 dB; 2 nV/sqrt(Hz) ("as low as") 16 dB; an
   insensitive element (F42C on 30 m of cable, -206 dB, p. 23) with 20 nV 52 dB. Self-noise over thermal, against the
   tree's +12.8 dB:

   | band | thermal (dB re 1 uPa^2/Hz) | 2 nV, -190 dB | 20 nV, -190 dB | 20 nV, -206 dB | tree (F 3 dB, eta 0.1) | tree minus the 20 nV, -190 dB case |
   | --- | --- | --- | --- | --- | --- | --- |
   | 120 kHz (`fls_120k`) | 26.6 | -10.6 | +9.4 | +25.4 | +12.8 | +3.4 |
   | 170 kHz (`fls_170k`) | 29.6 | -13.6 | +6.4 | +22.4 | +12.8 | +6.4 |
   | 300 kHz (`fls_300k`) | 34.5 | -18.5 | +1.5 | +17.5 | +12.8 | +11.3 |
   | 330 kHz (`fls_330k`, `sas_minsas120`) | 35.4 | -19.4 | +0.6 | +16.6 | +12.8 | +12.2 |
   | 400 kHz (`fls_400k`) | 37.0 | -21.0 | -1.0 | +15.0 | +12.8 | +13.8 |
   | 600 kHz (`sas_uhf_600k`) | 40.6 | -24.6 | -4.6 | +11.4 | +12.8 | +17.4 |
   | 750 kHz (`fls_750k`) | 42.5 | -26.5 | -6.5 | +9.5 | +12.8 | +19.3 |
   | 2.72 MHz (`sas_rail`) | 53.7 | -37.7 | -17.7 | -1.7 | +12.8 | +30.5 |

   Verdict per band (ours): 13 dB is **not supported and too high** for a -190 dB element with any preamplifier the
   sources name: by 3 dB at 120 kHz, 6 at 170, 11-14 at 300-400, 17-19 at 600-750 kHz and 30 dB on the rail (20 nV
   case; 23 to 50 dB with 2 nV). It would be **too low** at 120 to 600 kHz only for an element 16 dB less sensitive
   than our design (-206 dB). The sources cannot fix which: our element sensitivity, capacitance and preamplifier are
   design values or unknown (`docs/handoff/HARDWARE.md` item 8). The hydrophone's own dielectric-loss noise (Butler
   p. 24, tan delta 0.006-0.01, 100 pF to 1 nF) is 14 dB or more under the thermal floor at every band: negligible.
   Near resonance Butler's H56 reaches the thermal floor (F/eta about 0.3 dB near 65 kHz, 3.8 dB at 30 kHz, 13 dB at
   10 kHz, from Fig. 34): the 13 dB of the sonar files is what that hydrophone shows a decade below its resonance.
3. **No diffuse strength of a man-made surface, again.** Olson et al. measured rock: glacially abraded (smooth, rms
   2.0-2.1 mm at the 1 m scale, 13.1 mm at 2 m, slope 0.32-0.37; spectrum phi_2 4.847e-8, gamma_2 2.73) at -33 to -26
   dB at 20 degrees, not Lambertian, agreeing with the small-slope model; glacially plucked (rms 45.6 mm, slope 5.2;
   phi_2 6.083e-3, gamma_2 4.36) at -30 to -20 dB at 20 degrees, Lambert fits mu -19.0 / -17.4 / -13.7 / -12.3 dB, where
   perturbation theory (+8 dB) and the small-slope model (+19 dB) overpredict. All at 100 kHz, 7 to 50 degrees, with a
   model-based calibration (+2/-4 dB). The mesh layer's monostatic strength mu + 20 log10 sin(theta) is their Lambert
   law, so mu compares directly; a strength S at grazing theta is mu_eq = S - 20 log10 sin(theta) (+9.3 dB at 20 deg).
   Abraded: mu_eq -23.7 to -16.7 dB at 20 deg (read from figure: -20 to -13 at 10 deg, -25 to -19 at 30 deg); plucked
   fits -19.0 to -12.3 dB.
   Verdict: `corroded_steel` and `concrete` at -20 dB lie **inside** the rock bracket, at the rough end of the smooth
   rock and 1 to 7 dB under the rough rock's fits; `smooth_casing` at -25 dB lies **below all rock** (1.3 dB under the
   smoothest at 20 degrees, 5 to 12 dB under the plucked fits), consistent with a smoother surface but not supported by
   any measurement. The bracket holds for 7 to 50 degrees grazing at 100 kHz only. It cannot say anything about steel
   (denser and stiffer: the paper finds the level below the critical angle "more sensitive to the density contrast",
   p. 12, but no steel case), thin elastic plates, rust scale, concretion or fouling roughness, or frequency (one band;
   first-order k^(4 - gamma_2) scaling would add 6.6 dB at 330 kHz for the abraded rock but kh is then about 2.8, outside
   the regime the paper trusts).
4. **FLS image statistics and shadows: qualitative only.** Haghighat et al. print no sonar, frequency or level; they
   find lognormal speckle in DISPLAYED forward-scan images (after normalisation and two-frame log averaging), where our
   synthesis is Rayleigh/K by construction, and show surface multipath streaks inside shadows in shallow water. No
   shadow contrast or depth; nothing adopted. Their multipath statement agrees with section 8, item 2.

**For the owner: before -> after, if the self-noise were taken from these sources** (not done; the sources do not fix
the number). Proposal A: the flat form the code already has, `receive.self_noise: {level_db: 36.0}` (Butler p. 25's
20 nV/sqrt(Hz) "typical" preamplifier over our -190 dB design sensitivity) on the calibrated sonars (`fls_120k`,
`fls_170k`, `fls_330k`, `fls_330k_3d`, `fls_400k`, `sas_minsas120`, `sas_uhf_600k`), and the same 36 dB with their
`reference_source_level_db` on the uncalibrated ones. Self-noise level and total noise (Wenz at 5 m/s plus self-noise),
dB re 1 uPa^2/Hz, ours:

| band | self-noise now -> A | total now -> A | total change |
| --- | --- | --- | --- |
| 120 kHz | 39.4 -> 36.0 | 39.7 -> 36.8 | -3.0 |
| 170 kHz | 42.4 -> 36.0 | 42.7 -> 37.0 | -5.6 |
| 200 kHz (`sas_auv`) | 43.8 -> 36.0 | 44.1 -> 37.3 | -6.8 |
| 300 kHz | 47.3 -> 36.0 | 47.6 -> 38.4 | -9.2 |
| 330 kHz | 48.2 -> 36.0 | 48.4 -> 38.7 | -9.7 |
| 400 kHz | 49.8 -> 36.0 | 50.1 -> 39.6 | -10.5 |
| 600 kHz | 53.4 -> 36.0 | 53.6 -> 41.9 | -11.7 |
| 750 kHz | 55.3 -> 36.0 | 55.5 -> 43.4 | -12.1 |
| 2.72 MHz | 66.5 -> 36.0 | 66.7 -> 53.8 | -12.9 |

Expected effect on shadows (ours, an estimate from the measured with/without numbers, assuming noise-limited shadows
before and after; not run): the shadows go back most of the way to their Wenz-only depth. MinSAS (section 11): image
noise floor -15.8 -> about -25.5 dB re the bed mean, the box shadow -15.1 -> about -21.7 dB (now sidelobe-limited again,
-24.0 dB without self-noise); `sas_auv` floor -34.5 -> about -41 dB (its shadows were sidelobe-limited and stay so);
the rail's objects over the image median back up by most of the 7.7 dB they lost. FLS darkest 2 % re the image median
(`docs/tasks/VISUAL_REVIEW.md` item 6; without self-noise -> now -> A): `fls_330k_mesh_shipwreck` -32.7 -> -20.7 ->
about -29.4; `fls_400k_mesh_shipwreck` -34.7 -> -23.1 -> about -32.2; `fls_120k_mesh_shipwreck` -38.8 -> -28.9 -> about
-30.9; `fls_750k_mesh_harbour_hull` -22.4 -> -11.4 -> about -21.5; `harbour_fls_750k` -16.3 -> -6.4 -> about -15.4. So A
would undo most of the owner's "dont keep shadows dark" at 300 kHz and above, which is the direct consequence of the
sources' lower noise for a -190 dB element: the shadows of real sonars at these bands would then be filled by
multipath, volume and reverberation rather than by the receiver (section 8, item 2). The six FLS scenes left without
self-noise (a detection got worse) would see 3 to 10 dB less noise than they were tested with; whether they could then
take it is untested. Proposal B (keep 13 dB as a deliberately pessimistic general figure, now stated as not supported
by these sources) leaves everything as it is. This package recommends B until the owner names hardware, and if a
source-shaped figure is wanted, A with the element's real sensitivity in place of -190 dB (each 1 dB less sensitive is
1 dB more noise).

**Diffuse placeholders:** no change proposed. If the owner wanted `corroded_steel` and `concrete` set to the rough rock's
middle (-16 dB, the plucked fits' centre and the `rock` seabed row's mu), the diffuse-only target strengths of section 9
would rise by 4.0 dB (hulls -1.3 to -4.7 -> +2.7 to -0.7 dB re 1 m), the fouled-hull in-scene level of section 13 (the
diffuse layer alone) -2.8 to -5.6 -> +1.2 to -1.6 dB, and the hulls' total in-scene level (section 7) by under 0.1 dB
on the three FLS wrecks (16 to 18 dB, carried by specular facets and SBR), about +1.4 dB on the SAS pair's hull (3.0
dB, about half of it diffuse by section 13) and about +2.0 dB on the harbour hull (3.4 dB, of which 1.2 dB specular)
(ours, estimate from those tables, power sums). Not proposed: rock is not steel, and -20 dB already sits
in the rock bracket. `smooth_casing` (-25 dB) has no source either way.

**Added: Blondel, *The Handbook of Sidescan Sonar* (2009), read in the relevant chapters** (owner's copy, copyrighted;
`docs/references/sidescan_handbook_blondel_2009.md`; replaces the cover-only note of section 13). What it supports and
does not, worst first (every comparison `ours`):

1. **No number for the mesh diffuse placeholders or hull roughness.** Ch. 9 (pp. 201-222) describes pipelines as of
   "high acoustic reflectivity", concrete blocks as looking "like the rocks" of Sec. 8.3, wrecks by their "reflective
   pixels" and shadows, a scour "halo" of enhanced backscatter, and fishing nets snagged on a 25-year-old wreck as
   "fuzzy, bright structures" (p. 215); none has a level, and fouling or corrosion is never quantified. The -20 / -20 /
   -25 dB values and the Schultz roughness conditions stay as they were (`ours, unconfirmed`; opt-in).
2. **No shadow depth or contrast in dB, so nothing to hold us over until the owner's real image.** The book prints only
   grey-level statistics of one TOBI image (8-bit, D = 197, C = 0.64, mean 122, median 116, s.d. 52; p. 70, Eqs.
   (4.4)-(4.5)), which cannot be turned into dB without the display mapping, and a calibrated 9 to 14.4 dB contrast of
   absorbing oil patches against sand at 455 kHz (p. 216, via secondary), which is not a shadow. For the mines it says
   only that at 500 kHz they are "detected mostly from [their] shadow" (pp. 219-220): a shadow that must be clearly
   darker than the bed, no level given. The shadows of the shipped scenes (6 to 36 dB under the scene,
   `docs/tasks/VISUAL_REVIEW.md` item 6, and section 11) are neither supported nor contradicted.
3. **Self-noise: the book cannot speak to the owner's flat 36 dB.** It defines self-noise as "the internal noise of the
   receiver and the noise of any attached amplifier electronics" and names sensitivity and source level as calibration
   quantities (pp. 20-22), and gives no level, sensitivity, noise figure or system noise for any sonar. It neither
   supports nor contradicts 36 dB re 1 uPa^2/Hz; Butler (2018) and Chen et al. (2019) above remain the only sources.
4. **Seabed backscatter rows: nothing to compare.** No table of strength against grazing angle or frequency; the only
   curve (Fig. 2.7, after Briggs et al. 2002) names no site, sediment or frequency in its caption. The Jackson-model
   rows keep their sources (`docs/references/jackson_richardson_2007/`).
5. **What it does support (qualitative).** Shadows in real images are filled by sea-surface multipath (bright lines at
   about the water depth, repeated targets: pp. 74-75, 228-231), sidelobes (p. 19), sub-surface and volume returns
   (p. 228) and noise from rain, other instruments and ships (pp. 227, 236): the same list as section 8 item 2, which
   our free-field scenes model only in part (noise, sidelobes). Absorption: the book's 0.95 dB/km at 10 kHz and 124 dB/km
   at 500 kHz "for an average depth of 100 m" (p. 12) equal the tree's Francois-Garrison at 10 C, 35 psu, 100 m, pH 8
   (0.95 and 123.7). Systems near our bands (Table 2.1, p. 33): DSL-120 at 120 kHz, Klein 3000 at 132 and 445 kHz,
   Klein 5500 at 455 kHz with 0.1 m resolution (p. 23), Imagenex 881A from 280 kHz to 1.1 MHz (p. 24); beams about 0.1
   deg horizontal and 40 to 60 deg vertical (p. 20); pulses 0.1 to 10 ms (p. 9); SAS 10 to 15 cm to 300 m (p. 26).
   Display conventions (white = strong, 8- or 16-bit, TVG/AVG, slant range to ground range, speckle as Gaussian or gamma
   local statistics; pp. 62-73) match what the gallery does; the book's images are uncalibrated relative levels and
   cannot calibrate our dB-re-seabed-mean figures.

**Proposals from the book: none.** No value it prints would move a default; the before -> after proposals above (self-noise
A/B, the diffuse -16 dB option) are unchanged by it.

## 15. Why dense SAS scenes are slow, and the opt-in convolution seabed (sonar-43ov)

Every number here is `ours` (measured in this package with `tools/sas_synth_cost.py` and the stage timers of
`python/gpusonar/sim/stage_timer.py`) unless marked. "One CPU core" is this shared 4-core machine; "A10G" is one GPU
job (an A10G box, the CUDA kernel as it was at the start of wave 10, before the `cpp` agent's restructuring).

**What is still slow or not done, first** (updated in `sonar-lnnh`, section 15.4): the convolution seabed now runs
whole on the C++ engine and on CUDA (a survey ping 0.8 s on an A10G against 14.3 s with the point bed); its record
error against the point kernel off the transmit main lobe was -19 to -25 dB with the two band knots of this section
and is -58 dB or better since `sonar-lnnh` (section 15.4); the Metal path is in source only. The point bed stays the
default and the reference; nothing shipped changed.

### 15.1 Where the time goes (the cost model)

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

### 15.2 The fast seabed: `synthesis: convolution` (opt-in)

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

### 15.3 Timing per shipped SAS scene (for the owner's choice)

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

### 15.4 The SAS default, the device kernel, the accuracy limit found and fixed, and the owner's table (`sonar-lnnh`)

Every number `ours`; A10G timings and images from the GPU job logs named (`convgpu2` at 75c1612; `convgpu4`, `convgpu5`,
`convgpu6` at 8c00499; `convgpu8` and `convgpu8base` at 2ab0546 and a4dd4b9); record errors on one core of this machine
(`tests/python/test_fast_seabed.py`).

**The known limit, first.** The convolution bed's raw element records are not the point bed's off the transmit main
lobe: with the ramp of this package they differ by -58 to -67 dB of a bed patch's own record energy there (-71 dB at
broadside); before it (4 knots, first-order ramp; what `convgpu5` imaged) by about -37 dB, and with the two knots of
section 15.2 by -19 to -25 dB. The SAS image agrees to -80 dB or better either way (below). Anyone using raw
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

**Whole records, the default against the point bed** (`tools/sas_synth_cost.py --compare`, CUDA, receiver noise off,
the scene's first pings; error energy over the point bed's record energy, per ping; `convgpu10` at 876d33c):
`sas_uhf_mesh_shipwreck` -65.6 dB; `sas_minsas_boulder_field` -70.3, -70.6; `sas_minsas_rocky_ripples` -70.3, -70.5;
`sas_minsas_mesh_shipwreck` -72.1, -70.6; `sas_minsas_survey` -73.6, -74.3; `sas_minsas_speckle` -78.8, -76.2 dB.
`minefield_sas` -67.4, -67.5; `wreck_sas` -67.1, -67.0; `rail_objects` -116.6, -116.7 dB (`convgpu14` at b62a382).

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

Every shipped SAS scene on the default, with the ramp of this package (`convgpu9` at 2ab0546; same tool, CUDA, first
leg in full but the UHF wreck's first 16 pings; complex correlation 1.0000000 and bed mean -0.000 dB on every scene;
every statistic and object level below equal on both beds to the printed digits):

| scene | difference energy | bare-bed intensity std / mean | median / mean | objects over the bed mean |
| --- | --- | --- | --- | --- |
| `sas_minsas_survey` (80 pings) | -92.4 dB | 1.916 | -5.68 dB | hull +12.02, deckhouse +5.49, mast -22.49, cable +29.02, rocks +19.74, cube +23.64 |
| `sas_minsas_boulder_field` (64) | -90.5 dB | 1.926 | -5.36 dB | boulders +23.05 |
| `sas_minsas_rocky_ripples` (64) | -87.4 dB | 2.848 | -11.78 dB | outcrop +17.79, stones +20.30, cable +22.38 |
| `wreck_sas` (80) | -83.7 dB | 1.784 | -4.15 dB | wreck +21.09 |
| `sas_uhf_mesh_shipwreck` (16 of 64) | -82.4 dB | 2.656 | -7.49 dB | hull +5.26, aft mine +23.05; the fore mine (x = 29 m) and the trihedral (x = 32.2 m) lie beyond the swath of the first 16 pings (x 2.6 to 11.3 m), zero power: printed -inf then, "not covered" now |
| `minefield_sas` (80) | -81.8 dB | 1.999 | -5.46 dB | cylinders +12.47 / +13.23, sphere +11.84, rocks +10.42 |
| `rail_objects` (151) | owed: the tool's 1 m clear distance left no bare pixels on the 0.4 m x 0.23 m floor (fixed: scaled to the bed) | | | |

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

With `synthesis.static_scatterers: convolution` as well (the default at cc5c9dc, opt-in since; `convgpu16`, later-ping median):
UHF wreck 10.7 s, MINSAS wreck 2.64 s, boulder field 1.42 s, rocky ripples 1.41 s, survey 1.30 s, minefield 0.356 s,
wreck_sas 0.345 s, speckle 0.27 s, rail 0.226 s. The digests of `seafloor_objects_fls`, `fls_120k_mesh_shipwreck` and
`flank_12km` are again identical to the base's (`convgpu16` against `convgpu8base`).

The six trains cost about 1.6x the four-train bed on the device (survey bed 0.76 -> 1.21 s). The mesh wrecks'
convolution pings are mostly not the bed: on `sas_uhf_mesh_shipwreck` 6.7 s is the point kernel for the hull's, mines'
and trihedral's own scatterers (211,362 kept paths x 96 channels x 375 pulse samples, 0.88 ns an update), 3.2 s the
mesh physical optics and 6.0 s the bed (96 elements); the mesh shadow test of the bed went 3.2 -> 0.008 s with the C++
test (`conv_seabed_mesh_hidden`; minsas wreck 1.20 -> 0.009 s).

What the convolution bed refuses when named: any tier but `free_field`; moving beds and beds with a `model`; analytic
records; arbitrary or sampled pulses; element position errors and board clock errors; steered transmit lines; coded
transmit; basin reverberation. What it does not model: the INS trajectory table, the rotation-rate lever-arm velocity,
wake curtains and cross-ping echoes for the bed (the default falls back to the point bed for these).

### 15.5 The static non-bed scatterers through the convolution synthesizer (`sonar-lnnh`; opt-in, accepted as the SAS default but held back)

The owner, 2026-12-09: "build both as opt-in, bring results back to me". `synthesis.static_scatterers: convolution`
(default `points`) sends the still, monostatic kept paths of the point list (mesh physical-optics points and diffuse
layer, Lambert boxes, spheres, cylinders, trihedral SBR points) through the seabed's convolution synthesizer
(`fast_seabed.add_static_paths`; C++ raw mode: the simulator's final amplitudes, no cull, no Lambert factor; host and
CUDA). Moving or bistatic paths stay on the point kernel (one log line naming the items); a ping the synthesizer
cannot take (any tier but `free_field`, basin reverberation, coded transmit, accelerating or pose-table targets,
analytic records, sampled pulses, steered transmit lines, element position or board clock errors) keeps every
scatterer on the point kernel (one log line). Built opt-in; the owner accepted it as the SAS default on 2026-12-09, and
it was the default at cc5c9dc, but it ships opt-in (default `points` everywhere) because
`tests/python/test_surface_frame.py::test_the_reframe_is_a_translation_of_the_record` failed with it on (GPU job
`convgpu15`): `wreck_sas` 1.5e-4 of the peak raw (1.7e-4 pulse compressed) and `rail_cylinder_glint` 8.6e-6 (1.7e-6)
against the test's 6e-7. What is known: in the seabed frame two of `wreck_sas`'s three pings sent 386 and 364 paths
to the convolution synthesizer against 840 and 827 in the surface frame; the monostatic test was exact equality of
the outbound and return points, which the pairing rounds apart differently in the two frames, so the frames split the
paths differently between the two synthesizers (each -70 dB from the other). A tolerance of 1e-7 m
(`fast_seabed.STATIC_SAME_POINT_M`) is in; that it makes the frame test pass is not yet shown.

Record error against the point kernel per item class (`tests/python/test_static_scatterers_conv.py`, the
`sas_minsas_speckle` sonar, platform moving, one CPU core): box -77.8 dB at broadside, -72.1 dB 6.2 m off broadside;
sphere -78.4 / -69.8; mesh mine (physical optics, a diffuse layer, two-bounce SBR) -74.8 / -69.5; trihedral (three
SBR bounces) -79.4 / -74.4 dB. Bounds -70 / -64 dB. The two engines' static synthesis agree to 1.6e-16 of the peak.
The SBR points are synthesised as the point kernel does (one equivalent point each, its path length), so no class is
refused for SBR; aspect-dependent amplitudes are evaluated once a ping by both paths.

Wreck timings, A10G, later-ping median (`convgpu13` at b62a382; both runs on the default convolution seabed):

| scene | static `points` (default) | static `convolution` | echo stage (point kernel + static synthesis) |
| --- | --- | --- | --- |
| `sas_uhf_mesh_shipwreck` | 16.39 s | 10.75 s | 6.66 -> 1.09 s (of it 0.60 s timed in the point-kernel call on later pings, 0.0002 s on the first; not traced) |
| `sas_minsas_mesh_shipwreck` | 3.44 s | 2.61 s | 1.34 -> 0.45 s |

The rest of the shipped SAS scenes, static `convolution` against `points` (`tools/conv_bed_image_check.py --static`,
CUDA, first leg in full, both on the default convolution seabed; `convgpu17` at cc5c9dc): raw records over all pings,
image difference energy (complex correlation 1.0000000 and bed mean 0.000 dB on each):
`sas_minsas_rocky_ripples` -72.6 / -84.0 dB, `minefield_sas` -71.6 / -83.5, `sas_minsas_boulder_field` -71.3 / -82.9,
`sas_minsas_speckle` -71.2 / -82.6, `sas_minsas_survey` -71.1 / -82.7, `wreck_sas` -70.9 / -82.1 dB. `rail_objects`:
the tool stopped on the small floor (no 0.5 m cells for the shadow statistic; fixed, rerun owed).

What is left of a UHF wreck ping with both: the seabed on the device 6.0 s (96 elements, 6 trains), the mesh physical
optics on the host 3.0 s, the beam floor 0.4 s. The image check (`tools/conv_bed_image_check.py --static`, CUDA, `convgpu14`
at b62a382; both runs on the default convolution seabed, only the static scatterers differ):
`sas_minsas_mesh_shipwreck` (64 pings) complex correlation 1.0000000, difference energy -87.2 dB, bed mean 0.000 dB,
speckle statistics, shadow cells and object levels equal to the printed digits (hull +15.61, mines +13.63 / +22.92,
trihedral +47.10 dB over the bed mean); `sas_uhf_mesh_shipwreck` (first 16 pings, which do not reach the fore mine or
the trihedral) correlation 1.0000000, difference energy -75.8 dB, hull +5.26 and aft mine +23.05 dB on both. The grain
the tool prints on the mesh wrecks is not meaningful (its bare-bed rectangle holds the hull's shadow).

**Next steps (open, sonar-lnnh):** (1) the reframe test with `synthesis.static_scatterers: convolution` on
`wreck_sas` and `rail_cylinder_glint` after the 1e-7 m monostatic tolerance; if it passes, the static default can be
switched on as the owner accepted; (2) `rail_objects` in `tools/conv_bed_image_check.py` (bed and `--static`) on the
GPU: the tool now sizes pixels, the clear distance and the shadow cells to the 0.4 m floor (a thinned host run gives
-119.7 dB image, -109.7 dB records for the bed); (3) the UHF wreck's remaining cost: the seabed on the device 6.0 s (96
elements, 6 trains; the trains' 64-bit atomics are the suspect, not profiled) and the mesh physical optics on the host
3.0 s; (4) the Metal kernel's port of the second-order ramp (n_knots + 2 trains).


## 14. The `sas_auv` copies (`sonar-v6rn`, reopened 2026-12-09): measured, the sphere explained, an opt-in adaptive remedy

The owner took the guard (`max_widening` 1.2, level -20 dB) and asked for the eight `sas_auv` scenes the guard
refuses. Every number is `ours`, host backend, `minefield_sas` geometry (15 m altitude, 0.24 m per ping, 80 pings)
with exact navigation, unless marked.

**What is still not done, first.** Nothing moves by default on the `sas_auv` scenes: the remedy below is opt-in
(`ambiguity_suppression: adaptive`), so their committed images keep copies at about -16 dB of their objects' energy
until the owner switches it on. It is nonlinear (a per-pixel blend of two linear images), costs 2.4 times the imaging
time, and is not combined with `multipath_suppression` (refused there). The full scenes were not run (GPU work).

**(1) The copy, measured** (was only predicted at -16 dB): a point 42 m out leaves a copy 7.8 m up the track
(predicted R tan(asin(lambda / pitch)) = 8.49 m with lambda / pitch = 0.187) at **-40.5 dB peak, -16.3 dB energy**; a
2 m x 0.7 m cloud of 200 points at -25.3 dB peak, -16.4 dB energy (`recon.sas_image`'s defaults; with the gallery's
`fov_factor: 1.6` and directivity weighting -44.6 / -17.2 and -22.8 / -17.2 dB). A 2 m box on a 5000-per-m^2 bed
puts its copy region **+3.8 dB over the bed mean** (box +6.0 dB over the bed). MINSAS's copies were -31 dB.

**(2) Why the sphere "vanished".** Not a fault in the weight: its pattern model is right for this array (the
records' transmit and element FWHM 0.1658 and 0.1661 rad, 0.886 lambda / 4 cm; lambda / pitch 0.187 at 200 kHz and
1496.8 m/s), and with the full 80-ping track the forced weight leaves every object in place: sphere 44.0 -> 44.5 dB
peak over the median, cylinders 32.6 -> 33.4 and 44.8 -> 45.2, rocks 44.3 -> 43.6, shadow -3.9 -> -5.2 dB re bed
(seabed thinned to 200 per m^2). The quick gallery run images 40 pings: its track ends at x = 9.4 m and the sphere
sits at x = 13.5 m, 4.1 m past the end, where the 1.13-beamwidth band (half-width 3.9 m at that range) no longer
reaches: the sphere was seen only through the band's edge looks, which are exactly the looks the weight removes.
A quick-run track-end artefact, not lost resolution.

**(3) Why the plain weight costs so much here, and what each remedy does.** The along-track sampling is complete
but at D/2: 16 elements at 4 cm give phase centres 2 cm apart, and 0.24 m per ping is 12 of them, so successive
pings land on the same 2 cm lattice (4 overlap): the displaced-phase-centre sampling is uniform and every element is
summed coherently per ping (`group_sum` in `backproject_kernel.hpp`). But 2 cm is D/2 of the 4 cm transmitter and
element, not D/4: the two-way pattern's main lobe spans +-lambda / D (sinc^2 nulls), wavenumber +-4 pi / D, and
sampling at D/2 holds only +-2 pi / D. The processed band (`fov_factor` 1.13: +-0.5 lambda / D) just fits; the
main lobe beyond it folds onto it at up to the signal's own level (a / s = 1 at the band's edge). This is a sampling
ambiguity that no displaced-phase-centre arrangement of the same array removes (ours; the D/4 rule follows from the
same Nyquist argument, the phase-centre approximation `confirmed` in Zhang & Yang 2021, section 12). For the same
reason a Doppler (wavenumber) filter before backprojection cannot separate it: the aliased energy is in band once
sampled. A lower fixed level trades on the same curve: -10 dB gives -23.5 dB copy energy at 2.55 cm (1.25 x D/2,
just over the guard); -20 dB gives -30.7 dB at 3.42 cm (1.71 x D/2), PSLR -26.6 -> -22.0 dB.

**The adaptive blend (opt-in; `recon.sas._adaptive_blend`, ours).** Both images are linear in the data: the weighted
image W holds sum w(u) looks, the remainder E = full - W holds sum (1 - w(u)) looks, the band's edge looks, where a
copy lives. A scatterer holds them in the ratio r0 its own pattern gives (`_edge_to_centre_ratio`); a copy is mostly
edge looks. Per pixel, over a 0.3 m window, the local energy ratio <|E|^2> / <|W|^2> is compared with r0: the output is
the full image up to 3 dB over r0, the weighted image from 9 dB over, linear in dB between (`window_m`, `margin_db`).
Objects and bare bed keep the full band and resolution; only regions a copy dominates are imaged with the weighted band.

| `sas_auv`, minefield geometry | none (today) | weight -10 dB (forced) | weight -20 dB (forced) | **adaptive, -20 dB** | adaptive, -30 dB |
| --- | --- | --- | --- | --- | --- |
| point copy peak / energy, dB | -40.5 / -16.3 | -47.7 / -23.5 | -46.4 / -30.7 | -49.3 / **-32.2** | -49.3 / -40.8 |
| 2 m cloud copy peak / energy, dB | -25.3 / -16.4 | -30.4 / -23.3 | -29.9 / -30.4 | -32.1 / **-32.7** | -32.3 / -41.0 |
| along-track width, cm (D/2 = 2.0) | 2.05 | 2.55 | 3.42 | **2.05** | 2.05 |
| along-track PSLR, dB | -26.6 | -24.5 | -22.0 | **-26.6** | -26.6 |
| box on dense bed: copy region over bed mean | +3.8 | | -0.1 | **-1.0** | -2.2 |
| box over bed mean | +6.0 | | +6.3 | +6.4 | +6.4 |
| shadow beside the box over bed mean | -14.1 | | -15.6 | -15.4 | -14.8 |
| bare bed std/mean, mean/median dB (Rayleigh 1.0, 1.6) | 1.35, 2.58 | | 1.23, 2.22 | 1.32, 2.46 | 1.34, 2.49 |
| pixels imaged with the weighted band | | | all | 12 % | 10 % |
| minefield (200 per m^2 bed): sphere, cylinders, rocks peak over median | 44.0, 32.6, 44.8, 44.3 | 44.6, 33.2, 45.4, 44.7 | 44.5, 33.4, 45.2, 43.6 | 44.4, 33.0, 45.2, 44.7 | 44.3, 32.9, 45.1, 44.6 |
| minefield shadow behind the sphere over bed | -3.9 | -4.5 | -5.2 | -4.6 | -4.3 |
| time for a 750 x 70 grid | 1.2 s | | 1.2 s | 2.9 s | 2.8 s |

No object was lost or weakened by more than 0.7 dB in any column. The adaptive blend at -20 dB removes the copy as
deeply as the forced weight (-32 dB energy, the copy region under the bed mean) with no main-lobe widening and no PSLR
change, and leaves the speckle statistics close to the image without. It is opt-in because it is nonlinear and new:
making it the default for arrays the guard refuses (`sas_auv`'s eight scenes) is the owner's decision, and would need
the GPU re-render of `wreck_sas` and `minefield_sas` (with motion estimation) and the six other scenes' before -> after.

**What array change would remove the copies at today's resolution** (pattern model, `ours`, same processing): receive
elements at half the pitch, 32 x 2 cm over the same 0.64 m (2 cm elements; the 0.24 m advance stays under half the
array): lambda / pitch 0.374 (22 degrees), copy energy about -31 dB one side, width 1.90 cm; 24 x 2.67 cm: -32 dB, 1.92
cm. A larger projector (6 or 8 cm) also gives -32 / -31 dB but at 2.9 / 3.8 cm (its own D/2). The element pitch and
projector are unconfirmed hardware values in `configs/sonars/sas_auv.yaml`, left as they are: the owner's choice.

**Keys** (new, opt-in): `ambiguity_suppression: adaptive`, or `{method: adaptive, level_db: -20.0, window_m: 0.3,
margin_db: [3.0, 9.0]}`; the guard (`max_widening`) does not apply to it. **Test:** `tests/python/test_sas_ambiguity.py`
`test_adaptive_blend_removes_the_sas_auv_copy_without_widening_the_main_lobe` (copy energy from -16.3 dB to at most
-28 dB and 12 dB lower; width within 3 %).

## 15. The `sas_auv` scenes on the MINSAS 120 model (`sonar-v6rn`, the owner 2026-12-09)

The owner, asked whether the real AUV array is 4 cm elements on a 4 cm pitch: "Model a kraken minsas120"; then "scenes
moving is fine - make them render as minsas120". The eight scenes on the generic array (`stripmap_points`,
`point_grid_sas_auv`, `wreck_sas`, `minefield_sas`, `sas_auv_multipath`, `sas_auv_mesh_multipath`,
`sas_auv_thermocline`, `sas_auv_thermocline_iso`) and the three twins that inherit one by `base:`
(`sas_auv_multipath_free`, `sas_auv_multipath_realenv`, `sas_auv_mesh_multipath_realenv`) take `sonar: sas_minsas120`
(`configs/sonars/sas_minsas120.yaml`: what is Kraken's published sheet and what is our design is in its header and
`docs/DESIGN.md`; nothing new is taken from the maker here). Names stay; each header says since when.
`configs/sonars/sas_auv.yaml` stays, labelled a generic array for unit tests only: no shipped scenario uses it, and the
tests that load it by name (`test_motion.py`, `test_mesh_targets.py`, `test_mesh_kirchhoff_sbr.py`,
`test_hardcoded_defaults.py`, `test_sas_ambiguity.py`'s generic-array tests) keep it.

**What changed with the sonar, per scene (ours unless marked):**

| item | before (`sas_auv`) | after (`sas_minsas120`) | why |
| --- | --- | --- | --- |
| centre, band | 200 kHz, 180-220 kHz | 330 kHz, 310-350 kHz | the sonar |
| receive array | 16 x 4 cm (0.64 m), element 4 cm, projector 4 cm | 48 x 2.27 cm (1.088 m), element 2.2 cm, projector 4.2 cm | the sonar |
| pulse | 2 ms | 2.5 ms (override; the sonar's own 5 ms) | as the other MINSAS scenes; at 5 ms the LFM's range-Doppler coupling put a point 7 mm early along track at 2.72 m/s, at 2.5 ms 3 mm (measured on `stripmap_points`) |
| advance per ping (0.2 s) | 0.32 m (half array) or 0.24 m (motion scenes) | 0.544 m (2.72 m/s, half array) or 0.408 m (2.04 m/s: 12 of 48 phase centres shared, as 4 of 16 before) | the phase-centre array stays filled and evenly spaced |
| pings | 90 / 80 / 12 | 53 / 47 / 7 | the same track length (28.8, 19.2, 3.8 m) |
| unknown motion (`wreck_sas`, `minefield_sas`) | `correlation_pings: 8` | 4.7 | the same 1.9 m along track; with 8 the motion barely blurred the shorter synthetic aperture (`minefield_sas` navigation-only sharpness 0.73 of the true-motion image, the test asks under 0.6) |
| receiver noise | `noise_rms` computed for 200 kHz | `ambient_noise: {model: wenz}` through the sonar's design source level and sensitivity, as the other MINSAS scenes | the sonar's band |
| `stripmap_points` record | real, 1 MHz, 16 channels | baseband, 100 kHz, 48 channels | 48 channels at 1.5 MHz real would be 285 MB a run |
| `sas_auv_mesh_multipath` mine | `max_sagitta_m` 0.9 mm (lambda/8 at 200 kHz) | 0.56 mm (lambda/8 at 330 kHz) | the tessellation rule of `sonar-r6hk` |
| gallery image (`wreck_sas`, `minefield_sas`) | 2.5 cm pixels | 1 cm pixels | half the 2.1 cm resolution |
| absorption, seabed law, geometry, targets, seeds | unchanged | unchanged | the scenes' `absorption: none` and Lambert `mu` are the scenes' own; the 15 m altitude and 38-52 m window sit in the MINSAS elevation beam (15 degrees down, about 19 degrees wide) |

**Before -> after, worst first** (host backend, one core; reduced where the full scene is GPU work):

| scene | quantity | before | after |
| --- | --- | --- | --- |
| `stripmap_points` (full, 3 points on the bed) | along-track width with the default weight | 2.05-2.08 cm | 2.22-2.42 cm (the weight applies now: the guard refused the generic array) |
| | along-track PSLR | -29.8 to -30.3 dB | -27.5 to -29.1 dB |
| | peak over image median | 99.2-101.0 dB | 97.2-97.5 dB |
| | grating-lobe copy energy | -16.4 to -16.5 dB | -32.6 to -32.7 dB |
| | across-track width | 1.89-1.93 cm | 1.91-1.95 cm |
| | simulation, imaging | 1.1 s, 5.6 s | 1.5 s, 5.1 s |
| `wreck_sas` (gallery `--quick`: 40 pings, seabed thinned) | sway, heave error (rms, wavelengths) | 0.028, 0.044 (lambda 7.5 mm) | 0.024, 0.062 (lambda 4.5 mm) |
| | sharpness: navigation only, estimated, true motion | 85.8, 503.6, 502.1 | 169.1, 591.3, 576.7 |
| | seafloor, wreck over median | 30.9, 24.9 dB | 39.3, 33.4 dB |
| | run time (quick) | 11.1 s | 32.1 s |
| `minefield_sas` (quick) | sway, heave error (wavelengths) | 0.069, 0.042 | 0.042, 0.102 |
| | sharpness: navigation, estimated, true | 119.9, 309.0, 307.6 | 198.9, 396.7, 392.9 |
| | sphere over median | 3.1 dB (past the quick track's end, section 14) | 34.3 dB (the 0.408 m pings carry the quick track over it) |
| | cylinders across, along; rocks; seafloor | 27.4, 24.4; 26.8; 29.6 dB | 29.8, 32.3; 35.5; 35.9 dB |
| | run time (quick) | 16.6 s | 47.5 s |
| `sas_auv_multipath` (full, image sources) | the 1 m and 3 m points' brightest copy over median | 82.1, 78.1 dB | 88.5, 86.9 dB |
| | along-track width (bed-plane image) | 2.05, 2.08 cm | 2.36, 2.41 cm |
| | the 8 m point (defocused on the bed plane by its height) | width 2.31 cm, PSLR -32.9 dB | 2.97 cm, -14.3 dB |
| | grating-lobe copy energy, 1 m and 3 m points | -16.3, -15.5 dB | -29.6, -22.3 dB (the 3 m point's band holds its bed-bounce copies) |
| | simulation | 51 s | 83 s |
| `sas_auv_thermocline_iso` (full, refracted) | the 1 m and 3 m points over median | 82.6, 79.6 dB | 92.5, 90.0 dB |
| | along-track width | 2.04, 2.05 cm | 2.36, 2.41 cm |
| | copy energy | -16.5, -16.7 dB | -29.3, -30.7 dB |
| | simulation | 17.6 s | 26.0 s |

No object was lost. The coarser along-track width (1.1 to 1.2 x the MINSAS D/2 of 2.1 cm) is the default ambiguity
weight, which the guard now lets act; the generic array's 2.05 cm had copies at -16 dB. Its PSLR is 1 to 2 dB higher.
The quick-run levels over the median rise because the median of the thinned quick seabed is a sidelobe floor and the
1 cm pixels sample the finer lobe; the full scenes, on a GPU, are the measure for the figures.
