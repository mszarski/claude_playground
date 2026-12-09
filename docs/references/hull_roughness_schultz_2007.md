# Hull coating and fouling roughness: Schultz (2007), read for the mesh facet roughness

**[S07]** M. P. Schultz, "Effects of coating roughness and biofouling on ship resistance and powering", Biofouling
23 (5), 331-341 (2007), doi:10.1080/08927010701461974 (as printed on the article's cover page and running heads;
United States Naval Academy). Supplied by the owner (2026-12-09; publisher's download, terms forbid redistribution;
not in the repository). 12 PDF pages (cover + journal pp. 331-341); read in full from the text layer (`pdftotext`),
with Table I (p. 336) and pp. 339 re-read on the page images because the text layer prints "mm" for the micro sign.
Issue `sonar-h5es`.

Status words as in `docs/REFERENCES.md`: **confirmed** = read on the page; **via secondary** = a result [S07] cites
from another author; **ours** = our step or number.

## 0. What matters for the simulator (read first)

1. **No rms height.** [S07] gives two roughness measures per hull condition, neither of which is the rms height the
   mesh facet model needs: the **equivalent sand roughness height ks**, a hydrodynamic quantity ("the height of
   uniform, closely-packed sand which gives the same roughness function as the roughness of interest in the fully
   rough flow regime", p. 334, via secondary: Schlichting 1979), and the **average hull roughness Rt50**, "the maximum
   peak to trough roughness height measured over a sampling length of 50 mm", the BMT Hull Roughness Analyzer
   measure (p. 336, via secondary: Medhurst 1990; Howell and Behrends 2006). For the fouled conditions Rt50 is not a
   measurement: "the values given for these conditions in Table I represent the likely maximum peak to trough height
   of the fouling in each case" (p. 336). The paper gives **no relation** between Rt50 or ks and an rms height.
2. **What we did with it (`ours`).** The mesh model (`MeshShape._roughness_factor`, `python/gpusonar/sim/
   mesh_targets.py`) multiplies each facet's coherent return by exp(-(k sigma n.(s + r))^2 / 2), where sigma is the
   **rms height of a Gaussian height distribution** (Jafari et al. 2005 eq. 2, confirmed earlier, sonar-r6hk). We
   relate Rt50 to sigma by one stated factor, sigma = Rt50 x `roughness_rt50_to_rms`, default 1 / (2 sqrt 2) = 0.354
   (a sinusoid's rms for its peak-to-trough height). This step is `ours, unconfirmed`. Its bracket (ours): any profile
   confined to a range Rt has sigma <= Rt / 2 (hard bound, factor 0.5); a Gaussian profile's expected range over
   N independent heights is 2.33 / 3.08 / 3.74 / 4.50 / 5.02 sigma for N = 5 / 10 / 20 / 50 / 100 (Monte Carlo, ours),
   factors 0.43 to 0.20. The loss in dB scales with the factor squared (0.2: 0.32 times, 0.5: 2.0 times the loss at
   0.354). ks is copied for the record and not used: a drag equivalent is not a height.
3. **The fouled rows are maxima, not averages**, and a sparse fouling (scattered barnacles) of a given peak height has
   a much smaller rms than a sinusoid of that height. So for the fouled rows the factor 0.354 is more likely too high
   than too low (ours, not measured).
4. **Scope.** Ships in service, laboratory plates and two frigate trials; nothing on wrecks. A steel wreck after years
   on the bed (corrosion scale, concretion, collapse) is outside the table.
5. **Hydrodynamics only.** [S07] has no acoustics: no scattering strength, no target strength, no frequency.

## 1. Table I: representative coating and fouling conditions (p. 336, `confirmed`)

Caption (paraphrased): the NSTM rating is the US Navy fouling index (Naval Ships' Technical Manual 2002); ks and Rt50
"are based on the measurements of Schultz (2004)". Units as printed: micrometres.

| Description of condition (as printed) | NSTM rating | ks (um) | Rt50 (um) | key in `configs/materials/mesh_materials.yaml` |
| --- | --- | --- | --- | --- |
| Hydraulically smooth surface | 0 | 0 | 0 | `hydraulically_smooth` |
| Typical as applied AF coating | 0 | 30 | 150 | `as_applied_af_coating` |
| Deteriorated coating or light slime | 10-20 | 100 | 300 | `deteriorated_coating_or_light_slime` |
| Heavy slime | 30 | 300 | 600 | `heavy_slime` |
| Small calcareous fouling or weed | 40-60 | 1000 | 1000 | `small_calcareous_fouling_or_weed` |
| Medium calcareous fouling | 70-80 | 3000 | 3000 | `medium_calcareous_fouling` |
| Heavy calcareous fouling | 90-100 | 10,000 | 10,000 | `heavy_calcareous_fouling` |

NSTM ratings as described on p. 336 (`confirmed`): 0 a surface free of fouling; 30 or less soft fouling only (30:
heavy soft fouling); 40 incipient calcareous fouling; 100 heavy coverage of large calcareous fouling of multiple
types. Light slime: the paint colour is visible; heavy slime: hard or impossible to see.

### 1.1 Derived rms heights (`ours`, factor 0.354) and the coherent glint loss they give

Loss = 20 log10 of exp(-2 (k sigma)^2) at normal incidence, monostatic, c = 1500 m/s (`ours`, from the model's
formula; script `d2.py` in the session scratchpad). Bracket factors 0.2 and 0.5 give 0.32 and 2.0 times these dB.

| Condition | Rt50 (um) | sigma (um) | 120 kHz | 330 kHz | 400 kHz | 750 kHz |
| --- | --- | --- | --- | --- | --- | --- |
| as applied AF coating | 150 | 53 | 0.01 dB | 0.09 dB | 0.14 dB | 0.48 dB |
| deteriorated coating or light slime | 300 | 106 | 0.05 | 0.37 | 0.55 | 1.9 |
| heavy slime | 600 | 212 | 0.20 | 1.5 | 2.2 | 7.7 |
| small calcareous fouling or weed | 1000 | 354 | 0.55 | 4.2 | 6.1 | 21 |
| medium calcareous fouling | 3000 | 1062 | 4.9 | 37 | 55 | 193 |
| heavy calcareous fouling | 10,000 | 3540 | 55 | 415 | 610 | 2143 |

Read plainly: a coated or slimed hull keeps its glints at every band here (under 2.2 dB below 750 kHz); only
calcareous fouling removes them, and medium or heavy fouling removes the coherent return completely at 330 kHz and
above. Where k sigma >> 1 the Kirchhoff coherent factor leaves only incoherent scatter, which our model carries in the
separate, unsourced diffuse layer, not energy-balanced against the loss.

## 2. Other hull roughness values printed (`confirmed`)

- FFG-7 (Oliver Hazard Perry class frigate, waterline 124.4 m, beam 14.3 m, 3779 t): "recently out of dry dock" for
  its full-scale trials, Rt50 "estimated to be 150 um" (p. 337; via secondary: Woo et al. 1983); the predictions take
  Rt50 = 150 um, ks = 30 um for it (p. 337).
- USS Brewton (Knox class), ablative AF paint, 22 months in Pearl Harbor: after cleaning, Rt50 "measured to be 264 um"
  (p. 339, via secondary: Haslbeck and Bohlander 1992).
- Laboratory: 1.52 m plates with AF coatings, unfouled, fouled and cleaned (p. 336, via secondary: Schultz 2004).

## 3. What [S07] does not give

- No rms height, no height distribution, no correlation length or slope of any surface (the facet model needs sigma;
  a rough-surface incoherent model would also need slopes or a spectrum).
- No acoustic quantity of any kind: no target strength, backscatter strength or frequency.
- Nothing on corroded or wrecked steel, concrete, or mine casings.
- Tables II-V (resistance and shaft-power penalties of the FFG-7 at 7.7 and 15.4 m/s) are hydrodynamic results, not
  copied.

## 4. Where it is used

`configs/materials/mesh_materials.yaml` `roughness_conditions` and `roughness_rt50_to_rms`; `hull_roughness_rms` and
`mesh_roughness` in `python/gpusonar/sim/mesh_targets.py`; the key `roughness` on a mesh item or material (opt-in, no
shipped scene sets it); `tests/python/test_mesh_quality.py` (the table equals Table I; a name sets the model's rms);
before -> after on the shipped hulls in `docs/tasks/SAS_IMAGE_QUALITY.md` section 13.
