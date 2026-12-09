# Forward-scan sonar image segmentation and speckle: Haghighat et al. (2016), read for FLS image statistics

**[H16]** M. Haghighat, X. Li, Z. Fang, Y. Zhang and S. Negahdaripour (University of Miami; Ocean University of
China), "Segmentation, Classification and Modeling of Two-Dimensional Forward-Scan Sonar Imagery for Efficient Coding
and Synthesis". 8 pages, IEEE two-column format; the venue and year are not printed on the pages (the PDF's metadata
says "Certified by IEEE PDFeXpress at 08/02/2016", so 2016, conference `unconfirmed`). The owner's file is named
`article.pdf`. Supplied by the owner (2026-12-09, `sonar-v6ax`); not in the repository, never committed.

**Distribution (first page, read first):** no distribution statement, limitation or classification marking; an author
manuscript. Read in full (text layer, page images of pp. 1-5).

Status words as in `docs/REFERENCES.md`.

## 0. What matters for the simulator (read first)

1. **No numbers.** No sonar model, frequency, range, beam count or level is printed; no table of the fitted speckle
   parameters; images are figures only. Nothing can be checked against our FLS images quantitatively.
2. **Their speckle model differs from ours, on processed display images.** [H16] find the background noise of FS sonar
   images, in the log domain, "resembles a Gaussian (normal) distribution", i.e. lognormal intensity (Sec. IV.A,
   Eqs. (1)-(6), `confirmed`), after illumination normalisation, two-frame log averaging and a median filter (Sec. II).
   Our seabed speckle is Rayleigh amplitude / exponential intensity by construction, K-distributed where opted in
   (`docs/references/k_reverberation_lyons_abraham_1999_2002.md`). Their images are a commercial sonar's display
   output (Sound Metrics gallery, Fig. 9; their own, Fig. 8) with unknown gain and compression, so this is not a
   contradiction of the physics; it is a statement about displayed images. Nothing adopted.
3. **Shadows filled by surface multipath** (Sec. I, Fig. 1(b), `confirmed`, qualitative): in very shallow water the
   surface-reflected path "often appears as bright streaks within the shadow regions"; the ground-reflected path
   "distorts the object highlight". This supports the statement in `docs/tasks/SAS_IMAGE_QUALITY.md` section 8 that
   real shadows are filled mostly by multipath, which the free-field scenes leave out. No shadow contrast value.

## 1. Other statements (confirmed, paraphrased)

- FS sonars are used at large grazing angles to image a larger area and "increasing the diffuse backscatter returns
  relative to specular reflections" (Sec. I).
- Three regions (object highlight, cast shadow, background) differ mainly in mean intensity: k-means on intensity with
  a 3 x 3 majority filter applied twice segments them; texture features (Gabor, GLCM) did worse than first-order
  statistics (mean, variance, skewness, third and fourth central moments), which they take as evidence that speckle,
  not texture, dominates the background (Secs. II-III, Fig. 6).
- A stationary image pattern (brighter near-field centre) is removed by averaging many frames (Sec. II, Fig. 4).
- Lognormal moment relations as printed, Eqs. (3)-(6): mu = log(m / sqrt(1 + v / m^2)), sigma = sqrt(log(1 + v / m^2)),
  m = exp(mu + sigma^2 / 2), v = exp(2 mu + sigma^2)(exp(sigma^2) - 1). The text calls m and v the log-domain mean and
  variance before Eq. (3) and the lognormal variable's after Eq. (4); Eqs. (3)-(6) are the standard relations with m, v
  the lognormal variable's moments (ours: a wording slip, not used).
- Four background classes after clustering; synthesis by image quilting (Efros and Freeman) times a lognormal speckle
  field (Sec. IV.B, Fig. 7).

## 2. What [H16] does not give

- No target strength, roughness, receiver noise, calibrated level, shadow depth or contrast ratio; no sonar parameters.
