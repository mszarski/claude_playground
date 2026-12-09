# The state of knowledge of the sonar parameters: Urick and Pryce (1956), read for target strength

**[UP56]** R. J. Urick (Ordnance Research Laboratory) and A. W. Pryce (Office of Naval Research), "The Sonar
Parameters - The State of Our Present Knowledge", issued as Part VIII (May 1956) of the series "A Summary of
Underwater Acoustic Data"; DTIC AD number AD105842 (title, authors, series and date as printed; the preface says the
paper also appeared in the U.S. Navy Journal of Underwater Acoustics, 1956, but that line of the scan is illegible).
Supplied by the owner (2026-12-09; not in the repository); 16 scanned PDF pages.

**Distribution and classification (cover page, read first):** classification changed FROM confidential TO
unclassified; limitation changed FROM "Distribution: Controlled: All requests to Office of Naval Research,
Washington, DC" TO "Approved for public release, distribution unlimited"; authority ONR letter Ser 93/057, 20 Jan
1998 (the letter is the document's last page). The old "CONFIDENTIAL" running heads on the inner pages are cancelled
by that change. It is not the distribution-limited report named in `docs/REFERENCES.md`. Read in full from the text
layer (an OCR layer of poor quality) on that basis. Issue `sonar-h5es`.

## 0. What matters for the simulator (read first)

1. **Qualitative only.** A survey essay, one number on target strength: "the beam-aspect target strength of a
   submarine has been reported to be as low as 12 db and as high as 37 db", the spread blamed mainly on transmission
   loss in the measurements, partly on pinglength and frequency (p. 3, `confirmed`; dB re 1 yd, the series'
   convention: "what it would be at one yard", p. 3). In dB re 1 m: +11.2 to +36.2 (ours, -0.78 dB as in
   `docs/references/target_strength_urick.md`).
2. **Surface ships: "virtually no measurements have been made since the war"** (p. 3, `confirmed`). This is the
   reason Urick's later Table 9.3 calls the surface-ship values "highly uncertain"; it supports treating our hull
   comparison against +25 dB re 1 yd as an order-of-magnitude check, not a target.
3. **Mines**: data "over a range of pinglengths and frequencies is generally consistent, and is probably adequate for
   needs of current mine-hunting sonars"; mines in and on the bottom, at low frequency and short pinglength, still
   needed (p. 3, `confirmed`). No values printed.
4. **Agreement with Urick ch. 9:** the 12-37 dB submarine spread contains Table 9.3's +25 dB (beam) and the wartime
   ship series quoted on p. 314 of that chapter (beam 16-37 dB). No disagreement that would change a result.

## 1. Other statements (`confirmed`, paraphrased)

- Most field measurements used a single frequency and pinglength with aspect as the variable, so aspect dependence at
  high frequency is "reasonably good"; frequency and pinglength dependence much less known; no data with pinglength
  as a systematic variable (p. 3).
- Torpedoes, surface ships and false targets (whales, kelp beds) are poorly known target-strength-wise (p. 3).
- Bottom reverberation is the best-studied reverberation; surface reverberation (roughness or bubbles) almost
  unstudied; volume reverberation not predictable (p. 4). The conclusion asks for numbers and their variations rather
  than more principles (pp. 7-8).
- Table I lists the sonar parameters by passive and active use; no values (p. 2).

## 1a. Background noise, added on a second reading (`sonar-v6ax`, 2026-12-09)

The owner supplied the same file again (byte-identical to the first copy); the cover is the one above. What the first
note left out, on noise (`confirmed`, pp. 5-6, Fig. 4):

- Fig. 4 ("Types of background noise", p. 5) lists thermal noise among the AMBIENT noises (with sea-surface,
  biological, man-made, rain, breakers, turbulence, terrestrial and hydrostatic noise) and "circuit noise" among the
  SELF noises (with machinery and vibration, propeller, hydrodynamic, miscellaneous and crew activity).
- Self-noise (pp. 5-6): known "piecemeal", mostly as by-products of field trials; prediction is possible only for
  conventional transducers and mountings; a clean undamaged dome is required; "rush noise" of hydrodynamic origin is the
  principal source at high speed in deep water. Ship platform noise only: no electronic or hydrophone self-noise level,
  no frequency above the wartime bands, no number.
- Ambient noise (p. 5): the deep-water mean level is "reasonably well established" (Knudsen curves); shallow-water and
  harbour levels cannot be predicted in advance.

Nothing here bears on the receiver self-noise option's figure (`docs/tasks/SAS_IMAGE_QUALITY.md` section 14).

## 2. What [UP56] does not give

- No target strength against aspect or frequency, no mine, wreck or hull value except the submarine spread above.
- No roughness, no diffuse or per-area strength of any man-made surface, no image levels.
