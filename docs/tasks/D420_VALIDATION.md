# D-420 validation on 12 December 2026

The package remains open. These are synthetic, single-ping CPU checks. The first comparison uses the shipped two-row static deployment. The second uses the 120 kHz FLS deployment with reverberation removed from the simulated input in both modes. Both compare the same samples with `chain.environment.mode` set to `off` and `auto`.

## Where the results got worse

The terraced scene produced eight detections with sections off and six with sections on. Both modes matched all three labelled centres. The extra returns have not been classified. The values below are horizontal errors in metres, matching each detection to at most one centre within 10 m. This deployment does not report depth.

| fls_120k_thermocline_terrace | Off | Auto | Change |
|---|---:|---:|---:|
| Shadow zone | 0.247 | 0.394 | +0.146 |
| Below thermocline | 1.654 | 1.769 | +0.115 |
| Above thermocline | 0.862 | 0.862 | <0.001 |

## Ocean front

The point in `ssp_front_static_trial_2row` is at 2,600.363 m horizontal range and 60 m depth. Both modes returned one detection. Absolute range error fell from 1.783 to 0.583 m. Depth went from 20.09 to 89.97 m, crossing the true depth and remaining 29.97 m off. A better range does not establish reliable depth.

The first implementation clipped a tilted map at the bed. That erased broadside and produced two edge artefacts. Restoring the full projected grid with marked straight-delay padding recovered the central return. The rolled-fan regression checks the padding separately. The remaining depth error warrants separate arrival and elevation analysis before release.

## Reproduction

Run from the repository root with a built Python module and PYTHONPATH=python.

```bash
python tools/live_section_study.py --out front.json ssp_front_static_trial_2row
python tools/live_section_study.py --out terrace.json --no-reverb fls_120k_thermocline_terrace
```

For a wider comparison omit the scene names and use `--all-pings`. The study screens resolved configs, checks that a section was emitted and records per-scene failures. It reports horizontal distance to labelled centres, which includes bearing error, separately from depth. Range errors above use only radial distance. Review fallback deployment choices and missing truth before interpreting a full table.

## Verification and limits

- Built pre-package revision `09b3a88` separately. With no section, all six host reports matched exactly after removing processing time. The probes used one seeded point ping for each of flank_vehicle, fls_120k and fls_330k_3d with both engines. The deployed configuration tests also compare off and auto on scene records.
- Host CTest registered 275 tests with five device skips and zero failures. The range-map and record suites passed 23 tests. The environment tests check direct delays against the horizontal integral, guard transitions, file priority, the ladder, changing uncertainty, wrapped bearings, coverage and the tilted fan.
- Built both changed CUDA translation units for SM 89. Tested the Metal arithmetic on the host. Native GPU execution, the full shipped-scene table, native Metal and the six-shard integration run are unconfirmed. The local build excludes Ceres motion estimation.
- The carried-forward section switch is auto. Recording a section remains opt-in. No production default change or merge is proposed on this evidence.
