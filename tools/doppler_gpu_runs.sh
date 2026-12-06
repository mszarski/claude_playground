#!/usr/bin/env bash
# The Doppler measurements a CPU cannot finish (docs/tasks/DOPPLER.md D3.1 items 1 and 6, table 9.5), for the GPU job.
#
# Usage: tools/doppler_gpu_runs.sh <out-dir>      run by tools/gpu_job.sh (GPUSONAR_JOB=doppler) after its CUDA build;
#                                                 from the repository root of a built checkout (python/gpusonar)
# Sub-runs (GPUSONAR_DOPPLER_RUNS, comma separated, default tone,falsealarm,timing), in this order, each under its own
# time limit (coreutils timeout), each writing its JSON into <out-dir> as it goes and its log to <out-dir>/<run>.log:
#   tone        tools/doppler_tone_eval.py flank_patrol_doppler_tone --background 4 (the scene's 6 pings, both engines,
#               the background's 4 pings), simulator and chain on the device -> doppler_tone_eval.json; then again on the
#               same cached pings with the tracker taking the tone's range rate (D5, --tracker-range-rate update, no
#               background) -> doppler_tone_eval_rate.json (the classes before and after in one job)
#   falsealarm  tools/doppler_bank_threshold.py --at-default: the live chain's false detections at the default budget
#               (1e-3 a ping) on the same noise-only pings of the long-range array, bank off, combine cfar and combine
#               max at 3 m/s (17 hypotheses a beam), in that order -> doppler_bank_at_default.json
#   timing      tools/live_chain_timing.py: a ping's cost with the sweep bank off, max and cfar (the Popoto trial pings,
#               1 and 3 rows; flank_patrol, popoto_far_mover, popoto_12km) and with the tone path (popoto_12km_doppler;
#               flank_patrol_doppler_tone when the tone run left its records in the cache) -> timing_*.json
#   ls12        (only when named) the large submerged class at 12 km: tools/doppler_tone_eval.py on
#               popoto_12km_large_submerged_tone (tone then sweep in one ping) and on popoto_12km_large_submerged with
#               alternating pings (12) -> ls12_tone_train.json, ls12_tone_alternate12.json; and the train scene again
#               with the tone path's grating-lobe notch off on the same cached pings -> ls12_tone_train_lobe_off.json
#               (before and after the notch in one job; each JSON attributes every false detection); and both scenes
#               again on the same cached pings with the tracker taking the tone's range rate (D5, --tracker-range-rate
#               update, no background) -> ls12_tone_train_rate.json, ls12_tone_alternate12_rate.json (the classes before
#               and after) (GPUSONAR_DOPPLER_TIMEOUT_LS12, default 110m (80m before D5); GPUSONAR_DOPPLER_LS12_ARGS appended)
#   hfm12       (only when named) popoto_12km_large_submerged with the plain matched filter against the sweep bank, the
#               linear (the scene's own, stated in it; shipped until D-256) and the hyperbolic sweep (--set ...waveform.type=sampled, source=hfm; the bank refuses an
#               HFM: --off-only), at 1 s and 4 s (--set ...waveform.duration=4.0), tools/doppler_bank_eval.py in this order:
#               HFM 1 s plain, HFM 4 s plain, HFM 4 s and LFM 4 s plain at the 1 s pulse's energy (source level 190.98 dB,
#               197 - 10 log10 4), LFM 1 s plain and combine cfar, LFM 4 s plain and combine cfar -> hfm12_<wave><T>[eq]_*.json.
#               Energy: the 4 s runs at the shipped level carry +6.02 dB over 1 s (197 + 10 log10(4 x 0.9375) dB re 1 uPa^2 s
#               at 1 m against 196.72), the `eq` runs the 1 s pulse's 196.72. GPUSONAR_DOPPLER_HFM12_BASELINE=1 adds, first,
#               the shipped baseline's transmission since D-256 (hyperbolic 2 s, 197 dB, plain) -> hfm12_baseline2_plain.json;
#               =only runs that alone. (GPUSONAR_DOPPLER_TIMEOUT_HFM12, default 150m;
#               GPUSONAR_DOPPLER_HFM12_ARGS appended to each call; docs/tasks/DOPPLER.md "HFM")
#   deep12      (only when named) the trade study's noise-limited site (issue sonar-rctz; DOPPLER.md "Deep site at 12 km"):
#               popoto_12km_deep_sea_state_5 (the deep planning site with the apl_1994 bubble law, the three-row face at
#               225 m, rows added in power: --chain-set elevation={}) at sea states 3, 4, 5 (--set environment.sea_state),
#               tools/doppler_bank_eval.py, C++ chain (and the Python chain on the baseline's case), 6 pings and 4
#               target-free pings a case. One call a case, each under its own limit, its JSON deep12_<case>.json written
#               and uploaded as soon as it ends; every plain case first, then the bank (`combine: cfar`, 8 m/s) on the
#               linear ones, which reads the plain case's records from the cache. Cases (GPUSONAR_DOPPLER_DEEP12_CASES,
#               comma separated, in the order given; default all, in this order):
#                 ss3_lfm1 ss5_lfm4p200 ss5_hfm4p200 ss5_lfm1 ss4_lfm1 ss4_lfm4p200 ss4_hfm4p200 ss3_lfm4p200
#                 ss3_hfm4p200 ss3_hfm1 ss4_hfm1 ss5_hfm1, then the banks ss3_lfm1_cfar ss5_lfm4p200_cfar ss5_lfm1_cfar
#                 ss4_lfm1_cfar ss4_lfm4p200_cfar ss3_lfm4p200_cfar
#               (lfm1: the 1 s linear sweep at 197 dB, the FORMER baseline (shipped until D-256); lfm4p200 / hfm4p200: the
#               sea-state-5 ALTERNATE's 4 s at 200 dB, linear / hyperbolic; hfm1: hyperbolic 1 s at 197 dB). <ss>_baseline is
#               the SHIPPED sonar with no waveform set (since D-256 the hyperbolic 2 s sweep at 197 dB; only when named:
#               ss3_baseline ss4_baseline ss5_baseline; ss3_baseline through both engines). Every other case states its
#               transmission whole (type, source, length, level), so it does not follow the shipped sonar. Any case
#               <ss>_baseline or <ss>_<lfm|hfm><seconds>[p<level>][_cfar] is accepted, e.g. the energy candidates of DOPPLER.md DM.5 (only when named): ss3_hfm2, ss3_lfm2_cfar,
#               ss3_hfm1p200, ss4_hfm2, ss5_hfm8p200, ss5_hfm4p203, ss5_hfm8p203 (their predictions, written before the run:
#               docs/tasks/deep12_round3_predictions.json). (GPUSONAR_DOPPLER_TIMEOUT_DEEP12, a case's limit, default 45m;
#               GPUSONAR_DOPPLER_DEEP12_ARGS appended to each call)
#               BUILDS (opt-in, issue sonar-qr88; unset: everything above, unchanged): GPUSONAR_DOPPLER_DEEP12_BUILDS, comma
#               separated build names under configs/builds (e.g. popoto_face_3x32,popoto_face_3x40): every case is run once
#               a build, the scene's sonar replaced by that build's generated sonar (--set sonar=<names.sonar>, before the
#               sea state in the --set list), its JSON <out-dir>/builds/<build>/deep12_<case>.json (outside the deep12_*.json that
#               tools/deep12_eval.py reads: its predictions are the shipped sonar's). `<ss>_baseline` is then the BUILD's
#               own transmission. An entry <build>:<case>+<case> runs those cases for that build instead of the list.
#               GPUSONAR_DOPPLER_DEEP12_SEEDS (opt-in, comma separated, `scene` the scene's own seed; unset: scene): each run
#               again with --set seed=<seed> (last in the --set list), its JSON deep12_<case>_s<seed>.json. Order: seed, then
#               build, then case, as given (every build at the first seed before any at the next).
#               GPUSONAR_DOPPLER_DEEP12_CHAIN=build (opt-in, with BUILDS only, issue sonar-esy9; unset: as above): every chain is
#               the build's DEPLOYED chain (doppler_bank_eval.py --chain-build <build>: its cfar hull scale, bearings and
#               elevation, the records given the vehicle's navigation) in place of the defaults with `elevation={}`.
#               GPUSONAR_DOPPLER_DEEP12_ARMS (opt-in, with BUILDS only; unset: one run a case, as above): `|`-separated arms
#               <name> or <name>:<arguments>, each case run once an arm with its arguments appended (e.g.
#               "hull|nohull:--chain-set cfar.hull_span_m=0.0|z325:--set platform.position=[0,0,325.0]"), its JSON
#               <out-dir>/builds/<build>/<name>/deep12_<case>[_s<seed>].json; arms with the same --set list share the cached records;
#               an arm named <build>/<name> runs for that build only.
#   regen       (only when named) the committed outputs D-251 made stale (issue sonar-rar0): tools/regen_stale.py reruns each
#               stale part (`tools/regen_stale.py --list`: the parts, their commands, what is kept and why), simulator and
#               chain on the device, one part at a time under its own limit into <out-dir>/regen/, uploaded after each; then
#               writes the committed files' names into <out-dir> (doppler_bank_eval.json, doppler_d3_eval.json,
#               doppler_large_submerged_eval.json, doppler_baseline.json, popoto_12km.json) with the stale parts replaced.
#               Parts (GPUSONAR_DOPPLER_REGEN_PARTS, comma separated; default bank,d3,ls,baseline,p12km). (A part's limit:
#               GPUSONAR_DOPPLER_TIMEOUT_REGEN, default 60m; GPUSONAR_DOPPLER_REGEN_TREE: the tree to name, as a job's archive has no git)
# Variables:
#   GPUSONAR_DOPPLER_BACKEND       the chain's and the simulator's backend (default cuda; host for a check on a CPU)
#   GPUSONAR_DOPPLER_QUICK=1       small sizes, to check the plumbing on a CPU: the tone run on popoto_12km_doppler
#                                  (2 pings, 1 background ping), 3 noise pings at 1 m/s, the 1-row trial once,
#                                  popoto_12km on 2 pings (C++ engine), the tone path on popoto_12km_doppler
#   GPUSONAR_DOPPLER_FA_PINGS      noise pings a row of the false-alarm count (default 4000; see below)
#   GPUSONAR_DOPPLER_FA_ROW_SECONDS  each row of that count stops after this long (default 780)
#   GPUSONAR_DOPPLER_TIMEOUT_TONE, _FALSEALARM, _TIMING   time limits (timeout(1) durations; default 80m, 30m, 40m)
#   GPUSONAR_DOPPLER_TONE_ARGS, _FA_ARGS, _TIMING_ARGS    appended to that sub-run's tool (the timing args to each call)
#   GPUSONAR_UPLOAD_REPO           a Hugging Face dataset: <out-dir> is uploaded to it after every sub-run, into the
#                                  folder GPUSONAR_UPLOAD_PATH (default doppler)
# The eigenray scenes need GPUSONAR_BELLHOP (gpu_job.sh: GPUSONAR_ORACLES=1). At 1e-3 a ping, n pings expect n / 1000
# false detections; the exact 95 % interval of a count at the budget spans a factor of 0.27 to 2.6 of it at 4000 pings
# (4 expected), 0.48 to 1.8 at 10 000, 0.71 to 1.4 at 40 000, and a zero count bounds the rate under 3.7 / n a ping
# (9.2e-4 at 4000). On this CPU a ping of that count took 0.86 s without the bank and 14.3 s with it (17 a beam); on the
# device the rows with the bank are expected to stop at their time limit first (the pings done are in the JSON).
# The exit status is the first failing sub-run's (124 for one stopped by its limit).
case "${1:-}" in -h|--help) sed -n '2,/^[^#]/{/^#/s/^# \{0,1\}//p}' "$0"; exit 0;; esac
if [ $# -ne 1 ] || [ "${1#-}" != "$1" ]; then
  echo "usage: tools/doppler_gpu_runs.sh <out-dir>   (tools/doppler_gpu_runs.sh --help)" >&2
  exit 2
fi
set -uo pipefail
set -f                                      # no globbing of the argument lists below (they are split on spaces)
out=$1
cd "$(dirname "$0")/.."
mkdir -p "$out"
out=$(cd "$out" && pwd)
cache="$out/cache"
runs=",${GPUSONAR_DOPPLER_RUNS:-tone,falsealarm,timing},"
be=${GPUSONAR_DOPPLER_BACKEND:-cuda}
quick=${GPUSONAR_DOPPLER_QUICK:-0}
py=${PYTHON:-python3}
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
[ -n "${GPUSONAR_BELLHOP:-}" ] || echo "doppler: GPUSONAR_BELLHOP is not set: the eigenray scenes will fail (set GPUSONAR_ORACLES=1 in the job)"
status=0

upload() {
  [ "${GPUSONAR_DOPPLER_UPLOAD_END_ONLY:-0}" = "1" ] && return 0
  if [ -n "${GPUSONAR_UPLOAD_REPO:-}" ]; then
    # The record cache stays behind: it is large and the JSON holds what was measured.
    hf upload "$GPUSONAR_UPLOAD_REPO" "$out" "${GPUSONAR_UPLOAD_PATH:-doppler}" --type dataset --exclude "cache/*" > /dev/null \
      || echo "doppler: upload failed"
  fi
}

run() {   # run <name> <limit> <command...>: logged, limited, its status kept
  local name=$1 limit=$2 rc
  shift 2
  echo "=== doppler $name (limit $limit): $*" | tee -a "$out/$name.log"
  timeout -k 60 "$limit" "$@" 2>&1 | tee -a "$out/$name.log"
  rc=${PIPESTATUS[0]}
  echo "=== doppler $name: exit $rc" | tee -a "$out/$name.log"
  [ "$rc" -eq 0 ] || [ "$status" -ne 0 ] || status=$rc
}

hfm12_args="--max-rate 8 --background 2"     # the scene's 6 pings; the bank to 8 m/s (45 hypotheses a beam at 1 s, 173 at 4 s)
deep12_args="--max-rate 8 --background 4"    # the scene's 6 pings, 4 target-free pings; the bank to 8 m/s
if [ "$quick" = "1" ]; then
  # Free field and no boundary reverberation (--set): the scenes' eigenray simulation takes more than half an hour a
  # ping on a CPU; this checks the plumbing and the outputs, it measures nothing.
  quick_set="--set fidelity=free_field --set reverberation=[]"
  tone_scene=popoto_12km_doppler; tone_args="--pings 2 --background 1 $quick_set"
  fa_args="--pings 3 --max-rates 1"
  trial_args="--rows 1 --repeats 1"; scenes="popoto_12km"; scene_args="--scene-pings 2 $quick_set"; engines="cpp"
  hfm12_args="--max-rate 0.3 --pings 1 --background 0 --engines cpp $quick_set"
  deep12_args="--max-rate 0.3 --pings 1 --background 1 --set fidelity=free_field --set reverberation=[] --set time_spread={}"
else
  tone_scene=flank_patrol_doppler_tone; tone_args="--background 4"
  fa_args="--pings ${GPUSONAR_DOPPLER_FA_PINGS:-4000} --max-rates 3 --max-seconds ${GPUSONAR_DOPPLER_FA_ROW_SECONDS:-780}"
  trial_args="--rows 1 3 --repeats 3"; scenes="flank_patrol popoto_far_mover popoto_12km"; scene_args="--scene-pings 3"; engines="cpp python"
fi

if [[ $runs == *,tone,* ]]; then
  # shellcheck disable=SC2086
  run tone "${GPUSONAR_DOPPLER_TIMEOUT_TONE:-80m}" "$py" tools/doppler_tone_eval.py "$tone_scene" $tone_args --backend "$be" \
      --sim-backend "$be" --cache "$cache" --json "$out/doppler_tone_eval.json" ${GPUSONAR_DOPPLER_TONE_ARGS:-}
  # D5: the same cached pings, the tracker taking the tone's range rate (the classes before -> after); no background.
  # shellcheck disable=SC2086
  run tone "${GPUSONAR_DOPPLER_TIMEOUT_TONE:-80m}" "$py" tools/doppler_tone_eval.py "$tone_scene" $tone_args --background 0 \
      --tracker-range-rate update --backend "$be" --sim-backend "$be" --cache "$cache" --json "$out/doppler_tone_eval_rate.json" \
      ${GPUSONAR_DOPPLER_TONE_ARGS:-}
  upload
fi
if [[ $runs == *,falsealarm,* ]]; then
  # shellcheck disable=SC2086
  run falsealarm "${GPUSONAR_DOPPLER_TIMEOUT_FALSEALARM:-30m}" "$py" tools/doppler_bank_threshold.py --at-default --sonar long_range \
      --combines off,cfar,max $fa_args --backend "$be" --json "$out/doppler_bank_at_default.json" ${GPUSONAR_DOPPLER_FA_ARGS:-}
  upload
fi
if [[ $runs == *,timing,* ]]; then
  # One limit for the whole sub-run: the calls in turn (one failing does not stop the rest), each its own JSON (every row
  # written as it is measured).
  timing() {
    local s e cached rc=0
    set -f
    # shellcheck disable=SC2086
    "$py" tools/live_chain_timing.py $trial_args --engine cpp python --doppler --doppler-combine off max cfar --backend "$be" \
        --json "$out/timing_trial.json" ${GPUSONAR_DOPPLER_TIMING_ARGS:-} || rc=$?
    for e in $engines; do                   # every scene with the C++ engine first, then the Python engine (records cached)
      for s in $scenes; do
        # D-256: popoto_12km's sonar sends a 2 s hyperbolic sweep, which the bank refuses: the bank's timing states the 1 s linear sweep
        lfm=""
        [ "$s" != popoto_12km ] || lfm="--set sonar_overrides.transmit.waveform.type=lfm --set sonar_overrides.transmit.waveform.source=null --set sonar_overrides.transmit.waveform.duration=1.0"
        # shellcheck disable=SC2086
        "$py" tools/live_chain_timing.py --scene "$s" $scene_args $lfm --repeats 1 --engine "$e" --doppler --doppler-combine off max cfar \
            --backend "$be" --sim-backend "$be" --cache "$cache" --json "$out/timing_${s}_$e.json" ${GPUSONAR_DOPPLER_TIMING_ARGS:-} || rc=$?
      done
    done
    # shellcheck disable=SC2086
    "$py" tools/live_chain_timing.py --scene popoto_12km_doppler $scene_args --repeats 1 --engine $engines --doppler-tone \
        --backend "$be" --sim-backend "$be" --cache "$cache" --json "$out/timing_popoto_12km_doppler.json" ${GPUSONAR_DOPPLER_TIMING_ARGS:-} || rc=$?
    set +f
    cached=$(ls "$cache"/flank_patrol_doppler_tone_scene_6_* 2> /dev/null | head -1)
    set -f
    if [ "$quick" != "1" ] && [ -n "$cached" ]; then
      # shellcheck disable=SC2086
      "$py" tools/live_chain_timing.py --scene flank_patrol_doppler_tone --scene-pings 6 --repeats 1 --engine $engines --doppler-tone \
          --backend "$be" --sim-backend "$be" --cache "$cache" --json "$out/timing_flank_patrol_doppler_tone.json" ${GPUSONAR_DOPPLER_TIMING_ARGS:-} || rc=$?
    else
      echo "doppler timing: flank_patrol_doppler_tone left out (no cached records of the tone run; its JSON has the cost a ping)"
    fi
    return "$rc"                            # a failed call does not stop the others; the last failure's status
  }
  export -f timing
  export py out be cache trial_args scenes scene_args engines quick
  run timing "${GPUSONAR_DOPPLER_TIMEOUT_TIMING:-40m}" bash -c timing
  upload
fi
if [[ $runs == *,ls12,* ]]; then
  # Not in the default runs: the large submerged class at 12 km (DOPPLER.md "Large submerged at 12 km"): the tone above
  # the band then the sweep in one ping, and alternating tone and sweep pings on the sweep-only scene. 58 minutes a
  # ping to simulate on a CPU.
  ls12() {
    local rc=0
    set -f
    # shellcheck disable=SC2086
    "$py" tools/doppler_tone_eval.py popoto_12km_large_submerged_tone --max-rate 8 --truth-at reflection --gate-range-m 100 \
        --background 4 --backend "$be" --sim-backend "$be" --cache "$cache" --json "$out/ls12_tone_train.json" ${GPUSONAR_DOPPLER_LS12_ARGS:-} || rc=$?
    # The same pings (the cache) with the grating-lobe notch off: the tone path as before the notch (DOPPLER.md GL).
    # shellcheck disable=SC2086
    "$py" tools/doppler_tone_eval.py popoto_12km_large_submerged_tone --max-rate 8 --truth-at reflection --gate-range-m 100 \
        --background 4 --backend "$be" --sim-backend "$be" --cache "$cache" --tone-lobe-notch off \
        --json "$out/ls12_tone_train_lobe_off.json" ${GPUSONAR_DOPPLER_LS12_ARGS:-} || rc=$?
    # shellcheck disable=SC2086
    "$py" tools/doppler_tone_eval.py popoto_12km_large_submerged --alternate 6.5e+3 --pings 12 --max-rate 8 --truth-at reflection \
        --gate-range-m 100 --backend "$be" --sim-backend "$be" --cache "$cache" --json "$out/ls12_tone_alternate12.json" ${GPUSONAR_DOPPLER_LS12_ARGS:-} || rc=$?
    # D5: both scenes again on the same cached pings, the tracker taking the tone's range rate (classes before -> after).
    # shellcheck disable=SC2086
    "$py" tools/doppler_tone_eval.py popoto_12km_large_submerged_tone --max-rate 8 --truth-at reflection --gate-range-m 100 \
        --background 0 --tracker-range-rate update --backend "$be" --sim-backend "$be" --cache "$cache" \
        --json "$out/ls12_tone_train_rate.json" ${GPUSONAR_DOPPLER_LS12_ARGS:-} || rc=$?
    # shellcheck disable=SC2086
    "$py" tools/doppler_tone_eval.py popoto_12km_large_submerged --alternate 6.5e+3 --pings 12 --max-rate 8 --truth-at reflection \
        --gate-range-m 100 --tracker-range-rate update --backend "$be" --sim-backend "$be" --cache "$cache" \
        --json "$out/ls12_tone_alternate12_rate.json" ${GPUSONAR_DOPPLER_LS12_ARGS:-} || rc=$?
    set +f
    return "$rc"
  }
  export -f ls12
  export py out be cache
  run ls12 "${GPUSONAR_DOPPLER_TIMEOUT_LS12:-110m}" bash -c ls12
  upload
fi
if [[ $runs == *,hfm12,* ]]; then
  # Not in the default runs: the hyperbolic sweep against the linear one at 12 km, plain filter and bank (DOPPLER.md "HFM").
  hfm12() {
    local rc=0 w="--set sonar_overrides.transmit.waveform"
    local hfm="$w.type=sampled $w.source=hfm" t4="$w.duration=4.0" eq="$w.source_level_db_rms=190.98"
    set -f
    one() {   # one <json name> <args...>
      local name=$1
      shift
      # shellcheck disable=SC2086
      "$py" tools/doppler_bank_eval.py popoto_12km_large_submerged $hfm12_args --truth-at reflection --gate-range-m 250 \
          --backend "$be" --sim-backend "$be" --cache "$cache" --json "$out/hfm12_$name.json" "$@" ${GPUSONAR_DOPPLER_HFM12_ARGS:-} || rc=$?
    }
    # D-256's baseline transmission (hyperbolic 2 s at 197 dB, plain filter) on this scene, which keeps its 1 s linear sweep
    # as the bank's scene: GPUSONAR_DOPPLER_HFM12_BASELINE=1 runs it first, =only runs it alone -> hfm12_baseline2_plain.json
    if [ -n "${GPUSONAR_DOPPLER_HFM12_BASELINE:-}" ]; then
      # shellcheck disable=SC2086
      one baseline2_plain --off-only $hfm $w.duration=2.0
      if [ "${GPUSONAR_DOPPLER_HFM12_BASELINE}" = only ]; then set +f; return "$rc"; fi
    fi
    # shellcheck disable=SC2086
    one hfm1_plain --off-only $hfm
    # shellcheck disable=SC2086
    one hfm4_plain --off-only $hfm $t4
    # shellcheck disable=SC2086
    one hfm4eq_plain --off-only $hfm $t4 $eq
    # shellcheck disable=SC2086
    one lfm4eq_plain --off-only $t4 $eq
    one lfm1_cfar --combine cfar
    # shellcheck disable=SC2086
    one lfm4_cfar --combine cfar $t4
    set +f
    return "$rc"
  }
  export -f hfm12
  export py out be cache hfm12_args
  run hfm12 "${GPUSONAR_DOPPLER_TIMEOUT_HFM12:-150m}" bash -c hfm12
  upload
fi
if [[ $runs == *,deep12,* ]]; then
  # Not in the default runs: the deep site at sea states 3 to 5, the baseline and the sea-state-5 alternate (D-255). One call a
  # case, each its own limit and its JSON uploaded at once: the plain cases first (the table's main rows arrive early), the
  # banks last, on the plain cases' cached records (the same --set list in the same order gives the same cache file).
  w="--set sonar_overrides.transmit.waveform"
  deep12_builds=${GPUSONAR_DOPPLER_DEEP12_BUILDS:-}       # opt-in (sonar-qr88): empty runs the scene's own sonar, as before
  deep12_seeds=${GPUSONAR_DOPPLER_DEEP12_SEEDS:-scene}     # with builds only: `scene` is the scene's own seed
  deep12_sonar_of() {   # the generated sonar of a build spec (buildspec.names), or a failure for an unknown build
    "$py" -c 'import sys; from gpusonar import buildspec as bs; print(bs.names(bs.load(sys.argv[1]))["sonar"])' "$1" 2> /dev/null
  }
  deep12_cases=${GPUSONAR_DOPPLER_DEEP12_CASES:-ss3_lfm1,ss5_lfm4p200,ss5_hfm4p200,ss5_lfm1,ss4_lfm1,ss4_lfm4p200,ss4_hfm4p200,ss3_lfm4p200,ss3_hfm4p200,ss3_hfm1,ss4_hfm1,ss5_hfm1,ss3_lfm1_cfar,ss5_lfm4p200_cfar,ss5_lfm1_cfar,ss4_lfm1_cfar,ss4_lfm4p200_cfar,ss3_lfm4p200_cfar}
  deep12_case() {   # deep12_case <case>: sets d12_engines, d12_mode, d12_sets for a case, or fails with a message (status 2)
    local case=$1 ss rest wave filt shape pulse level
    ss=${case%%_*}; rest=${case#*_}; wave=${rest%%_*}; filt=plain
    [ "$rest" = "${rest%_cfar}" ] || filt=cfar
    case "$ss" in ss3|ss4|ss5) ;; *) echo "deep12: unknown case $case (sea state ss3, ss4 or ss5)"; return 2;; esac
    # <lfm|hfm><seconds>[p<level dB>]: the pulse (default 1 s) and its rms level (default the shipped 197 dB); the --set list is
    # written in one order (duration, level, then the hyperbolic sweep's keys) so that a case's records are one cache file
    # (D-256: the shipped sonar is the hyperbolic 2 s sweep, so every case but `baseline` states its transmission whole, in
    # tools/deep12_eval.py parse_case's order: type, source, length, level; `baseline` sets nothing: the shipped sonar as it is)
    if [ "$wave" = baseline ]; then
      d12_sets=""
    elif [[ $wave =~ ^(lfm|hfm)([0-9]+)(p([0-9]+))?$ ]]; then
      shape=${BASH_REMATCH[1]}; pulse=${BASH_REMATCH[2]}; level=${BASH_REMATCH[4]:-197}
      if [ "$shape" = lfm ]; then d12_sets="$w.type=lfm $w.source=null"; else d12_sets="$w.type=sampled $w.source=hfm"; fi
      d12_sets="$d12_sets $w.duration=$pulse.0"
      [ "$level" = 197 ] || d12_sets="$d12_sets $w.source_level_db_rms=$level.0"
    else
      echo "deep12: unknown case $case (waveform <lfm|hfm><seconds>[p<level>], e.g. lfm1, hfm4p200)"; return 2
    fi
    d12_sets="--set environment.sea_state=${ss#ss} $d12_sets"
    if [ "$filt" = cfar ]; then
      case "$wave" in lfm[0-9]*) d12_mode="--combine cfar";; *) echo "deep12: $case: the bank takes a linear sweep only"; return 2;; esac
    else
      d12_mode="--off-only"
    fi
    d12_engines="--engines cpp"
    [ "$case" != ss3_baseline ] || d12_engines="--engines python cpp"     # the baseline's acceptance through both engines
  }
  deep12_chain=${GPUSONAR_DOPPLER_DEEP12_CHAIN:-}          # opt-in (sonar-esy9): `build`, the build's deployed chain
  deep12_arms=${GPUSONAR_DOPPLER_DEEP12_ARMS:-}            # opt-in (sonar-esy9): name[:arguments]|...
  case "$deep12_chain" in "" | build) ;; *) echo "deep12: GPUSONAR_DOPPLER_DEEP12_CHAIN=$deep12_chain (only: build)"; status=2; deep12_chain="";; esac
  d12_chain=(--chain-set 'elevation={}')                   # the defaults with the rows added in power; a build's deployed chain below
  deep12_one() {   # deep12_one <json> [--set ...]: one call of a case (deep12_case set its parts) under its own limit, then upload
    local json=$1
    shift
    # shellcheck disable=SC2086
    run deep12 "${GPUSONAR_DOPPLER_TIMEOUT_DEEP12:-45m}" "$py" tools/doppler_bank_eval.py popoto_12km_deep_sea_state_5 $deep12_args $d12_engines $d12_mode \
        --truth-at reflection --gate-range-m 250 "${d12_chain[@]}" --backend "$be" --sim-backend "$be" --cache "$cache" \
        "$@" $d12_sets --json "$json" ${GPUSONAR_DOPPLER_DEEP12_ARGS:-}
    upload
  }
  if [ -z "$deep12_builds" ]; then
    for case in ${deep12_cases//,/ }; do
      deep12_case "$case" || { [ "$status" -ne 0 ] || status=2; continue; }
      deep12_one "$out/deep12_$case.json"
    done
  else
    # Builds (sonar-qr88): every build at the first seed before any build at the next (the first seed's table arrives first);
    # an entry <build>:<case>+<case> runs those cases for that build instead of GPUSONAR_DOPPLER_DEEP12_CASES.
    for seed in ${deep12_seeds//,/ }; do
      seed_set=(); suffix=""
      [ "$seed" = scene ] || { seed_set=(--set "seed=$seed"); suffix="_s$seed"; }
      for entry in ${deep12_builds//,/ }; do
        build=${entry%%:*}; own=${deep12_cases//,/ }
        [ "$entry" = "$build" ] || { own=${entry#*:}; own=${own//+/ }; }
        sonar=$(deep12_sonar_of "$build") || { echo "deep12: unknown build $build (configs/builds/<build>.yaml)"; [ "$status" -ne 0 ] || status=2; continue; }
        mkdir -p "$out/builds/$build"
        [ "$deep12_chain" != build ] || d12_chain=(--chain-build "$build")
        for case in $own; do
          deep12_case "$case" || { [ "$status" -ne 0 ] || status=2; continue; }
          d12_sets="$d12_sets ${seed_set[*]}"
          if [ -z "$deep12_arms" ]; then
            deep12_one "$out/builds/$build/deep12_$case$suffix.json" --set "sonar=$sonar"
          else
            IFS='|' read -r -a arm_list <<< "$deep12_arms"
            for arm in "${arm_list[@]}"; do
              arm_name=${arm%%:*}; arm_args=""
              [ "$arm" = "$arm_name" ] || arm_args=${arm#*:}
              if [[ $arm_name == */* ]]; then                  # <build>/<name>: that build's arm only
                [ "${arm_name%%/*}" = "$build" ] || continue
                arm_name=${arm_name#*/}
              fi
              mkdir -p "$out/builds/$build/$arm_name"
              # shellcheck disable=SC2086
              deep12_one "$out/builds/$build/$arm_name/deep12_$case$suffix.json" --set "sonar=$sonar" $arm_args
            done
          fi
        done
      done
    done
  fi
fi
if [[ $runs == *,regen,* ]]; then
  # Not in the default runs: the outputs D-251 made stale (sonar-rar0), regenerated under their own names; nothing under docs/ is written.
  regen_parts=${GPUSONAR_DOPPLER_REGEN_PARTS:-bank,d3,ls,baseline,p12km}
  regen_quick=""
  [ "$quick" != "1" ] || regen_quick="--quick"
  for part in ${regen_parts//,/ }; do
    # shellcheck disable=SC2086
    run regen "${GPUSONAR_DOPPLER_TIMEOUT_REGEN:-60m}" "$py" tools/regen_stale.py run --parts "$part" --out "$out" --backend "$be" --cache "$cache" $regen_quick
    upload
  done
  run regen 10m "$py" tools/regen_stale.py merge --out "$out" --backend "$be" --tree "${GPUSONAR_DOPPLER_REGEN_TREE:-$(git rev-parse --short HEAD 2> /dev/null || echo unknown)}"
  upload
fi
if [ "${GPUSONAR_DOPPLER_UPLOAD_END_ONLY:-0}" = "1" ]; then
  GPUSONAR_DOPPLER_UPLOAD_END_ONLY=0 upload
fi
exit "$status"
