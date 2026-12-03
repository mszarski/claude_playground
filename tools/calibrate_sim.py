#!/usr/bin/env python3
"""Calibrate the simulator to real data (gpusonar/simcal.py). Writes scenario overrides.

  Forward-looking sonar log, raw element data as a container file of ping records:
    tools/calibrate_sim.py fls --log dive12.h5 --scenario fls_120k_transit --levels absolute
  Frames beamformed by another system (.npz, Blueprint .oculus, or SoundMetrics .aris):
    tools/calibrate_sim.py fls --frames dive12.npz --scenario fls_120k_transit --anchor boundary:0
    tools/calibrate_sim.py fls --oculus dive12.oculus --scenario my_oculus_dive --undo-tvg-spreading 20.0
    tools/calibrate_sim.py fls --aris dive12.aris --scenario my_aris_dive --display-db-span 80.0
  Sparse 1..N hydrophones (e.g. a 4-channel recorder in .h5 or .wav + sidecar .yaml), active or passive:
    tools/calibrate_sim.py hydrophones --wav rec4ch.wav --sidecar rec4ch.yaml --scenario popoto_trial_100m --out-overrides cal.yaml
    tools/calibrate_sim.py hydrophones --wav passive4ch.wav --sidecar rec4ch.yaml --scenario popoto_passive_moving_ships --passive --out-overrides cal.yaml
  A SAS image (.npy power, or a picture; --display-db MIN MAX if the picture is linear in dB):
    tools/calibrate_sim.py sas --image mosaic.png --pixel 0.03 --display-db -15 25

--scenario names the setting the data was taken in: the sonar, its depth and attitude, the
water depth, and which boundaries can scatter. Edit a copy to match the dive first.
Use --levels absolute only when the records carry true gains and the sonar config the true
source level and sensitivity; otherwise only differences between terms are meaningful.
--out / --out-overrides FILE.yaml writes the overrides; --plot FILE.png draws the fit.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from gpusonar import simcal  # noqa: E402
from gpusonar.config import load_scenario_config  # noqa: E402
from gpusonar.sources import make_source  # noqa: E402


def _plot_range_fit(cal, title: str, plot_path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    ax.plot(cal.ranges, cal.observed_db, color="#0b0b0b", lw=2.2, label="observed profile")
    ax.plot(cal.ranges, cal.fitted_db, color="#eb6834", lw=1.4, ls="--", label=f"fitted sum ({cal.fit_rms_db:.2f} dB RMS)")
    for (name, part), col in zip(cal.parts_db.items(), ("#2a78d6", "#1baf7a", "#eda100", "#8b5fd6")):
        ax.plot(cal.ranges, part, color=col, lw=1.2, label=name)
    ax.set_ylim(cal.observed_db.min() - 15, cal.observed_db.max() + 5)
    ax.set_xlabel("range (m)")
    ax.set_ylabel("power (dB)")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(title, loc="left", fontsize=10)
    fig.savefig(plot_path, dpi=110)
    plt.close(fig)


def _plot_passive_fit(cal, title: str, plot_path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    ax.semilogx(cal.frequencies_hz, cal.observed_psd_db, color="#0b0b0b", lw=1.8, label="total PSD")
    ax.semilogx(cal.frequencies_hz, cal.ambient_psd_db, color="#2a78d6", lw=1.5, label="ambient subspace PSD")
    ax.semilogx(
        cal.frequencies_hz,
        cal.fitted_psd_db,
        color="#eb6834",
        lw=1.4,
        ls="--",
        label=f"power-law fit ({cal.rms_residual_db:.2f} dB RMS)",
    )
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("PSD (dB re 1 uPa^2/Hz or sample units)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(title, loc="left", fontsize=10)
    fig.savefig(plot_path, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    f = sub.add_parser("fls", help="calibrate forward-looking sonar (.h5, .npz, .oculus, .aris)")
    f.add_argument("--log", help="HDF5 ping record container")
    f.add_argument("--frames", help="beamformed frames .npz (intensity, ranges, bearings_deg)")
    f.add_argument("--oculus", help="Blueprint Subsea .oculus binary log")
    f.add_argument("--aris", help="SoundMetrics ARIS .aris binary log")
    f.add_argument("--scenario", required=True)
    f.add_argument("--levels", choices=["absolute", "relative"], default=None)
    f.add_argument("--anchor", default="noise")
    f.add_argument("--input-scale", choices=["linear", "amplitude", "db", "uint8_db", "uint16_db"], default="linear")
    f.add_argument("--display-db-span", type=float, default=None, help="dB dynamic range for uint8_db / uint16_db / ARIS")
    f.add_argument("--undo-tvg-spreading", type=float, default=0.0, help="X in firmware X*log10(r) TVG to undo")
    f.add_argument("--undo-tvg-alpha-db-per-m", type=float, default=0.0, help="one-way alpha (dB/m) in firmware 2*alpha*r TVG to undo")
    f.add_argument("--ranges", type=float, nargs=3, metavar=("FIRST", "LAST", "STEP"), help="imaging grid for --log (m)")
    f.add_argument("--bearings", type=float, nargs=3, default=[-40.0, 40.0, 1.0], metavar=("FIRST", "LAST", "STEP"))
    f.add_argument("--max-pings", type=int, default=20)

    h = sub.add_parser("hydrophones", help="calibrate 1..N sparse hydrophones (.h5 or .wav + sidecar .yaml)")
    h.add_argument("--log", help="HDF5 ping record container")
    h.add_argument("--wav", help="multichannel .wav recording")
    h.add_argument("--sidecar", help="YAML sidecar describing elements/rx_positions, transmit, pings, gains")
    h.add_argument("--scenario", required=True)
    h.add_argument("--passive", action="store_true", help="passive ambient-noise + directional ship TDOA calibration")
    h.add_argument("--channels", default=None, help="comma-separated channel subset (e.g. 0,1,2,3)")
    h.add_argument("--levels", choices=["absolute", "relative"], default=None)
    h.add_argument("--anchor", default="noise")
    h.add_argument("--max-pings", type=int, default=20)
    h.add_argument("--pings", type=int, default=4, help="simulated pings per basis contribution")
    h.add_argument("--bins", type=int, default=80, help="range bins for active envelope fit")
    h.add_argument("--water-depth", type=float, default=None, help="override scenario water_depth_m (m)")
    h.add_argument("--fit-sound-speed", action="store_true", help="search sound speed around scenario nominal")
    h.add_argument("--noise-model-out", default=None, help="write fitted NoiseModel .h5 in --passive mode")
    h.add_argument("--out-diagnostics", default=None, help="write diagnostics JSON")

    fl = sub.add_parser("flank", help="calibrate 16..64+ ch horizontal flank array in [range, bearing] beam space")
    fl.add_argument("--log", required=True, help="HDF5 ping record container")
    fl.add_argument("--scenario", required=True)
    fl.add_argument("--channels", default=None, help="comma-separated channel subset")
    fl.add_argument("--n-beams", type=int, default=61)
    fl.add_argument("--fov-deg", type=float, default=120.0)
    fl.add_argument("--bins", type=int, default=48)
    fl.add_argument("--pings", type=int, default=2, help="simulated pings per basis contribution")
    fl.add_argument("--levels", choices=["absolute", "relative"], default="absolute")
    fl.add_argument("--anchor", default="noise")
    fl.add_argument("--out-diagnostics", default=None, help="write diagnostics JSON")

    s = sub.add_parser("sas", help="calibrate SAS texture and shadow depth from an image")
    s.add_argument("--image", required=True)
    s.add_argument("--pixel", type=float, nargs="+", required=True, help="metres: one number, or along and across track")
    s.add_argument("--display-db", type=float, nargs=2, metavar=("MIN", "MAX"))
    s.add_argument("--block", type=int, default=48)

    for p in (f, h, fl, s):
        p.add_argument("--out", "--out-overrides", dest="out", default=None, help="output scenario overrides YAML")
        p.add_argument("--plot", default=None, help="output diagnostic fit plot PNG")
    args = ap.parse_args(argv)

    if args.mode == "sas":
        if args.display_db:
            from PIL import Image
            grey = np.asarray(Image.open(args.image).convert("F"), dtype=float)
            image = simcal.from_display_db(grey, *args.display_db, grey_max=float(grey.max()))
        else:
            image = simcal.load_image(args.image)
        cal = simcal.calibrate_sas_image(image, args.pixel[0] if len(args.pixel) == 1 else tuple(args.pixel), block=args.block)
        print(cal.report())
        over = cal.overrides()
    elif args.mode == "flank":
        cal = simcal.calibrate_flank_beamspace(
            args.log,
            args.scenario,
            n_beams=args.n_beams,
            fov_deg=args.fov_deg,
            bins=args.bins,
            pings=args.pings,
            levels=args.levels,
            anchor=args.anchor,
            channels=args.channels,
        )
        print(cal.report())
        over = cal.overrides()
        if args.plot:
            _plot_range_fit(cal, f"{args.scenario}: {cal.n_channels}-ch flank beam-space calibration ({cal.levels})", args.plot)
        if args.out_diagnostics:
            Path(args.out_diagnostics).write_text(json.dumps(cal.diagnostics, indent=2), encoding="utf-8")
            print(f"diagnostics written to {args.out_diagnostics}")
    elif args.mode == "hydrophones":
        src_path = args.log or args.wav or args.sidecar
        if not src_path:
            ap.error("hydrophones mode requires --log, --wav, or --sidecar")
        if args.passive:
            cal = simcal.calibrate_passive_hydrophones(
                src_path,
                args.scenario,
                sidecar=args.sidecar if (args.wav or args.log) else None,
                channels=args.channels,
                levels=args.levels,
                noise_model_path=args.noise_model_out,
            )
            print(cal.report())
            over = cal.overrides()
            if args.plot:
                _plot_passive_fit(cal, f"{args.scenario}: passive hydrophone calibration ({cal.levels} levels)", args.plot)
        else:
            cal = simcal.calibrate_hydrophones(
                src_path,
                args.scenario,
                sidecar=args.sidecar if (args.wav or args.log) else None,
                channels=args.channels,
                levels=args.levels or "absolute",
                anchor=args.anchor,
                pings=args.pings,
                bins=args.bins,
                max_pings=args.max_pings,
                water_depth_m=args.water_depth,
                fit_sound_speed=args.fit_sound_speed,
            )
            print(cal.report())
            over = cal.overrides()
            if args.plot:
                _plot_range_fit(cal, f"{args.scenario}: {cal.n_channels}-hydrophone calibration ({cal.levels} levels)", args.plot)
        if args.out_diagnostics:
            Path(args.out_diagnostics).write_text(json.dumps(cal.diagnostics, indent=2), encoding="utf-8")
            print(f"diagnostics written to {args.out_diagnostics}")
    else:
        n_inputs = sum(bool(x) for x in (args.log, args.frames, args.oculus, args.aris))
        if n_inputs != 1:
            ap.error("fls mode requires exactly one of --log, --frames, --oculus, or --aris")
        cfg = load_scenario_config(args.scenario)
        bearings = np.radians(np.arange(args.bearings[0], args.bearings[1] + 0.5 * args.bearings[2], args.bearings[2]))
        need_tvg = (
            args.input_scale != "linear"
            or args.undo_tvg_spreading != 0.0
            or args.undo_tvg_alpha_db_per_m != 0.0
        )
        if args.oculus:
            vf = simcal.read_oculus_frames(args.oculus, max_frames=args.max_pings)
            obs = simcal.observe_tvg_corrected_frames(
                vf.frames,
                vf.r_edges_m,
                bearings_rad=vf.bearings_rad,
                input_scale="linear",
                undo_tvg_spreading=args.undo_tvg_spreading,
                undo_tvg_alpha_db_per_m=args.undo_tvg_alpha_db_per_m,
                levels=args.levels or "relative",
            )
        elif args.aris:
            span = args.display_db_span if args.display_db_span is not None else 80.0
            vf = simcal.read_aris_frames(args.aris, max_frames=args.max_pings, display_db_span=span)
            obs = simcal.observe_tvg_corrected_frames(
                vf.frames,
                vf.r_edges_m,
                bearings_rad=vf.bearings_rad,
                input_scale="linear",
                undo_tvg_spreading=args.undo_tvg_spreading,
                undo_tvg_alpha_db_per_m=args.undo_tvg_alpha_db_per_m,
                levels=args.levels or "relative",
            )
        elif args.frames:
            z = np.load(args.frames)
            b_rad = np.radians(z["bearings_deg"]) if "bearings_deg" in z else bearings
            r_in = z["r_edges_m"] if "r_edges_m" in z else z["ranges"]
            if need_tvg:
                obs = simcal.observe_tvg_corrected_frames(
                    z["intensity"],
                    r_in,
                    bearings_rad=b_rad,
                    input_scale=args.input_scale,
                    display_db_span=args.display_db_span,
                    undo_tvg_spreading=args.undo_tvg_spreading,
                    undo_tvg_alpha_db_per_m=args.undo_tvg_alpha_db_per_m,
                    levels=args.levels or "relative",
                )
            else:
                obs = simcal.observe_frames(z["intensity"], r_in, b_rad, levels=args.levels or "relative")
        else:
            with make_source({"type": "container", "path": args.log}) as src:
                records = [r for _, r in zip(range(args.max_pings), src)]
            if args.ranges:
                ranges = np.arange(*args.ranges)
            else:
                rec, c = records[0], records[0].environment.sound_speed
                r0 = 0.5 * c * rec.samples.start_time + 1.0
                r1 = 0.5 * c * (rec.samples.start_time + rec.samples.n_samples / rec.samples.sample_rate - rec.transmit.waveform.duration) - 1.0
                ranges = np.linspace(r0, r1, 120 * 36)
            obs = simcal.observe_records(records, ranges[:len(ranges) // 120 * 120], bearings, levels=args.levels or "absolute")
        cal = simcal.calibrate_fls(obs, cfg, anchor=args.anchor)
        print(cal.report())
        over = cal.overrides()
        if args.plot:
            _plot_range_fit(cal, f"{args.scenario}: simulated contributions fitted to the log ({cal.levels} levels)", args.plot)
    if args.out:
        Path(args.out).write_text(simcal.format_overrides_yaml(over), encoding="utf-8")
        print(f"overrides written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
