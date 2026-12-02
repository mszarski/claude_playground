"""The flank stream through NVIDIA Holoscan Sensor Bridge (gpusonar/sources/hsb.py): framing and
frame handling everywhere; the loopback through Sensor Bridge's emulator and its Linux receiver
operator where Sensor Bridge is built (tools/build_hsb.sh) and a CUDA device exists."""

import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
import pytest

import gpusonar as gs
from gpusonar.live import LiveChain
from gpusonar.sources import hsb
from gpusonar.sources.flank_stream import decode_block
from test_live import CHAIN, INTERVAL, N, OVERRIDES, copies, pings  # noqa: F401  (pings is a fixture)

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "sonar_live_hsb.py"
FRAME = 400                        # samples per frame: 6.25 ms, 38,528 bytes
LEAD = 1.0                         # s of stream before the first transmit


def assemble(frames, **options):
    receiver = hsb.FrameReceiver("flank_32", OVERRIDES, **options)
    return [r for f in frames for r in receiver.take(f)], receiver


def test_frames_are_all_one_size_and_hold_the_pings(pings):
    stream = hsb.FrameStream(pings, FRAME, lead_seconds=LEAD)
    frames = list(stream)
    assert len(frames) == stream.n_frames and {len(f) for f in frames} == {hsb.frame_bytes(32, FRAME)} == {38528}
    assert len(frames[0]) % 128 == 0
    heads = [decode_block(f) for f in frames]
    assert [h["sample_index"] for h in heads] == [k * FRAME for k in range(len(frames))]      # continuous, tail padded
    assert heads[0]["tx_sample"] == -1 and heads[-1]["ping_index"] == N - 1
    assert heads[-1]["n_samples"] == FRAME and not heads[-1]["counts"][-1].any()
    records, receiver = assemble(frames, frame_samples=FRAME)
    assert len(records) == N and receiver.stats()["dropped_pings"] == 0 and receiver.stats()["lost_samples"] == 0
    lsb = pings[0].metadata.adc_full_scale / 2**23
    for got, want in zip(records, pings):
        assert got.samples.array.shape == want.samples.array.shape
        assert np.abs(got.samples.array - want.samples.array).max() <= 0.5 * lsb * (1 + 1e-6)   # the 24-bit quantisation
        assert got.metadata.sequence == want.metadata.sequence
        # Records that start at time zero come out later by the lead; the spacing is the pings'.
        assert got.transmit.time_ns - records[0].transmit.time_ns == want.transmit.time_ns - pings[0].transmit.time_ns
    assert records[0].transmit.time_ns == int(LEAD * 1e9)
    # With an epoch to count from, the times are the records' own.
    late = copies(pings)
    for r in late:
        t = r.transmit
        t.time_ns += 1_700_000_000_000_000_000
        r.transmit = t
    again, _ = assemble(hsb.frames_from_records(late, FRAME, lead_seconds=LEAD))
    assert [r.transmit.time_ns for r in again] == [r.transmit.time_ns for r in late]
    # A second pass over the same stream gives the same bytes; idle frames continue it.
    assert list(stream)[7] == frames[7]
    idle = decode_block(next(stream.idle()))
    assert idle["sample_index"] == len(frames) * FRAME and not idle["counts"].any()


def test_frame_sizes_the_data_plane_cannot_carry_are_refused(pings):
    with pytest.raises(ValueError, match="multiple of 128"):
        hsb.frame_bytes(32, 1601)
    with pytest.raises(ValueError, match="shorter frames"):          # the window opens 8533 samples after the transmit
        hsb.FrameStream(pings, 12800, lead_seconds=0.05)
    with pytest.raises(ValueError, match="before the receive window"):
        hsb.FrameStream(pings, FRAME, ping_interval=0.2)
    assert hsb.FrameStream(pings, 6400).frame_bytes == 614528        # the size the stream's notes name


def test_a_dropped_frame_drops_exactly_the_ping_it_cuts(pings):
    stream = hsb.FrameStream(pings, FRAME, lead_seconds=LEAD)
    frames = list(stream)
    window = stream.tx[2] + stream.window_start + stream.window_length // 2
    cut = window // FRAME                                            # a frame in the middle of ping 2's window
    meta = [{"frame_number": k, "frame_bytes_received": len(f), "packets_dropped": 0} for k, f in enumerate(frames)]
    # Lost outright (the receiver's queue overflowed, or its last packet was lost).
    receiver = hsb.FrameReceiver("flank_32", OVERRIDES, frame_samples=FRAME)
    got = [r for k, f in enumerate(frames) if k != cut for r in receiver.take(f, meta[k])]
    s = receiver.stats()
    assert [r.metadata.sequence for r in got] == [0, 1, 3, 4, 5]
    assert (s["frames_lost"], s["dropped_pings"], s["lost_samples"], s["frames"]) == (1, 1, FRAME, len(frames) - 1)
    lsb = pings[0].metadata.adc_full_scale / 2**23
    assert np.abs(got[2].samples.array - pings[3].samples.array).max() <= 0.5 * lsb * (1 + 1e-6)
    # Arrived with packets missing: not used, same result.
    receiver = hsb.FrameReceiver("flank_32", OVERRIDES, frame_samples=FRAME)
    got = []
    for k, f in enumerate(frames):
        m = dict(meta[k], packets_dropped=3 if k >= cut else 0)
        if k == cut:
            f = f[:4096] + b"\xff" * 4096 + f[8192:]
            m["frame_bytes_received"] = len(f) - 4096
        got += receiver.take(f, m)
    s = receiver.stats()
    assert [r.metadata.sequence for r in got] == [0, 1, 3, 4, 5]
    assert (s["frames_damaged"], s["frames_lost"], s["dropped_pings"], s["packets_dropped"]) == (1, 0, 1, 3)
    # A frame between pings costs nothing but is counted; a repeated frame is ignored.
    receiver = hsb.FrameReceiver("flank_32", OVERRIDES, frame_samples=FRAME)
    quiet = (stream.tx[1] - 100) // FRAME
    got = []
    for k, f in enumerate(frames):
        if k != quiet:
            got += receiver.take(f, meta[k])
            if k == cut:
                got += receiver.take(f, meta[k])
    s = receiver.stats()
    assert len(got) == N and (s["frames_lost"], s["frames_repeated"], s["dropped_pings"]) == (1, 1, 0)
    # A receiver that joins late starts counting at the frame it first sees.
    receiver = hsb.FrameReceiver("flank_32", OVERRIDES, frame_samples=FRAME)
    got = [r for k, f in enumerate(frames) if k >= 20 for r in receiver.take(f, meta[k])]
    assert len(got) == N and receiver.stats()["first_frame_number"] == 20 and receiver.stats()["frames_lost"] == 0
    # Something that is not a frame of this stream.
    assert receiver.take(b"\0" * len(frames[0]), None) == [] and receiver.take(frames[0][:-128], None) == []
    assert receiver.stats()["bad_frames"] == 2


def damage(frame, metadata):
    """A frame that arrived with one 4096-byte stretch of packets missing, as LinuxReceiverOp gives it."""
    return frame[:4096] + b"\xff" * 4096 + frame[8192:], dict(metadata, frame_bytes_received=len(frame) - 4096)


def test_a_damaged_frames_number_is_reported_wherever_it_lies(pings):
    """sonar-h0e: `damaged_frames` names each damaged frame's number, one at the start of the stream (frame 3, just
    after a gap of two frames that never arrived) and one later between pings alike; a damaged frame without a number
    is counted but not named. `trouble_frames` keeps its meaning (a damaged frame is listed there too)."""
    stream = hsb.FrameStream(pings, FRAME, lead_seconds=LEAD)
    frames = list(stream)
    quiet = (stream.tx[2] - 100) // FRAME                            # between ping 1's window and ping 2's transmit
    meta = [{"frame_number": k, "frame_bytes_received": len(f), "packets_dropped": 0} for k, f in enumerate(frames)]
    receiver = hsb.FrameReceiver("flank_32", OVERRIDES, frame_samples=FRAME)
    got = []
    for k, f in enumerate(frames):
        if k in (1, 2):
            continue                                                  # never arrived
        got += receiver.take(*(damage(f, meta[k]) if k in (3, quiet) else (f, meta[k])))
    s = receiver.stats()
    assert len(got) == N and s["dropped_pings"] == 0                  # neither frame lies in a ping's window
    assert (s["frames_damaged"], s["damaged_frames"], s["frames_lost"]) == (2, [3, quiet], 2)
    assert 3 in s["trouble_frames"] and quiet in s["trouble_frames"]
    # Without a frame number: counted, not named.
    receiver = hsb.FrameReceiver("flank_32", OVERRIDES, frame_samples=FRAME)
    for k, f in enumerate(frames):
        f, m = damage(f, meta[k]) if k == quiet else (f, meta[k])
        receiver.take(f, {key: v for key, v in m.items() if key != "frame_number"})
    s = receiver.stats()
    assert (s["frames_damaged"], s["damaged_frames"]) == (1, [])


def test_damaged_frames_keep_the_first_sixteen(pings):
    """sonar-h0e: `damaged_frames` holds the first 16 damaged frames' numbers; `frames_damaged` counts them all, so a
    count above the list's length says some number is not known."""
    stream = hsb.FrameStream(pings, FRAME, lead_seconds=LEAD)
    frames = list(stream)
    hit = [2 + 2 * j for j in range(20)]                             # 20 damaged frames in the lead, every other one
    assert hit[-1] * FRAME < stream.tx[0]
    receiver = hsb.FrameReceiver("flank_32", OVERRIDES, frame_samples=FRAME)
    got = []
    for k, f in enumerate(frames):
        m = {"frame_number": k, "frame_bytes_received": len(f), "packets_dropped": 0}
        got += receiver.take(*(damage(f, m) if k in hit else (f, m)))
    s = receiver.stats()
    assert len(got) == N and (s["frames_damaged"], s["damaged_frames"], s["frames_lost"]) == (20, hit[:16], 0)


def test_receive_stops_when_its_pings_are_accounted_for_or_the_stream_is_quiet():
    """ReceiveStop (sonar-dkb): the stop rule of the receive application, with a stand-in clock."""
    now = [0.0]
    clock = lambda: now[0]                                                   # noqa: E731
    rule = hsb.ReceiveStop(n_pings=6, idle_timeout=15.0, clock=clock)
    assert rule.check(0, 0, 0) is None
    now[0] = 14.0
    assert rule.check(0, 0, 0) is None                                       # quiet, but not for 15 s yet
    now[0] = 15.5
    assert rule.check(0, 0, 0) == "idle"                                     # a stream that never started
    # All six reported: stop at once.
    rule = hsb.ReceiveStop(6, 15.0, clock=clock)
    assert rule.check(5, 0, 100) is None and rule.check(6, 0, 101) == "pings" and rule.reason == "pings"
    # One ping lost whole, the other five reported: accounted for, stop without waiting for the idle timeout.
    rule = hsb.ReceiveStop(6, 15.0, clock=clock)
    assert rule.check(5, 1, 102) == "pings"
    # The last ping lost (so never counted as dropped) and the stream stopped early: the idle timeout stops it,
    # counted from the last frame heard, not from the start.
    now[0] = 100.0
    rule = hsb.ReceiveStop(6, 15.0, clock=clock)
    for k in range(50):
        now[0] += 0.25
        assert rule.check(min(5, k // 8), 0, 10 * k) is None                # frames keep coming
    t_last = now[0]
    while rule.check(5, 0, 490) is None:
        now[0] += 0.25
    assert rule.reason == "idle" and 15.0 < now[0] - t_last <= 15.25
    # Without a count only the idle rule stops; without an idle timeout only the count does.
    rule = hsb.ReceiveStop(None, 15.0, clock=clock)
    assert rule.check(10**6, 0, 1) is None
    rule = hsb.ReceiveStop(6, None, clock=clock)
    now[0] += 10**6
    assert rule.check(0, 0, 1) is None and rule.check(6, 0, 1) == "pings"
    # What the tool says when it stopped short (and exits with status 3); nothing when it did not.
    stats = {"reports": 5, "stopped": "idle", "dropped_pings": 0, "pings_discarded_at_stop": 0, "frames_lost": 16,
             "frames_damaged": 0, "lost_samples": 6400, "frames": 1980}
    assert hsb.stopped_short(dict(stats, reports=6), 6) is None and hsb.stopped_short(stats, None) is None
    said = hsb.stopped_short(stats, 6)
    assert said.startswith("stopped short (idle): 5 of 6 pings reported") and "frames lost 16" in said


STAND_IN_RECEIVER = r"""
# A HsbLiveApp with Sensor Bridge's receiver operator replaced by a stand-in that behaves as LinuxReceiverOp
# does in its two modes (use_frame_ready_condition, Sensor Bridge 2.7.0 base_receiver_op.cpp): an asynchronous
# condition set by a feeding thread per frame, or a compute that waits for a frame for at most 1 s.
import json, queue, sys, threading, time, types
import numpy as np
import holoscan
from holoscan.conditions import AsynchronousCondition, AsynchronousEventState
sys.path.insert(0, sys.argv[1])
from test_hsb import CHAIN, FRAME, LEAD, OVERRIDES, copies
from test_live import pings
from gpusonar.live import LiveChain
from gpusonar.sources import hsb

records = pings.__wrapped__()
stream = hsb.FrameStream(copies(records), FRAME, lead_seconds=LEAD)
frames = list(stream)
last = int(sys.argv[2])                    # frames from this one on are never sent: the stream stops early
period = 0.0005

class StandInReceiverOp(hsb.Operator):
    def __init__(self, fragment, *args, ready=None, **kwargs):
        self.ready, self.q, self.k = ready, queue.Queue(), 0
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec):
        spec.output("output")

    def start(self):
        def feed():
            for k in range(min(last, len(frames))):
                time.sleep(period)
                self.q.put(k)
                if self.ready is not None:
                    self.ready.event_state = AsynchronousEventState.EVENT_DONE
        threading.Thread(target=feed, daemon=True).start()

    def compute(self, op_input, op_output, context):
        try:
            k = self.q.get(timeout=0 if self.ready is not None else 1.0)
        except queue.Empty:
            return
        if self.ready is not None:
            self.ready.event_state = AsynchronousEventState.EVENT_WAITING
            if not self.q.empty():
                self.ready.event_state = AsynchronousEventState.EVENT_DONE
        self.metadata["frame_number"] = k
        self.metadata["frame_bytes_received"] = len(frames[k])
        self.metadata["packets_dropped"] = 0
        op_output.emit({"": holoscan.as_tensor(np.frombuffer(frames[k], dtype=np.uint8).copy())}, "output")

def linux_receiver_op(fragment, *conditions, name, use_frame_ready_condition=True, **kwargs):
    ready = AsynchronousCondition(fragment, name="frame_ready") if use_frame_ready_condition else None
    return StandInReceiverOp(fragment, *conditions, *([ready] if ready is not None else []), ready=ready, name=name)

sys.modules["hololink"] = types.SimpleNamespace(operators=types.SimpleNamespace(LinuxReceiverOp=linux_receiver_op))
receiver = hsb.FrameReceiver("flank_32", OVERRIDES, frame_samples=FRAME)
t0 = time.monotonic()
with LiveChain(CHAIN) as chain:
    app = hsb.HsbLiveApp(chain, receiver, None, types.SimpleNamespace(context=0), receiver.frame_bytes, n_pings=len(records),
                         idle_timeout=1.0)
    app.run()
receiver.finish(keep=False)
stats = dict(receiver.stats(), reports=len(app.chain_op.reports), stopped=app.stop_reason or "ended")
print("RESULT " + json.dumps({"seconds": time.monotonic() - t0, "stats": stats,
                              "short": hsb.stopped_short(stats, len(records)), "tx": [int(t) for t in stream.tx]}))
"""


@pytest.mark.parametrize("cut_ping", [None, 5, 3])
def test_receive_application_stops_when_the_stream_ends_early(pings, cut_ping):
    """sonar-dkb: the receive application ends, and says what it lost, when fewer than n_pings pings arrive.
    Holoscan's runtime and our operators behind a stand-in for Sensor Bridge's receiver operator (no
    Sensor Bridge, no GPU); the stream stops before ping `cut_ping`'s window (None: nothing is cut). Before
    the fix the application waited for ever once frames stopped: the receiver operator's asynchronous
    condition is looked at again only when a frame sets it."""
    if hsb.Operator is None:
        pytest.skip("Holoscan SDK not usable here")
    stream = hsb.FrameStream(copies(pings), FRAME, lead_seconds=LEAD)
    n_frames = len(list(stream))
    last = n_frames if cut_ping is None else (stream.tx[cut_ping] + stream.window_start) // FRAME
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "python"), os.environ.get("PYTHONPATH", "")]))
    try:
        out = subprocess.run([sys.executable, "-c", STAND_IN_RECEIVER, str(ROOT / "tests" / "python"), str(last)],
                             capture_output=True, text=True, env=env, timeout=240)
    except subprocess.TimeoutExpired:
        pytest.fail("the receive application did not end within 240 s after its stream stopped")
    assert out.returncode == 0, out.stderr[-3000:]
    got = json.loads([ln for ln in out.stdout.splitlines() if ln.startswith("RESULT ")][-1][7:])
    stats = got["stats"]
    print("stand-in receive:", got)
    if cut_ping is None:
        assert stats["stopped"] == "pings" and stats["reports"] == N and got["short"] is None
    else:
        assert stats["stopped"] == "idle" and stats["reports"] == cut_ping
        # The pings never heard are not counted anywhere (nothing after them names them); what was heard is.
        assert stats["pings"] + stats["dropped_pings"] + stats["pings_discarded_at_stop"] == cut_ping
        assert got["short"].startswith(f"stopped short (idle): {cut_ping} of {N} pings reported")


class FakeTensor:
    """What a host-memory tensor looks like to numpy."""

    def __init__(self, data):
        self._a = np.frombuffer(data, dtype=np.uint8)
        self.shape = self._a.shape

    @property
    def __array_interface__(self):
        return self._a.__array_interface__


class FakeCuda:
    """Stands in for the driver: 'device addresses' are indices into a list of buffers."""

    def __init__(self):
        self.buffers = []
        self.copies = 0

    def tensor(self, data):
        self.buffers.append(np.frombuffer(data, dtype=np.uint8))
        handle = len(self.buffers) - 1
        return type("GpuTensor", (), {"__cuda_array_interface__": {"data": (handle, False), "shape": (len(data),),
                                                                   "typestr": "|u1", "version": 3}})()

    def to_host(self, pointer, size):
        self.copies += 1
        return self.buffers[pointer][:size].copy()


def test_receiver_messages_become_ping_records(pings):
    """The operator's frame handling, on messages shaped like the receiver operator's: a map with
    one unnamed uint8 tensor (GPU memory on the real path), and metadata beside it."""
    frames = list(hsb.frames_from_records(pings[:2], FRAME, lead_seconds=0.1))
    cuda = FakeCuda()
    receiver = hsb.FrameReceiver("flank_32", OVERRIDES, frame_samples=FRAME)
    records = []
    for k, f in enumerate(frames):
        message = {"": cuda.tensor(f)} if k % 2 else {"": FakeTensor(f)}
        host = hsb.frame_to_host(message, cuda)
        assert host.dtype == np.uint8 and host.shape == (len(f),)
        records += receiver.take(host, {"frame_number": 100 + k, "frame_bytes_received": len(f), "packets_dropped": 0})
    assert cuda.copies == len(frames) // 2 and len(records) == 2 and receiver.stats()["frames_lost"] == 0
    lsb = pings[0].metadata.adc_full_scale / 2**23
    assert np.abs(records[1].samples.array - pings[1].samples.array).max() <= 0.5 * lsb * (1 + 1e-6)
    assert np.array_equal(hsb.frame_to_host(FakeTensor(frames[3])), np.frombuffer(frames[3], dtype=np.uint8))
    with pytest.raises(RuntimeError, match="GPU memory"):
        hsb.frame_to_host({"": cuda.tensor(frames[0])}, None)
    # The assembled records run through the chain like any others.
    with LiveChain(CHAIN) as chain:
        report = chain.process(records[0])
    assert len(report["detections"]) >= 2 and any(abs(d["range_m"] - 250.0) < 15.0 for d in report["detections"])


def test_cuda_driver_copies_a_frame_from_device_memory():
    if not hsb.CudaDriver.available():
        pytest.skip("no CUDA device")
    import ctypes
    cuda = hsb.CudaDriver()
    lib = cuda._lib
    data = np.random.default_rng(4).integers(0, 256, hsb.frame_bytes(32, FRAME), dtype=np.uint8)
    lib.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    lib.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
    lib.cuMemFree_v2.argtypes = [ctypes.c_uint64]
    pointer = ctypes.c_uint64()
    assert lib.cuCtxSetCurrent(cuda.context) == 0 and lib.cuMemAlloc_v2(ctypes.byref(pointer), data.size) == 0
    try:
        assert lib.cuMemcpyHtoD_v2(pointer.value, data.ctypes.data, data.size) == 0
        tensor = type("GpuTensor", (), {"__cuda_array_interface__": {"data": (pointer.value, False), "shape": (data.size,),
                                                                     "typestr": "|u1", "version": 3}})()
        assert np.array_equal(hsb.frame_to_host({"": tensor}, cuda), data)
    finally:
        lib.cuMemFree_v2(pointer.value)
        cuda.release()


@pytest.mark.parametrize("engine", ["python", "cpp"])
def test_operators_in_a_holoscan_application_behind_a_stand_in_receiver(pings, engine):
    """HsbFramesToPingsOp and LiveChainOp inside the Holoscan runtime, fed by an operator that emits
    what the receiver operator does (a map with one unnamed uint8 tensor, metadata beside it) from
    host memory. Everything of the Sensor Bridge path except Sensor Bridge; the chain in either engine
    (engine cpp: sonar-8rj)."""
    if hsb.Operator is None:
        pytest.skip("Holoscan SDK not usable here")
    import holoscan
    from holoscan.conditions import CountCondition
    frames = list(hsb.frames_from_records(copies(pings), FRAME, lead_seconds=LEAD))
    chain_cfg = dict(CHAIN, engine=engine)
    cut = (2 * int(INTERVAL * 64000) + int(LEAD * 64000) + 30000) // FRAME        # inside ping 2's window

    class StandInReceiverOp(hsb.Operator):
        def __init__(self, fragment, *args, drop=(), **kwargs):
            self.k, self.drop = 0, set(drop)
            super().__init__(fragment, *args, **kwargs)

        def setup(self, spec):
            spec.output("output")

        def compute(self, op_input, op_output, context):
            while self.k in self.drop:
                self.k += 1
            frame = np.frombuffer(frames[self.k], dtype=np.uint8).copy()
            self.metadata["frame_number"] = self.k
            self.metadata["frame_bytes_received"] = frame.size
            self.metadata["packets_dropped"] = 0
            self.k += 1
            op_output.emit({"": holoscan.as_tensor(frame)}, "output")

    class App(hsb.Application):
        def __init__(self, chain, drop=()):
            self.chain, self.drop = chain, drop
            self.receiver = hsb.FrameReceiver("flank_32", OVERRIDES, frame_samples=FRAME)
            super().__init__()

        def compose(self):
            rx = StandInReceiverOp(self, CountCondition(self, len(frames) - len(self.drop)), drop=self.drop, name="receiver")
            self.frames_op = hsb.HsbFramesToPingsOp(self, receiver=self.receiver, name="frames_to_pings")
            self.chain_op = hsb.LiveChainOp(self, chain=self.chain, name="chain")
            self.add_flow(rx, self.frames_op, {("output", "input")})
            self.add_flow(self.frames_op, self.chain_op, {("ping", "ping")})

    with LiveChain(chain_cfg) as chain:
        direct = chain.run(hsb.records_from_frames(frames, "flank_32", OVERRIDES))
    with LiveChain(chain_cfg) as chain:
        app = App(chain)
        app.run()
    got, stats = app.chain_op.reports, app.receiver.stats()
    print("stand-in receiver:", stats, "metadata seen:", app.frames_op.last_metadata)
    assert stats["frames"] == len(frames) and stats["pings"] == N and stats["frames_lost"] == 0
    assert app.frames_op.last_metadata.get("frame_number") == len(frames) - 1     # the metadata travels with the frame
    strip = lambda r: {k: v for k, v in r.items() if k != "processing_seconds"}   # noqa: E731
    assert [strip(r) for r in got] == [strip(r) for r in direct]                  # the same records, so the same reports
    # A frame that never arrives costs the ping it cuts and nothing else.
    with LiveChain(chain_cfg) as chain:
        app = App(chain, drop=(cut,))
        app.run()
    stats = app.receiver.stats()
    assert [r["sequence"] for r in app.chain_op.reports] == [0, 1, 3, 4, 5]
    assert (stats["frames_lost"], stats["dropped_pings"]) == (1, 1)


def test_tool_arguments(tmp_path, pings):
    """The tool's two roles parse, and `receive` resolves the sonar, chain and outputs without Sensor Bridge."""
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import sonar_live_hsb as tool
    finally:
        sys.path.pop(0)
    a = tool.parse(["serve", "--scenario", "flank_patrol", "--pace", "2", "--frame-samples", "800"])
    assert (a.role, a.scenario, a.ip, a.pace, a.frame_samples) == ("serve", "flank_patrol", "127.0.0.1", 2.0, 800)
    a = tool.parse(["receive", str(ROOT / "configs/deploy/popoto_vehicle.yaml"), "--pings", "4", "--report", "r.jsonl",
                    "--chain", '{"min_snr_db": 11.0}', "--engine", "cpp"])
    plan = tool.receive_plan(a)
    assert plan["sonar"] == "popoto_long_range" and plan["chain"]["min_snr_db"] == 11.0 and plan["chain"]["engine"] == "cpp"
    assert plan["chain"]["bearings_deg"] == [-60.0, 60.0, 0.5] and plan["report"] == "r.jsonl"
    assert plan["nav"] == {"port": 5702, "lever_arm_m": [0.0, 0.0, 0.0], "mount_rpy_deg": [0.0, 0.0, 0.0]}
    assert tool.parse(["serve", "--scenario", "flank_patrol"]).hold == 0.0                  # off by default
    assert tool.parse(["serve", "--scenario", "flank_patrol", "--hold", "30"]).hold == 30.0
    assert tool.parse(["receive", "--sonar", "flank_32"]).chain_omp_threads is None      # off by default: OpenMP as it is
    assert tool.parse(["receive", "--sonar", "flank_32", "--chain-omp-threads", "4"]).chain_omp_threads == 4
    for bad in ("0", "-2", "x"):
        with pytest.raises(SystemExit):
            tool.parse(["receive", "--sonar", "flank_32", "--chain-omp-threads", bad])
    # How long receive looks for the board (sonar-8rj): 30 s by default, as before; longer for a board that comes up
    # late, such as serve --scenario still simulating its pings.
    assert tool.parse(["receive", "--sonar", "flank_32"]).find_timeout == 30.0
    assert tool.parse(["receive", "--sonar", "flank_32", "--find-timeout", "600"]).find_timeout == 600.0
    for bad in ("0", "-1", "x"):
        with pytest.raises(SystemExit):
            tool.parse(["receive", "--sonar", "flank_32", "--find-timeout", bad])
    a = tool.parse(["receive", "--sonar", "flank_32", "--sonar-overrides", json.dumps(OVERRIDES), "--chain", json.dumps(CHAIN),
                    "--recording", str(tmp_path / "rec.h5")])
    plan = tool.receive_plan(a)
    assert plan["sonar_overrides"] == OVERRIDES and plan["chain"] == CHAIN and plan["nav"] is None and plan["report"] is None
    with pytest.raises(SystemExit):
        tool.parse(["serve"])                                         # nothing to send
    with pytest.raises(SystemExit):
        tool.receive_plan(tool.parse(["receive"]))                    # no sonar named
    w = gs.RecordWriter(str(tmp_path / "pings.h5"))
    for r in copies(pings[:2]):
        w.write(r)
    w.close()
    records, interval = tool.serve_records(tool.parse(["serve", "--replay", str(tmp_path / "pings.h5")]))
    assert len(records) == 2 and interval is None and hsb.FrameStream(records, FRAME).tx[1] == int(INTERVAL * 64000)


def test_receive_passes_its_options_to_the_receiver(monkeypatch, capsys):
    """`receive` hands --find-timeout (sonar-8rj) and the chain's engine to run_receiver, without Sensor Bridge."""
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import sonar_live_hsb as tool
    finally:
        sys.path.pop(0)
    seen = {}

    def fake_run_receiver(chain, sonar, sonar_overrides, **options):
        seen.update(options, sonar=sonar, engine=chain.cfg["engine"])
        return [], {"reports": 0, "stopped": "idle"}
    monkeypatch.setattr(hsb, "run_receiver", fake_run_receiver)
    for argv, find, engine in ((["--find-timeout", "600", "--engine", "cpp"], 600.0, "cpp"), ([], 30.0, "python")):
        seen.clear()
        assert tool.main(["receive", "--sonar", "flank_32", "--chain", json.dumps(CHAIN), "--quiet", *argv]) == 0
        assert (seen["find_timeout"], seen["engine"], seen["sonar"]) == (find, engine, "flank_32")
    assert '"stopped": "idle"' in capsys.readouterr().out


def test_receive_builds_its_navigation_as_sonar_live_does(monkeypatch, tmp_path):
    """`receive` takes every key of the deployment file's `nav` section, as tools/sonar_live.py does
    (NavListener.from_config), and refuses one it does not know before it looks for the board (sonar-plk). Before, it
    passed on port, host, static, lever arm and mount only: water_depth, keep_s, surface_z and the rest were dropped
    without a word."""
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import sonar_live_hsb as tool
    finally:
        sys.path.pop(0)
    seen = {}

    def fake_run_receiver(chain, sonar, sonar_overrides, **options):
        seen["nav"] = chain.nav
        return [], {"reports": 0, "stopped": "idle"}
    monkeypatch.setattr(hsb, "run_receiver", fake_run_receiver)
    nav = {"static": {"z": 20.0, "altitude": 30.0}, "water_depth": {"source": "altitude"}, "keep_s": 30.0, "surface_z": 1.5,
           "profile_step_m": 2.0, "history_margin_s": 3.0}
    deploy = tmp_path / "deploy.yaml"
    deploy.write_text(json.dumps({"source": {"sonar": "flank_32", "sonar_overrides": OVERRIDES}, "chain": CHAIN, "nav": nav}))
    assert tool.main(["receive", str(deploy), "--quiet"]) == 0
    got = seen["nav"]
    assert (got.keep_ns, got.surface_z, got.profile_step_m, got.history_margin_ns) == (30_000_000_000, 1.5, 2.0, 3_000_000_000)
    assert got._water is not None and got.socket is None             # the depth from the log's altitude; no port, no socket
    seen.clear()
    deploy.write_text(json.dumps({"source": {"sonar": "flank_32"}, "chain": CHAIN, "nav": dict(nav, keep=30.0)}))
    with pytest.raises(ValueError, match=r"nav\.keep: unknown key; did you mean 'keep_s'\?"):
        tool.receive_plan(tool.parse(["receive", str(deploy)]))       # refused before the board is looked for
    with pytest.raises(ValueError, match=r"nav\.keep: unknown key"):
        tool.main(["receive", str(deploy), "--quiet"])
    assert seen == {}
    deploy.write_text(json.dumps({"source": {"sonar": "flank_32"}, "chain": CHAIN, "nav": dict(nav, water_depth={"sorce": "altitude"})}))
    with pytest.raises(ValueError, match=r"nav\.water_depth\.sorce: unknown key"):
        tool.receive_plan(tool.parse(["receive", str(deploy)]))


def _hour_frames(sonar, ppm, times=(0.0, 3600.0), frame=FRAME, start_ns=1_700_000_000_000_000_000):
    """Whole-array Sensor Bridge frames of a board whose clock runs fast by `ppm` (sonar-pnyv): only each ping's window
    and a frame either side are sent."""
    import math
    from gpusonar.sources import flank_stream as fs
    fs_ = sonar.sample_rate
    a = fs.PingAssembler(sonar)
    w0, n = a.window_start, a.window_length
    txs = [int(math.floor(t * fs_ * (1.0 + ppm * 1e-6) + 0.5)) for t in times]
    out = []
    for tx in txs:
        first = (tx // frame) * frame
        while first < tx + w0 + n + frame:
            named = [(t, k) for k, t in enumerate(txs) if t < first + frame]
            t, k = named[-1] if named else (-1, 0)
            out.append(fs.encode_block(np.zeros((frame, sonar.n_elements), dtype=np.int32), first, t, k, 0, 0, start_ns))
            first += frame
    return out


def test_frame_receiver_honours_whole_array_clock_ppm_and_refuses_conflicts():
    """sonar-pnyv: `FrameReceiver` honours `clock_ppm` on a whole-array stream (matching `PingAssembler` and
    `PingAssemblerCpp` bit for bit, and moving navigation's interpolated pose back to the true transmit time), leaves
    default 0 bit-for-bit unchanged, and refuses `clock_ppm` when `boards` is given or when not a valid ppm."""
    from gpusonar.live import NavListener
    from gpusonar.sonar import SonarModel
    from gpusonar.sources import PingAssembler
    sonar = SonarModel.load("flank_32", OVERRIDES)
    start_ns = 1_700_000_000_000_000_000
    hour = 3600.0
    ppm = 25.0
    frames = _hour_frames(sonar, ppm, times=(0.0, hour), frame=FRAME, start_ns=start_ns)
    true_ns = start_ns + int(hour * 1e9)
    # Default and explicit 0.0: 90.0 ms late, bit-for-bit equal to PingAssembler and PingAssemblerCpp.
    rx_def = hsb.FrameReceiver(sonar, frame_samples=FRAME)
    rx_zero = hsb.FrameReceiver(sonar, frame_samples=FRAME, clock_ppm=0.0)
    pa_def = PingAssembler(sonar)
    got_def = [r for k, f in enumerate(frames) for r in rx_def.take(f, {"frame_number": k, "frame_bytes_received": len(f)})] + rx_def.finish()
    got_zero = [r for f in frames for r in rx_zero.take(f)] + rx_zero.finish()
    want_def = [r for f in frames for r in pa_def.feed(f)] + pa_def.finish()
    assert [r.transmit.time_ns for r in got_def] == [r.transmit.time_ns for r in got_zero] == [r.transmit.time_ns for r in want_def]
    assert (got_def[1].transmit.time_ns - true_ns) * 1e-6 == pytest.approx(90.0, abs=0.01)
    # With clock_ppm=25.0: true to half a sample, bit-for-bit equal to PingAssembler and PingAssemblerCpp, and LiveChain
    # interpolates navigation at the corrected transmit time.
    rx_ppm = hsb.FrameReceiver(sonar, frame_samples=FRAME, clock_ppm=ppm)
    pa_ppm = PingAssembler(sonar, clock_ppm=ppm)
    cc_ppm = gs.core.PingAssemblerCpp(sonar.make_record(gs.core.Pose()), clock_ppm=ppm)
    got_ppm = [r for k, f in enumerate(frames) for r in rx_ppm.take(f, {"frame_number": k, "frame_bytes_received": len(f)})] + rx_ppm.finish()
    want_py = [r for f in frames for r in pa_ppm.feed(f)] + pa_ppm.finish()
    want_cc = [r for f in frames for r in cc_ppm.feed(f)] + list(cc_ppm.finish())
    assert [r.transmit.time_ns for r in got_ppm] == [r.transmit.time_ns for r in want_py] == [r.transmit.time_ns for r in want_cc]
    assert abs(got_ppm[1].transmit.time_ns - true_ns) <= 0.5e9 / sonar.sample_rate + 1

    def make_nav():
        nav = NavListener()
        for k in range(41):
            t = start_ns + int((hour - 2.0) * 1e9) + k * 100_000_000
            nav.push({"time_ns": t, "x": 2.0 * (t - start_ns) * 1e-9, "y": 0.0, "z": 10.0,
                      "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "vx": 2.0, "vy": 0.0, "vz": 0.0})
        return nav

    with LiveChain(CHAIN, nav=make_nav()) as ch_a, LiveChain(CHAIN, nav=make_nav()) as ch_b, LiveChain(CHAIN, nav=make_nav()) as ch_late:
        rep_hsb = ch_a.run([r.copy() for r in got_ppm])
        rep_udp = ch_b.run([r.copy() for r in want_py])
        rep_late = ch_late.run([r.copy() for r in got_def])
    strip = lambda r: {k: v for k, v in r.items() if k != "processing_seconds"}  # noqa: E731
    assert [strip(r) for r in rep_hsb] == [strip(r) for r in rep_udp]
    assert rep_late[1]["ownship_xyz"][0] - rep_hsb[1]["ownship_xyz"][0] == pytest.approx(0.18, abs=1e-3)
    # Conflicting and malformed clock_ppm values are refused by name.
    for val in (0.0, 25.0):
        with pytest.raises(ValueError, match=r"source\.clock_ppm: with source\.boards give each board's rate in source\.boards\.clock_ppm"):
            hsb.FrameReceiver(sonar, frame_samples=FRAME, boards={}, clock_ppm=val)
    for bad in ("25", True, float("nan"), 1500.0):
        with pytest.raises(ValueError, match=r"source\.clock_ppm"):
            hsb.FrameReceiver(sonar, frame_samples=FRAME, clock_ppm=bad)


def test_frame_receiver_estimates_and_disciplines_clock_on_whole_array_and_per_board_streams():
    """sonar-pnyv: `FrameReceiver(..., clock=...)` feeds `ClockEstimator` from `LinuxReceiverOp`'s `received_s`/`received_ns`
    metadata (including uint8 host arrays), reports `clock_stats()` / `stats()["clock"]` matching `FlankUdpSource`, and
    updates `assembler.clock_ppm` when `clock.discipline` is True — for whole-array streams and for the reference board of
    merged per-board streams."""
    from gpusonar.sonar import SonarModel
    from gpusonar.sources import board_merge as bm
    from gpusonar.sources import flank_stream as fs
    sonar = SonarModel.load("flank_32", OVERRIDES)
    start_ns = 1_700_000_000_000_000_000
    hour = 3600.0
    ppm = 25.0
    fs_ = sonar.sample_rate
    # 600 s of one-frame-per-second arrivals right before `hour` (inside ClockEstimator's 600 s window, enough to span
    # > 300 s with sigma << 0.5 ppm) + the hour-in ping frames.
    rng = np.random.default_rng(7)
    zero_counts = np.zeros((FRAME, sonar.n_elements), dtype=np.int32)
    lead_frames = []
    for k_idx, sec in enumerate(range(int(hour) - 604, int(hour))):
        first = sec * int(fs_)
        end = first + FRAME
        true_s = end / (fs_ * (1.0 + ppm * 1e-6))
        # One representative earliest-arrival frame per 1 s bin (minimum of 160 exponential(0.3 ms) frame delays is exponential(0.3/160 ms)).
        delay_s = (0.5 + float(rng.exponential(0.3 / 160.0))) * 1e-3
        t_ns = start_ns + int(round((true_s + delay_s) * 1e9))
        raw = np.frombuffer(fs.encode_block(zero_counts, first, -1, 0, 0, 0, start_ns), dtype=np.uint8)
        lead_frames.append((raw, {"frame_number": k_idx, "frame_bytes_received": raw.size,
                                  "received_s": t_ns // 1_000_000_000, "received_ns": t_ns % 1_000_000_000}, end))
    ping_frames = _hour_frames(sonar, ppm, times=(hour,), frame=FRAME, start_ns=start_ns)
    true_ns = start_ns + int(hour * 1e9)
    for discipline, want_ms in ((False, 90.0), (True, 0.0)):
        rx = hsb.FrameReceiver(sonar, frame_samples=FRAME, clock={"discipline": discipline})
        for arr, meta, _ in lead_frames:
            rx.take(arr, meta)
        recs = []
        for j, pf in enumerate(ping_frames, start=len(lead_frames)):
            end = fs.decode_header(pf)["sample_index"] + FRAME
            t_ns = start_ns + int(round(end / (fs_ * (1.0 + ppm * 1e-6)) * 1e9)) + 500_000
            recs += rx.take(pf, {"frame_number": j, "frame_bytes_received": len(pf),
                                 "received_s": t_ns // 1_000_000_000, "received_ns": t_ns % 1_000_000_000})
        recs += rx.finish()
        cs = rx.clock_stats()
        assert rx.stats()["clock"] == cs
        assert cs["ppm"] == pytest.approx(ppm, abs=0.05) and cs["sigma_ppm"] < 0.05 and cs["span_s"] > 590.0
        assert cs["stamp_ppm"] == pytest.approx(ppm if discipline else 0.0, abs=0.05)
        assert len(recs) == 1 and (recs[0].transmit.time_ns - true_ns) * 1e-6 == pytest.approx(want_ms, abs=0.2)
    # Without `clock`: clock_stats() is None and "clock" is absent from stats().
    plain = hsb.FrameReceiver(sonar, frame_samples=FRAME)
    assert plain.clock_stats() is None and "clock" not in plain.stats()
    # Per-board stream: estimates each board's rate and disciplines at the reference board's rate.
    boards_cfg = {"channels": [{"id": 0, "first": 0, "count": 16}, {"id": 1, "first": 16, "count": 16}], "reference": 1}
    rx_b = hsb.FrameReceiver(sonar, frame_samples=FRAME, boards=boards_cfg, clock={"discipline": True})
    z16 = np.zeros((FRAME, 16), dtype=np.int32)
    k = 0
    for sec in range(605):
        first = sec * int(fs_)
        for bid, b_ppm in ((0, -15.0), (1, 20.0)):
            blk = fs.encode_block(z16, first, -1, 0, 0, 0, start_ns, board=bid)
            t_ns = start_ns + int(round((first + FRAME) / (fs_ * (1.0 + b_ppm * 1e-6)) * 1e9)) + 400_000
            rx_b.take(blk, {"frame_number": k, "frame_bytes_received": len(blk),
                            "received_s": t_ns // 1_000_000_000, "received_ns": t_ns % 1_000_000_000})
            k += 1
    bs = rx_b.clock_stats()
    assert bs["boards"]["0"]["ppm"] == pytest.approx(-15.0, abs=0.05)
    assert bs["boards"]["1"]["ppm"] == pytest.approx(20.0, abs=0.05)
    assert bs["stamp_ppm"] == pytest.approx(20.0, abs=0.05) and rx_b.assembler.clock_ppm == pytest.approx(20.0, abs=0.05)
    # Compare ClockEstimator formula directly with ClockEstimatorCpp on the same points.
    est_cc = gs.core.ClockEstimatorCpp(fs_, {"discipline": True})
    est_py = bm.ClockEstimator.from_options({"discipline": True}, fs_)
    for _, meta, end in lead_frames:
        t_ns = meta["received_s"] * 1_000_000_000 + meta["received_ns"]
        est_py.feed(end, start_ns, t_ns)
        est_cc.feed(end, start_ns, t_ns)
    assert est_py.estimate() == json.loads(est_cc.estimate_json())
    with pytest.raises(ValueError, match=r"source\.clock\.dicipline: unknown key; did you mean 'discipline'\?"):
        hsb.FrameReceiver(sonar, frame_samples=FRAME, clock={"dicipline": True})


def test_receive_plan_validates_source_keys_and_forwards_clock_options(monkeypatch, tmp_path):
    """sonar-pnyv (D-166): `sonar_live_hsb.py receive` validates every key of the deployment file (`source`, `output`,
    top level) before looking for the board, refuses `source.clock_ppm` alongside `source.boards`, accepts every shipped
    Popoto deployment file, and passes `clock_ppm` and `clock` to `hsb.run_receiver`."""
    import yaml
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import sonar_live_hsb as tool
    finally:
        sys.path.pop(0)
    seen = {}

    def fake_run_receiver(chain, sonar, sonar_overrides, **options):
        seen.update(options)
        return [], {"reports": 0, "stopped": "idle"}

    monkeypatch.setattr(hsb, "run_receiver", fake_run_receiver)
    deploy = tmp_path / "deploy.yaml"
    deploy.write_text(yaml.safe_dump({"source": {"sonar": "flank_32", "sonar_overrides": OVERRIDES, "clock_ppm": 12.5,
                                                 "clock": {"discipline": True, "window_s": 300.0}},
                                      "chain": CHAIN}))
    assert tool.main(["receive", str(deploy), "--quiet"]) == 0
    assert seen["clock_ppm"] == 12.5 and seen["clock"] == {"discipline": True, "window_s": 300.0}
    # Every shipped Popoto deployment file passes receive_plan cleanly.
    for path in sorted((ROOT / "configs" / "deploy").glob("popoto_*.yaml")):
        plan = tool.receive_plan(tool.parse(["receive", str(path)]))
        assert plan["sonar"]
    # Unknown and conflicting keys are refused before looking for the board.
    bad_cases = [
        ({"sorce": {"sonar": "flank_32"}, "chain": CHAIN}, r"sorce: unknown key; did you mean 'source'\?"),
        ({"source": {"sonar": "flank_32", "clock_pm": 10.0}, "chain": CHAIN}, r"source\.clock_pm: unknown key; did you mean 'clock_ppm'\?"),
        ({"source": {"sonar": "flank_32", "clocks": {}}, "chain": CHAIN}, r"source\.clocks: unknown key; did you mean 'clock'\?"),
        ({"source": {"sonar": "flank_32", "clock": {"windows_s": 10.0}}, "chain": CHAIN}, r"source\.clock\.windows_s: unknown key"),
        ({"source": {"sonar": "flank_32", "boards": {}, "clock_ppm": 5.0}, "chain": CHAIN},
         r"source\.clock_ppm: with source\.boards give each board's rate in source\.boards\.clock_ppm"),
        ({"source": {"sonar": "flank_32", "sample_bytes": 2}, "chain": CHAIN}, r"source\.sample_bytes"),
        ({"source": {"sonar": "flank_32", "decimate": {}}, "chain": CHAIN}, r"source\.decimate"),
        ({"source": {"type": "container", "sonar": "flank_32"}, "chain": CHAIN}, r"source\.type"),
        ({"source": {"sonar": "flank_32"}, "chain": CHAIN, "output": {"reprot": "a.jsonl"}},
         r"output\.reprot: unknown key; did you mean 'report'\?"),
    ]
    for cfg, pat in bad_cases:
        seen.clear()
        deploy.write_text(yaml.safe_dump(cfg))
        with pytest.raises(ValueError, match=pat):
            tool.main(["receive", str(deploy), "--quiet"])
        assert seen == {}


OMP_CHILD = r"""
import ctypes, json, sys, threading
import gpusonar  # noqa: F401  (loads the OpenMP runtime the library is built with)
from gpusonar.sources import hsb
libs = sorted({l.split()[-1] for l in open("/proc/self/maps") if ("libgomp" in l or "libomp" in l) and l.split()[-1].startswith("/")})
omp = ctypes.CDLL(libs[0]) if libs else None
before = omp.omp_get_max_threads() if omp else None
got = {}
def chain_thread():                     # as the chain's operator thread: applied there, before its first parallel region
    got["applied"] = hsb.set_chain_omp_threads(int(sys.argv[1]))
    got["after"] = omp.omp_get_max_threads() if omp else None
t = threading.Thread(target=chain_thread)
t.start(); t.join()
print(json.dumps({"runtime": libs, "before": before, "main_after": omp.omp_get_max_threads() if omp else None, **got}))
"""


def test_run_receiver_keeps_only_the_applications_whose_stop_failed(monkeypatch):
    """sonar-qnk: run_receiver keeps an application alive to the end of the process only when its stop failed
    (shutdown_error: its receiver thread may still be running); before, every call added its application to _KEEP.
    Sensor Bridge, Holoscan and the CUDA driver are stand-ins (no GPU)."""
    import types

    class StandInApp:
        made = []

        def __init__(self, chain, receiver, channel, cuda, frame_size, n_pings=None, on_report=None, fail_stop=False):
            self.stop_reason, self.fail_stop = None, fail_stop
            self.chain_op = types.SimpleNamespace(reports=[], omp_applied=None, wall_ns=[])
            self.socket_watch = types.SimpleNamespace(stats=lambda: {})
            self.arrivals = None
            StandInApp.made.append(self)

        def run(self):
            self.stop_reason = "idle"
            if self.fail_stop:          # the board gone: Sensor Bridge's unconfigure() times out in the operators' stop
                raise RuntimeError("control plane timeout")

    board = types.SimpleNamespace(start=lambda: None, reset=lambda: None, stop=lambda: None)
    hololink = types.SimpleNamespace(Enumerator=types.SimpleNamespace(find_channel=lambda **kw: None), Timeout=float,
                                     DataChannel=lambda metadata: types.SimpleNamespace(hololink=lambda: board))
    monkeypatch.setitem(sys.modules, "hololink", hololink)
    monkeypatch.setattr(hsb, "Application", object)
    monkeypatch.setattr(hsb, "HsbLiveApp", StandInApp, raising=False)     # absent without the Holoscan SDK
    monkeypatch.setattr(hsb, "CudaDriver", lambda: types.SimpleNamespace(release=lambda: None))
    monkeypatch.setattr(hsb, "_KEEP", [])
    for _ in range(3):
        stats = hsb.run_receiver(None, "flank_32", OVERRIDES, frame_samples=FRAME)[1]
        assert stats["stopped"] == "idle" and "shutdown_error" not in stats
    assert hsb._KEEP == []                                   # clean stops: nothing kept (before: all three)
    stats = hsb.run_receiver(None, "flank_32", OVERRIDES, frame_samples=FRAME, fail_stop=True)[1]
    assert stats["shutdown_error"] == "RuntimeError: control plane timeout"
    assert hsb._KEEP == [StandInApp.made[-1]]                # the one whose stop failed is kept


def test_chain_omp_threads_sets_openmps_thread_count_for_the_chains_thread():
    """receive --chain-omp-threads N (sonar-ihd): OpenMP's thread count for parallel regions the chain's thread
    starts is N once applied; other threads keep theirs. In a child process with OMP_NUM_THREADS unset."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("OMP_")}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "python"), os.environ.get("PYTHONPATH", "")])
    out = subprocess.run([sys.executable, "-c", OMP_CHILD, "3"], capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0, out.stderr
    got = json.loads(out.stdout.strip().splitlines()[-1])
    if not got["runtime"]:
        pytest.skip("the library is built without OpenMP")
    assert got["applied"] == 3 and got["after"] == 3
    assert got["main_after"] == got["before"]            # the setting is the calling thread's, not the process's


class FakeEmulation:
    """Stands in for `hololink.emulation`: a data plane that takes every frame at once, except
    that the send of frame `stall_at` takes `stall` seconds (a sender that falls behind)."""

    def __init__(self, stall_at=None, stall=0.0):
        outer = self

        class DataPlane:
            def __init__(self, *args):
                self.k = 0

            def send(self, array):
                if self.k == outer.stall_at:
                    time.sleep(outer.stall)
                self.k += 1
                return array.size

        self.HSBEmulator = type("HSBEmulator", (), {"start": lambda self: None, "stop": lambda self: None})
        self.LinuxDataPlane = DataPlane
        self.IPAddress = lambda ip: ip
        self.stall_at, self.stall = stall_at, stall


def test_a_sender_that_falls_behind_bursts_unless_told_to_spread(pings, monkeypatch):
    """The emulated board's timing record (for STATUS open item 34): after a 40 ms stall at 160 frames
    a second the frames owed leave back to back ("burst", as before) or at most two per period ("spread")."""
    import types
    monkeypatch.setenv("HSB_EMULATOR_UDP_SOCKET", "1")             # no raw socket needed by the stand-in
    package = types.ModuleType("hololink")
    for catch_up in hsb.CATCH_UP:
        fake = FakeEmulation(stall_at=40, stall=0.040)
        package.emulation = fake
        monkeypatch.setitem(sys.modules, "hololink", package)
        monkeypatch.setitem(sys.modules, "hololink.emulation", fake)
        board = hsb.HsbBoardEmulator(copies(pings[:2]), FRAME, pace=1.0, lead_seconds=0.1, ping_interval=1.6, linger=0.0,
                                     catch_up=catch_up)
        out = board.run(connect_timeout=5.0)
        t = out["timing"]
        assert out["frames_sent"] == board.stream.n_frames and out["catch_up"] == catch_up
        assert t["period_ms"] == pytest.approx(6.25) and t["max_late_ms"] > 30.0 and t["frames_late_by_a_period"] >= 1
        assert 40 in t["first_late_frames"] or 41 in t["first_late_frames"]
        if catch_up == "burst":
            assert t["back_to_back_frames"] >= 4                    # the six frames owed, sent at once
        else:
            assert t["back_to_back_frames"] == 0                    # never two within a quarter period
        print(catch_up, t)


def test_the_emulated_board_stays_up_quiet_for_hold_seconds_after_its_linger(pings, monkeypatch):
    """serve --hold (sonar-dkb): a board whose receiver is still connected after the linger stays up, sending
    nothing, so a receiver that stops on its idle timeout can still switch the data channel off; a receiver
    that disconnected during the linger ends it at once, as before."""
    import types
    monkeypatch.setenv("HSB_EMULATOR_UDP_SOCKET", "1")
    package = types.ModuleType("hololink")
    n_frames = hsb.FrameStream(copies(pings[:1]), FRAME, lead_seconds=0.05).n_frames
    for hold, disconnect_at in ((0.0, None), (0.6, None), (0.6, 3)):
        fake = FakeEmulation()
        stopped = []
        fake.HSBEmulator = type("HSBEmulator", (), {"start": lambda self: None, "stop": lambda self: stopped.append(time.perf_counter())})
        if disconnect_at is not None:                   # the receiver disconnects a few frames into the linger
            last = n_frames + disconnect_at

            class Plane:
                def __init__(self, *args):
                    self.k = 0

                def send(self, array):
                    self.k += 1
                    return 0 if self.k > last else array.size
            fake.LinuxDataPlane = Plane
        package.emulation = fake
        monkeypatch.setitem(sys.modules, "hololink", package)
        monkeypatch.setitem(sys.modules, "hololink.emulation", fake)
        board = hsb.HsbBoardEmulator(copies(pings[:1]), FRAME, pace=1.0, lead_seconds=0.05, linger=0.05, hold=hold)
        t0 = time.perf_counter()
        out = board.run(connect_timeout=5.0)
        t_end = stopped[-1] - t0
        sending = board.stream.n_frames * board.stream.frame_seconds
        print(hold, disconnect_at, round(t_end, 3), out["idle_frames_sent"])
        if disconnect_at is None:
            assert hold <= t_end - sending < hold + 0.4         # the linger (50 ms) and the hold, then the emulator stops
        else:
            assert t_end - sending < 0.3 and out["idle_frames_sent"] == disconnect_at   # disconnected in the linger: no hold


def test_the_data_socket_watch_finds_the_receivers_socket_and_counts_its_drops():
    """DataSocketWatch picks the UDP socket with LinuxReceiver's 100 ms receive timeout and reads the
    kernel's drop count for it (/proc/net/udp); a datagram refused by a full buffer is counted."""
    import socket
    import struct
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    other = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        rx.bind(("127.0.0.1", 0))
        rx.setsockopt(socket.SOL_SOCKET, socket.SO_RCVTIMEO, struct.pack("ll", 0, 100000))
        watch = hsb.DataSocketWatch(receive_buffer=4096)
        assert watch.locate() and watch.stats()["found"]
        assert watch.stats()["rcvbuf"] == rx.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)   # set through the dup
        before = hsb.udp_counters().get("RcvbufErrors", 0)
        for _ in range(64):                                         # far beyond a 4 KB buffer, nobody reading
            tx.sendto(b"x" * 1400, rx.getsockname())
        watch.sample()
        s = watch.stats()
        assert s["drops"] > 0 and s["max_rx_queue"] > 0
        if hsb.udp_counters():
            assert hsb.udp_counters()["RcvbufErrors"] - before >= s["drops"]
        print(s, hsb.cpu_throttling())
    finally:
        for sock in (rx, other, tx):
            sock.close()


def sensor_bridge_reason():
    try:
        import hololink  # noqa: F401
        import hololink.emulation  # noqa: F401
        hololink.operators.LinuxReceiverOp
    except Exception as exc:  # noqa: BLE001
        return f"Sensor Bridge not built here (tools/build_hsb.sh): {type(exc).__name__}"
    if not hsb.raw_sockets_permitted():
        return "the emulator's raw data socket is not permitted here (no CAP_NET_RAW)"
    if not hsb.CudaDriver.available():
        return "no CUDA device (the Sensor Bridge receiver puts frames in GPU memory)"
    return None


def lines(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text().splitlines() if line.startswith("{")]


def run_loopback(tmp_path, pings, pace, serve_args=(), receive_args=(), serve_prefix=(), tag="run", receive_env=None,
                 scenario=None, stream=None, frame=FRAME, n_pings=N, check=True):
    """One loopback: `serve` (the board, through Sensor Bridge's emulator) and `receive` (Sensor
    Bridge's LinuxReceiverOp -> frames to pings -> chain) as separate processes, as deployed.
    `serve` replays `pings` from a file, or with `scenario` (a scenario file) simulates its pings itself.
    `stream`: receive's arguments naming the stream's sonar and chain (default: flank_32 with test_live's window and
    chain); `frame`: samples per frame on both sides; `n_pings`: receive's --pings. With `check` False a failed
    receive is returned, not asserted (its statistics are {} when it printed none).
    Returns (sender's statistics, receiver's statistics, the receive process, its report path)."""
    if scenario is None:
        w = gs.RecordWriter(str(tmp_path / "pings.h5"))
        for r in copies(pings):
            w.write(r)
        w.close()
    source = ("--scenario", str(scenario)) if scenario is not None else ("--replay", str(tmp_path / "pings.h5"))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "python"), os.environ.get("PYTHONPATH", "")]))
    if stream is None:
        stream = ("--sonar", "flank_32", "--sonar-overrides", json.dumps(OVERRIDES), "--chain", json.dumps(CHAIN))
    nr_throttled0 = cgroup_nr_throttled()
    serve = subprocess.Popen([*serve_prefix, sys.executable, str(TOOL), "serve", *source,
                              "--frame-samples", str(frame), "--lead", str(LEAD), "--pace", str(pace), "--linger", "20", "--hold", "30",
                              "--send-log", str(tmp_path / f"{tag}_send.json"), *serve_args],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    try:
        receive = subprocess.run([sys.executable, str(TOOL), "receive", *stream, "--frame-samples", str(frame), "--pings", str(n_pings),
                                  "--report", str(tmp_path / f"{tag}.jsonl"), "--recording", str(tmp_path / f"{tag}.h5"),
                                  "--arrival-log", str(tmp_path / f"{tag}_arrivals.json"), *receive_args],
                                 capture_output=True, text=True, timeout=600, env=dict(env, **(receive_env or {})))
        sent, _ = serve.communicate(timeout=120)
    finally:
        serve.kill()
    nr_throttled1 = cgroup_nr_throttled()
    print(sent[-1500:])
    print(receive.stdout[-3000:])
    if check:
        assert receive.returncode == 0, receive.stderr[-3000:]
        assert serve.returncode == 0, sent[-3000:]
    said = [ln for ln in sent.splitlines() if ln.startswith("hsb: ")]
    got = [ln for ln in receive.stdout.splitlines() if ln.startswith("hsb: ")]
    board = json.loads(said[-1][5:]) if said else {}
    stats = json.loads(got[-1][5:]) if got else {}
    if isinstance(stats, dict):
        stats["nr_throttled_delta"] = (
            None if nr_throttled0 is None or nr_throttled1 is None else nr_throttled1 - nr_throttled0
        )
    return board, stats, receive, tmp_path / f"{tag}.jsonl"


def cgroup_nr_throttled(stat_path="/sys/fs/cgroup/cpu.stat") -> int | None:
    """Read `nr_throttled` from cgroup v2 `cpu.stat` (None when absent or unreadable; sonar-4zx)."""
    try:
        for line in pathlib.Path(stat_path).read_text(encoding="ascii").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] == "nr_throttled":
                return int(parts[1])
    except (OSError, ValueError):
        return None
    return None


def delay_bound_message(worst_ms: float, median_ms: float, floor_ms: float, nr_throttled_delta: int | None,
                        bound_ms: float = 5.0) -> str:
    """Diagnostic message when the receive-delay bound is exceeded (sonar-4zx)."""
    return (f"worst receive delay {worst_ms:.2f} ms >= {bound_ms:.1f} ms "
            f"(median {median_ms:.2f} ms, least {floor_ms:.2f} ms, nr_throttled_delta={nr_throttled_delta})")


def receive_delays(tmp_path, tag):
    """The receive delay in ms over the frames in both logs of a loopback: when
    Sensor Bridge's receiver thread had a frame's last datagram (`received_ns`, its clock_gettime(CLOCK_REALTIME)
    right after recv) minus when the board started sending that frame (`wall_ns` of the send log). Both
    processes run on this host, so both are the same system clock: the sender takes its send times on
    time.perf_counter() and maps them to CLOCK_REALTIME with one offset read at its first sent frame
    (SendTiming.start), so there is no base to subtract; what the two clocks can drift apart over a run
    (NTP slewing, at most 0.05 %, so up to 10 ms over a 20 s run in the worst case, usually microseconds) or
    a step of the system clock would move the least and the median delay off the loopback's floor of a few
    tenths of a millisecond (0.21-0.22 ms in 20 L4 runs), which the caller checks. Frames are matched by the
    sender's frame number (the receiver's `frame_number` metadata); frame 0 is not in the send log.
    Returns (worst, least, median, frames)."""
    sent = {row[0]: row[1] for row in json.loads((tmp_path / f"{tag}_send.json").read_text())["rows"]}
    got = json.loads((tmp_path / f"{tag}_arrivals.json").read_text())["rows"]
    delays = [(row[1] - sent[row[0]]) / 1e6 for row in got if row[0] in sent]
    assert len(delays) > 0.9 * len(got)
    return max(delays), min(delays), float(np.median(delays)), len(delays)


def usable_cpus(cgroup_root="/sys/fs/cgroup") -> int:
    """CPUs this process may use: its affinity, capped by a cgroup CPU quota rounded up (cgroup v2 cpu.max, or v1
    cpu.cfs_quota_us / cpu.cfs_period_us). A container's vCPUs are often a quota: a Hugging Face a10g-small job
    (4 vCPUs) lists the host's 96 CPUs in its affinity (job 6b04b897c97b8ed4fcd689e1), sonar-8rj. The rule is
    tools/hsb_host_check.py's (quota_cpus), which reports it for a host (sonar-02c)."""
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import hsb_host_check
    finally:
        sys.path.pop(0)
    return hsb_host_check.usable_cpus(cgroup_root)


def test_usable_cpus_honours_a_cgroup_quota(tmp_path):
    n = len(os.sched_getaffinity(0))
    assert usable_cpus(tmp_path / "none") == n                       # no cgroup files: the affinity
    v2 = tmp_path / "v2"
    v2.mkdir()
    (v2 / "cpu.max").write_text("max 100000\n")
    assert usable_cpus(v2) == n                                       # no quota
    (v2 / "cpu.max").write_text("150000 100000\n")
    assert usable_cpus(v2) == min(n, 2)                               # 1.5 CPUs of quota: 2, rounded up
    v1 = tmp_path / "v1" / "cpu"
    v1.mkdir(parents=True)
    (v1 / "cpu.cfs_quota_us").write_text("100000\n")
    (v1 / "cpu.cfs_period_us").write_text("100000\n")
    assert usable_cpus(tmp_path / "v1") == 1
    (v1 / "cpu.cfs_quota_us").write_text("-1\n")
    assert usable_cpus(tmp_path / "v1") == n


def loopback_against_direct(tmp_path, pings, engine, scenario=None, tag="hsb"):
    """A real-time loopback (`serve` replaying `pings`, or with `scenario` simulating them itself) received with
    the chain's `engine`, held to: nothing lost, the worst receive delay, and the reports of the same pings
    framed and assembled here and run straight through a chain of the same engine. Returns (got, direct)."""
    # Real time (owner's ruling 2026-11-21, D-153; GPUSONAR_HSB_PACE overrides). The margin is the receiver's
    # socket buffer (212,992 bytes, Hugging Face's rmem_max: about 20 ms of the stream): it overflowed while
    # the chain ran on a ping when the board sent its owed frames back to back; with the board's spread
    # catch-up (the default) 20 real-time runs lost nothing, and a halved buffer still loses
    # (test_loopback_loss_study; DEPLOYMENT.md says what a deployed host should set).
    # The chain's OpenMP runs on half the CPUs this process may use (sonar-ihd): with one OpenMP thread per vCPU,
    # flank.backprojection_map kept Sensor Bridge's receiver thread waiting 10-13 ms on an 8-vCPU L4 host and the
    # socket overflowed; with half, its worst delay was 1-3 ms in 16 runs. The socket buffer stays the default.
    # Half of the CPUs the container is given (usable_cpus: a CPU quota caps the affinity; sonar-8rj).
    pace = float(os.environ.get("GPUSONAR_HSB_PACE", "1.0"))
    omp = max(1, usable_cpus() // 2)
    receive_args = ("--chain-omp-threads", str(omp)) + (("--engine", engine) if engine != "python" else ())
    board, stats, receive, report = run_loopback(tmp_path, pings, pace, receive_args=receive_args, tag=tag, scenario=scenario)
    print("sender:", board)
    print("transport:", stats)
    assert stats.get("chain_omp_threads") in (omp, "no OpenMP runtime")
    assert stats["pings"] == N and stats["frames_lost"] == 0 and stats["frames_damaged"] == 0 and stats["dropped_pings"] == 0
    assert stats["bad_frames"] == 0 and stats["lost_samples"] == 0
    # Headroom, so that a receiver stall the buffer still absorbed fails too: the worst receive delay.
    worst, floor, median, n = receive_delays(tmp_path, tag)
    throttled_delta = stats.get("nr_throttled_delta")
    print(f"receive delay over {n} frames: worst {worst:.2f} ms, median {median:.2f} ms, least {floor:.2f} ms "
          f"(chain OpenMP threads {omp}, engine {engine}, nr_throttled_delta {throttled_delta})")
    assert -1.0 < floor and median < 2.0          # the two clocks agree (see receive_delays)
    assert worst < 5.0, delay_bound_message(worst, median, floor, throttled_delta)
    # The same pings straight through the chain: framed and assembled here, no transport.
    direct_records = hsb.records_from_frames(hsb.frames_from_records(copies(pings), FRAME, lead_seconds=LEAD), "flank_32", OVERRIDES)
    sent_samples = direct_records[0].samples.array.copy()            # the chain conditions records in place
    with LiveChain(dict(CHAIN, engine=engine)) as chain:
        direct = chain.run(direct_records)
    got = lines(report)
    assert len(got) == len(direct) == N
    assert_same_reports(got, direct)
    # What was recorded on the way in is what the board sent.
    raw = list(gs.sources.make_source({"type": "container", "path": str(tmp_path / f"{tag}.h5")}))
    assert len(raw) == N and np.array_equal(raw[0].samples.array, sent_samples)
    return got, direct


def assert_same_reports(got, direct, tolerance=0.05):
    """The same pings, tracks and detection counts; positions, ranges and bearings within `tolerance` (m, deg)."""
    worst = {"track_m": 0.0, "range_m": 0.0, "bearing_deg": 0.0}
    for a, b in zip(got, direct):
        assert (a["sequence"], a["time_ns"]) == (b["sequence"], b["time_ns"])
        assert [(t["id"], t["kind"]) for t in a["tracks"]] == [(t["id"], t["kind"]) for t in b["tracks"]]
        assert len(a["detections"]) == len(b["detections"])
        for ta, tb in zip(a["tracks"], b["tracks"]):
            worst["track_m"] = max(worst["track_m"], float(np.hypot(ta["x"] - tb["x"], ta["y"] - tb["y"])))
        for da, db in zip(a["detections"], b["detections"]):
            worst["range_m"] = max(worst["range_m"], abs(da["range_m"] - db["range_m"]))
            worst["bearing_deg"] = max(worst["bearing_deg"], abs(da["bearing_deg"] - db["bearing_deg"]))
    print("largest differences from the direct chain:", worst)
    assert worst["track_m"] < tolerance and worst["range_m"] < tolerance and worst["bearing_deg"] < tolerance


@pytest.mark.parametrize("engine", ["python", "cpp"])
def test_loopback_through_sensor_bridge_gives_the_direct_chains_reports(pings, tmp_path, engine):
    """The board replays recorded pings; `receive` runs the chain in either engine (sonar-8rj: engine cpp)."""
    reason = sensor_bridge_reason()
    if reason:
        pytest.skip(reason)
    got, _ = loopback_against_direct(tmp_path, pings, engine)
    # Two confirmed tracks. The stream carries no navigation, so the records sit at the origin and the
    # standing target takes ownship's speed (test_live.py shows the same without navigation).
    assert [t["kind"] for t in got[-1]["tracks"]] == ["mover", "mover"]


def test_loopback_of_one_stream_per_board_gives_the_direct_chains_reports(pings, tmp_path):
    """sonar-bwu: `serve --per-board` sends every frame as one board's block (flag bit 1 and its board id; flank_32 is
    one board of 32 channels, so the frames keep the whole-array frames' size and rate) and `receive` with
    `source.boards: {}` merges them before the assembler. At real time through Sensor Bridge's emulator and Linux
    receiver nothing is lost and the reports are the direct chain's on the same pings."""
    import yaml
    reason = sensor_bridge_reason()
    if reason:
        pytest.skip(reason)
    config = tmp_path / "deploy.yaml"
    config.write_text(yaml.safe_dump({"source": {"sonar": "flank_32", "sonar_overrides": OVERRIDES, "boards": {}}, "chain": dict(CHAIN)}))
    pace = float(os.environ.get("GPUSONAR_HSB_PACE", "1.0"))
    omp = max(1, usable_cpus() // 2)
    board, stats, receive, report = run_loopback(tmp_path, pings, pace, serve_args=("--per-board",), stream=(str(config),),
                                                 receive_args=("--chain-omp-threads", str(omp)), tag="boards")
    print("sender:", board)
    print("transport:", stats)
    assert stats["pings"] == N and stats["frames_lost"] == 0 and stats["frames_damaged"] == 0 and stats["dropped_pings"] == 0
    assert stats["bad_frames"] == 0 and stats["lost_samples"] == 0
    merge = stats["boards"]
    assert merge["dropped_blocks"] == 0 and merge["bad_blocks"] == 0 and merge["boards"]["0"]["missing_samples"] == 0
    direct_records = hsb.records_from_frames(hsb.frames_from_records(copies(pings), FRAME, lead_seconds=LEAD), "flank_32", OVERRIDES)
    with LiveChain(dict(CHAIN)) as chain:
        direct = chain.run(direct_records)
    got = lines(report)
    assert len(got) == len(direct) == N
    assert_same_reports(got, direct)


# The pings of test_live.pings as a scenario the board simulates itself (serve --scenario, sonar-8rj): ownship at
# 1.5 m/s along its array, a target crossing at 3 m/s and one standing, free field, the same receive window.
SCENARIO = {
    "name": "hsb_loopback", "sonar": "flank_32", "fidelity": "free_field", "sonar_overrides": OVERRIDES,
    "platform": {"position": [0.0, 0.0, 0.0], "rpy": [0.0, 0.0, 0.0], "velocity": [1.5, 0.0, 0.0]},
    "pings": {"count": N, "interval": INTERVAL},
    "scene": [{"type": "points", "label": "crossing", "positions": [[40.0, 250.0, 0.0]], "velocity": [-3.0, 0.0, 0.0],
               "target_strength_db": 10.0},
              {"type": "points", "label": "standing", "positions": [[-60.0, 320.0, 0.0]], "target_strength_db": 10.0}],
    "receiver": {"noise_rms": 1e-5, "adc": True},
    "seed": 5,
}


def scenario_file(tmp_path):
    import yaml
    path = tmp_path / "hsb_loopback.yaml"
    path.write_text(yaml.safe_dump(SCENARIO, sort_keys=False))
    return path


def test_the_scenario_the_board_simulates_is_framed_like_recorded_pings(tmp_path):
    """serve --scenario (sonar-8rj) without Sensor Bridge: the tool's own simulation of the scenario file is
    deterministic, its pings fit the stream's frames, and the chain finds both targets in them."""
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import sonar_live_hsb as tool
    finally:
        sys.path.pop(0)
    path = scenario_file(tmp_path)
    records, interval = tool.serve_records(tool.parse(["serve", "--scenario", str(path)]))
    again, _ = tool.serve_records(tool.parse(["serve", "--scenario", str(path)]))
    assert len(records) == N and interval is None                  # timed records: their own transmit times
    assert all(np.array_equal(a.samples.array, b.samples.array) for a, b in zip(records, again))
    stream = hsb.FrameStream(records, FRAME, lead_seconds=LEAD)
    assert stream.tx[1] - stream.tx[0] == int(INTERVAL * 64000)
    assembled = hsb.records_from_frames(iter(stream), "flank_32", OVERRIDES, frame_samples=FRAME)
    assert len(assembled) == N
    assert [r.transmit.time_ns for r in assembled] == [r.transmit.time_ns for r in records]
    for engine in ("python", "cpp"):
        with LiveChain(dict(CHAIN, engine=engine)) as chain:
            reports = chain.run(hsb.records_from_frames(hsb.frames_from_records(records, FRAME, lead_seconds=LEAD),
                                                        "flank_32", OVERRIDES))
        assert len(reports) == N
        assert any(abs(d["range_m"] - 250.0) < 15.0 for d in reports[0]["detections"])
        assert any(abs(d["range_m"] - 325.0) < 15.0 for d in reports[0]["detections"])
        assert len(reports[-1]["tracks"]) == 2, (engine, reports[-1]["tracks"])


@pytest.mark.parametrize("engine", ["python", "cpp"])
def test_loopback_of_a_scenario_the_board_simulates_gives_the_direct_chains_reports(tmp_path, engine):
    """serve --scenario (sonar-8rj): the emulated board simulates its pings itself; `receive` in either engine
    reports what the same pings, simulated here, framed and assembled, give straight through the chain."""
    reason = sensor_bridge_reason()
    if reason:
        pytest.skip(reason)
    from gpusonar.sim import run_scenario
    path = scenario_file(tmp_path)
    pings = run_scenario(str(path)).records                           # as serve_records simulates them
    got, _ = loopback_against_direct(tmp_path, pings, engine, scenario=path, tag="hsb_scenario")
    assert len(got[-1]["tracks"]) == 2


# --- A Popoto build's channel count and rate through Sensor Bridge (sonar-x8v) ---------------------------------------
# Every loopback above runs flank_32: 32 channels at 64 kHz, 49 Mbit/s. The Popoto builds are 32, 64 and 96 channels
# at 102.4 kHz (docs/handoff/hardware_builds.json: 78.6, 157.3 and 235.9 Mbit/s of samples). The trial for each row
# count is its build's shortest simulated one, received with its build's deployment file (chain, sync, elevation):
#   1 row:  popoto_testauv_trial_1row (4 boards on their own clocks, 150-900 m window, 4 pings 3 s apart);
#   2 rows: popoto_static_trial_3row's scene with the two-row sonar (popoto_static_trial_2row looks 2.45-2.75 km out,
#           5 s apart: 21 s of stream and about 100 s of simulation on one CPU, against 11 s and 5 s; the stream's rate is
#           the channel count's whatever the window);
#   3 rows: popoto_static_trial_3row (12 boards on their own clocks, 90-400 m window, 4 pings 3 s apart).
# The stream is continuous (zeros between windows), so the transport carries the build's full rate all the time; what
# a longer receive window (12.7 km: 17 s a ping) adds is chain time and memory per ping, not stream rate.
POPOTO = {1: ("popoto_testauv_trial_1row", None, "popoto_testauv_1row"),
          2: ("popoto_static_trial_3row", "popoto_static_2row_clocks", "popoto_static_2row"),
          3: ("popoto_static_trial_3row", None, "popoto_static_3row")}
# Seconds of stream the receiver operator holds while the chain works on a ping (`receive --queue`, in frames): the
# tool's default was 256 frames when these were measured (1.6 s of flank_32's 160 frames a second, 1.0 s of a Popoto
# build's 256); since D-187 it is these 4 s of whatever stream. The queue drops the oldest frames beyond it.
POPOTO_QUEUE_S = 4.0
_popoto_cache = {}


def popoto_trial(rows):
    """(records, deployment dict for `receive`) of a row count's trial. The deployment file is the build's with the
    trial's sonar (its boards on their own clocks), receive window and sound speed (the window's layout, D-183); a
    vehicle's navigation port and the file's outputs are left out (the stream carries no navigation; outputs are the
    test's). Simulated once per process."""
    if rows not in _popoto_cache:
        from gpusonar.config import load_scenario_config, load_yaml
        from gpusonar.sim import run_scenario
        scenario, sonar, deploy = POPOTO[rows]
        sc = load_scenario_config(scenario)
        if sonar:
            sc = dict(sc, sonar=sonar, name=f"{sc['name']}_as_{sonar}")
        records = run_scenario(sc).records
        cfg = load_yaml(str(ROOT / "configs" / "deploy" / f"{deploy}.yaml"))
        cfg["source"] = dict(cfg["source"], sonar=sc["sonar"], sonar_overrides=sc.get("sonar_overrides"),
                             sound_speed=float(records[0].environment.sound_speed))
        if (cfg.get("nav") or {}).get("port"):
            cfg.pop("nav")
        cfg.pop("output", None)
        _popoto_cache[rows] = (records, cfg)
    records, cfg = _popoto_cache[rows]
    return [r.copy() for r in records], json.loads(json.dumps(cfg))


def popoto_direct(records, cfg, engine, frame=FRAME, sequences=None, recording=None):
    """The same pings framed and assembled here, without transport, straight through the deployment's chain; with
    `sequences`, only the pings of those sequence numbers (the ones a lossy loopback reported), in order. Returns
    (reports, the first of those pings' samples). With `recording`, the chain records them there as `receive` does."""
    from gpusonar.live import NavListener
    src = cfg["source"]
    assembled = hsb.records_from_frames(hsb.frames_from_records(records, frame, lead_seconds=LEAD), src["sonar"],
                                        src.get("sonar_overrides"), sound_speed=src["sound_speed"])
    if sequences is not None:
        assembled = [r for r in assembled if int(r.metadata.sequence) in set(sequences)]
    sent = assembled[0].samples.array.copy()                          # the chain conditions records in place
    nav = NavListener.from_config(cfg["nav"]) if cfg.get("nav") else None
    with LiveChain(dict(cfg["chain"], engine=engine), nav=nav, recording=recording) as chain:
        return chain.run(assembled), sent


def stream_numbers(records, frame=FRAME, per_board=False):
    per = {}
    if per_board:
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            from sonar_live import PER_BOARD_START_STEP
            from sonar_live_hsb import board_map
        finally:
            sys.path.pop(0)
        boards = board_map(records[0])
        per = {"boards": boards, "start_offsets": [-PER_BOARD_START_STEP * k for k in range(len(boards))]}
    st = hsb.FrameStream(records, frame, lead_seconds=LEAD, **per)
    fps = 1.0 / st.frame_seconds
    return {"channels": st.n_channels, "sample_rate": st.sample_rate, "frame_samples": frame, "frame_bytes": st.frame_bytes,
            "frames_per_s": fps, "mbit_s": st.frame_bytes * 8 * fps / 1e6, "frames": st.n_frames,
            "stream_s": st.n_frames * st.frame_seconds, "n_boards": len(st.boards) if st.boards is not None else 1}


@pytest.mark.parametrize("rows", [1, 2, 3])
def test_a_popoto_trial_is_framed_at_its_builds_rate_and_its_pings_come_back(rows):
    """Without Sensor Bridge: the stream of a Popoto build's trial in the loopback's frames carries the build's rate,
    and assembled again at the trial's sound speed it gives back every ping at its transmit time, quantised to the
    stream's 24 bits."""
    records, cfg = popoto_trial(rows)
    builds = {pathlib.Path(b["sonar_file"]).stem: b for b in json.loads((ROOT / "docs" / "handoff" / "hardware_builds.json").read_text())["builds"]}
    build = builds[cfg["source"]["sonar"].removesuffix("_clocks")]
    n = stream_numbers(records)
    assert n["channels"] == build["channels"] == 32 * rows and n["sample_rate"] == build["sample_rate_hz"] == 102400.0
    # 400-sample frames: 256 a second whatever the channel count; the rate is the samples' plus a 128-byte header a frame.
    assert n["frames_per_s"] == pytest.approx(256.0)
    assert n["frame_bytes"] * n["frames_per_s"] == pytest.approx(build["stream"]["payload_bytes_per_s"] + 128 * 256.0)
    src = cfg["source"]
    back = hsb.records_from_frames(hsb.frames_from_records(records, FRAME, lead_seconds=LEAD), src["sonar"], src.get("sonar_overrides"),
                                   sound_speed=src["sound_speed"])
    assert [r.transmit.time_ns for r in back] == [r.transmit.time_ns for r in records]
    lsb = records[0].metadata.adc_full_scale / hsb.FULL_SCALE_COUNTS
    for a, b in zip(back, records):
        assert a.samples.array.shape == b.samples.array.shape
        clipped = np.abs(b.samples.array) >= records[0].metadata.adc_full_scale
        # Half a step of the 24-bit word, plus the float32 rounding of the values (0.53 step measured at 2 and 3 rows).
        assert np.all(np.abs(a.samples.array - b.samples.array)[~clipped] <= 0.55 * lsb)


def test_a_popoto_trial_per_board_frames_carry_each_boards_stream_and_assemble_back():
    """sonar-pnyv: per-board Sensor Bridge framing across all three Popoto builds (4, 8 and 12 boards of 8 channels at
    102.4 kHz: 9728-byte frames at 1024, 2048 and 3072 frames/s on one shared data channel), and round-trip merge +
    assembly of the 1-row trial back to the whole-array pings."""
    for rows, n_boards in ((1, 4), (2, 8), (3, 12)):
        records, cfg = popoto_trial(rows)
        n = stream_numbers(records, FRAME, per_board=True)
        assert n["n_boards"] == n_boards and n["frame_bytes"] == 9728 and n["frame_bytes"] % 128 == 0
        assert n["frames_per_s"] == pytest.approx(256.0 * n_boards)
        rx = hsb.FrameReceiver(cfg["source"]["sonar"], cfg["source"].get("sonar_overrides"),
                               sound_speed=cfg["source"]["sound_speed"], frame_samples=FRAME, boards={})
        assert rx.frames_per_period == n_boards
        assert hsb.queue_frames_for(n["sample_rate"], FRAME) * rx.frames_per_period == 1024 * n_boards
    records, cfg = popoto_trial(1)
    src = cfg["source"]
    tool = frame_timing_tool()
    frames, fps, _ = tool.frames_of(records, FRAME, per_board=True)
    assert fps == pytest.approx(1024.0)
    rx = hsb.FrameReceiver(src["sonar"], src.get("sonar_overrides"), sound_speed=src["sound_speed"],
                           frame_samples=FRAME, boards={})
    got = [r for k, f in enumerate(frames) for r in rx.take(f, {"frame_number": k, "frame_bytes_received": len(f)})] + rx.finish()
    want = hsb.records_from_frames(hsb.frames_from_records(records, FRAME, lead_seconds=LEAD), src["sonar"],
                                   src.get("sonar_overrides"), sound_speed=src["sound_speed"])
    assert [r.transmit.time_ns for r in got] == [r.transmit.time_ns for r in want]
    assert all(np.array_equal(a.samples.array, b.samples.array) for a, b in zip(got, want))


def popoto_loopback(tmp_path, rows, engine, tag, frame=FRAME, socket_buffer=None, queue_s=POPOTO_QUEUE_S, check=True, omp=None,
                    serve_args=(), receiver_core=None, per_board=False):
    """One real-time loopback of a row count's trial: `serve --replay` of its pings, `receive` with the build's
    deployment file, the chain's OpenMP on half the usable CPUs (D-162, D-173); with `receiver_core`, `receive
    --receiver-core` (none by default); with `per_board`, `serve --per-board` and `source.boards: {}`.
    Returns (board, stats, receive process, report path, measurements)."""
    import math

    import yaml
    records, cfg = popoto_trial(rows)
    if per_board:
        cfg["source"] = dict(cfg["source"], boards={})
        serve_args = (*serve_args, "--per-board")
    path = tmp_path / f"{tag}_deploy.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    numbers = stream_numbers(records, frame, per_board=per_board)
    queue = math.ceil(queue_s * numbers["frames_per_s"])
    omp = omp or max(1, usable_cpus() // 2)
    pace = float(os.environ.get("GPUSONAR_HSB_PACE", "1.0"))
    receive_args = ["--chain-omp-threads", str(omp), "--queue", str(queue), "--engine", engine, "--quiet"]
    if socket_buffer:
        receive_args += ["--socket-buffer", str(socket_buffer)]
    if receiver_core is not None:
        receive_args += ["--receiver-core", str(receiver_core)]
    board, stats, receive, report = run_loopback(tmp_path, records, pace, serve_args=serve_args, receive_args=receive_args, tag=tag,
                                                 stream=(str(path),), frame=frame, n_pings=len(records), check=check)
    m = dict(numbers, rows=rows, engine=engine, per_board=per_board, queue_frames=queue, omp=omp, pace=pace, exit=receive.returncode,
             interval_s=(records[1].transmit.time_ns - records[0].transmit.time_ns) * 1e-9)
    if receiver_core is not None:
        m["receiver_core"] = receiver_core
    try:
        worst, floor, median, n = receive_delays(tmp_path, tag)
        m.update(worst_ms=worst, median_ms=median, least_ms=floor, delays=n)
    except (OSError, ValueError, KeyError, AssertionError) as exc:
        m["delay_error"] = f"{type(exc).__name__}: {exc}"
    try:
        log = json.loads((tmp_path / f"{tag}_arrivals.json").read_text())
        m["chain_s"] = [round((b - a) * 1e-9, 3) for a, b in log.get("chain_wall_ns", [])]
    except (OSError, ValueError):
        m["chain_s"] = []
    timing = board.get("timing") or {}
    m.update(sender_max_late_ms=timing.get("max_late_ms"), sender_late_by_a_period=timing.get("frames_late_by_a_period"),
             sender_back_to_back=timing.get("back_to_back_frames"))
    for key in ("reports", "pings", "frames", "frames_lost", "frames_damaged", "frames_late", "dropped_pings", "lost_samples",
                "bad_frames", "packets_dropped", "stopped", "chain_omp_threads"):
        m[key] = stats.get(key)
    if stats.get("boards") is not None:
        m["boards"] = {k: stats["boards"].get(k) for k in ("merged_blocks", "dropped_blocks", "zero_filled_blocks", "bad_blocks")}
    m["socket"] = stats.get("socket")
    m["udp"] = stats.get("udp_counters")
    m["cpu_throttled_during"] = (stats.get("cpu") or {}).get("nr_throttled_during")
    m["nr_throttled_delta"] = stats.get("nr_throttled_delta")
    if receive.returncode != 0:
        m["stderr"] = receive.stderr[-600:]
    return board, stats, receive, report, m


# What a Popoto-rate loopback is held to, and what it is not (D-186). Measured on Hugging Face a10g-large jobs (12-CPU
# quota, rmem_max 212,992 B; no L4 was available), 210 real-time runs with the C++ and Python engines
# (6b063a21d0582cfbbefd60a3, 6b0641ce1460ffe1d5e98956): frames were lost in 5 to 8 runs of 10 at 32 channels and in
# every run at 64 and 96, with the default socket buffer, with the buffer doubled to 425,984 B (--socket-buffer
# 212992, what the container's rmem_max allows), with 200-sample frames, and with the chain's OpenMP on 2 threads as on
# 6. Every datagram lost was refused by the receiver's full socket buffer (the socket's kernel drop count equals
# RcvbufErrors in all 210 runs); the chain kept up (C++: 0.13, 1.4 and 2.2 s a ping against 3 s); the worst receive
# delay of a run was 1.2 to 99 ms, against 0.8 to 3.5 ms for flank_32 on the same machines. So what holds here is asserted:
# losses only as counted refusals of the socket buffer, every ping accounted for, nothing malformed, the chain in real
# time, and the reports of the pings that came through equal to the same pings straight through the chain. A run that
# loses nothing passes; one that loses frames ends as an expected failure (xfail) with its numbers, so the loss stays
# visible in the summary. A deployed host needs what Sensor Bridge's own setup guide asks (DEPLOYMENT.md).
POPOTO_START_S = 0.25          # of stream after the receiver connects in which start-up loss is expected (D-187); LEAD is 1 s


def popoto_startup_loss(tmp_path, tag, start_frames):
    """(frame numbers that never arrived, worst receive delay in ms over the frames from `start_frames` on) of a
    loopback, from its send and arrival logs."""
    send = {row[0]: row[1] for row in json.loads((tmp_path / f"{tag}_send.json").read_text())["rows"]}
    arrived = {row[0]: row[1] for row in json.loads((tmp_path / f"{tag}_arrivals.json").read_text())["rows"]}
    missing = [k for k in range(0, max(arrived) + 1) if k not in arrived]
    after = [(arrived[k] - send[k]) * 1e-6 for k in arrived if k in send and k >= start_frames]
    return missing, (max(after) if after else float("nan"))


def popoto_start_only(missing, damaged, frames_damaged, frames_per_s, start_s=POPOTO_START_S):
    """Whether a loopback's loss is start-up loss only (D-187; damaged frames: sonar-h0e, the owner's "accept it if the
    index confirms"): something was lost, every frame that never arrived (`missing`) and every damaged frame (`damaged`,
    the receiver's `damaged_frames`) lies in the first `start_s` of stream, and every damaged frame's number is known
    (`frames_damaged` counted no more than `damaged` lists: beyond its 16, or without a frame number, it is not)."""
    if len(damaged) < frames_damaged:
        return False
    lost = list(missing) + list(damaged)
    return bool(lost) and max(lost) < start_s * frames_per_s


def test_start_up_loss_is_accepted_only_where_every_index_confirms_it():
    """sonar-h0e: popoto_start_only, the Popoto loopback's acceptance, at 256 frames a second (the first 0.25 s: frames 0
    to 63). A damaged frame in that window is start-up loss as a missing one is, also with no frame missing: the owner's
    rule places the loss by its index, and a frame that arrived in part lost its samples as one that never arrived."""
    fps = 256.0
    assert popoto_start_only([1, 2], [3], 1, fps)                     # the three L4 runs of job 6b0681011460ffe1d5e9f89f
    assert popoto_start_only([1, 2], [], 0, fps)                      # D-187's case
    assert popoto_start_only([], [3], 1, fps)
    assert popoto_start_only([], [63], 1, fps) and not popoto_start_only([], [64], 1, fps)
    assert not popoto_start_only([1, 2], [500], 1, fps)               # damaged later: not start-up loss
    assert not popoto_start_only([1, 2, 500], [], 0, fps)
    assert not popoto_start_only([1, 2], [3], 2, fps)                 # one damaged frame's number not known
    assert not popoto_start_only([1, 2], list(range(3, 19)), 17, fps)   # the list's 16 are all early, the 17th unknown
    assert popoto_start_only([1, 2], list(range(3, 19)), 16, fps)
    assert not popoto_start_only([], [], 0, fps)                      # nothing lost: lossless, not start-up loss


POPOTO_ENGINES = [(1, "cpp"), (2, "cpp"), (3, "cpp"), (1, "python"), (2, "python"), (3, "python")]
# (3, "python") was left out until D-190 (sonar-h1f). On a10g-large (D-186, jobs 6b063a21d0582cfbbefd60a3 and
# 6b0641ce1460ffe1d5e98956) the Python engine took 2.64 s a ping after the first (median; at most 2.91) of the trial's
# 3 s, and the receiver's queue overflowed: 368 frames lost in the median run of 10, at most 721 (RESULTS.md).
# HsbLiveApp runs every operator on one thread (Holoscan's greedy scheduler), so no frame is taken while the chain works
# on a ping. Since D-190 the frame path decodes only the rows a window takes and the Python engine resamples a board's
# rows together, the outputs the same to the bit. On an L4 (job 6b06cd69b6a90bbe997d1b7a, 4 runs each way) the Python
# engine at 96 channels went from 2.06-2.20 s a ping after the first (first ping 2.53-2.56) to 0.42-0.47 s (0.99-1.02),
# and lost only its first 2 to 4 frames (D-187) both ways. Not re-measured on a10g-large.


@pytest.mark.parametrize("rows,engine", POPOTO_ENGINES)
def test_loopback_at_a_popoto_builds_channel_count_and_rate_gives_the_direct_chains_reports(tmp_path, rows, engine):
    """sonar-x8v: a Popoto build's trial through Sensor Bridge's emulator and Linux receiver at real time, at its
    build's 32, 64 or 96 channels and 102.4 kHz, received with its deployment file: the chain keeps up, every ping is
    accounted for, any loss is the socket buffer's and counted, and the reported pings give the direct chain's reports.
    It passes with no loss, or with start-up loss only (D-187): every frame that never arrived and every frame that
    arrived damaged (sonar-h0e: its number from the receiver's `damaged_frames`, all of them known) lies in the first
    POPOTO_START_S of stream, every ping was reported and the worst delay after that start is under 5 ms. Any other loss
    makes the test an expected failure that says how many frames and which damaged (see above)."""
    reason = sensor_bridge_reason()
    if reason:
        pytest.skip(reason)
    records, cfg = popoto_trial(rows)
    n = len(records)
    _, stats, receive, report, m = popoto_loopback(tmp_path, rows, engine, tag=f"popoto{rows}", check=False)
    print("POPOTO", json.dumps(m))
    assert receive.returncode in (0, 3), receive.stderr[-3000:]     # 3: fewer pings reported than sent, said on stderr
    assert m["chain_omp_threads"] in (m["omp"], "no OpenMP runtime")
    assert stats["stopped"] == "pings" and stats["bad_frames"] == 0
    assert stats["pings"] + stats["dropped_pings"] + stats["pings_discarded_at_stop"] == n
    assert (receive.returncode == 3) == (stats["reports"] < n) and stats["reports"] == stats["pings"]
    # Every datagram lost was refused by the receiver's full socket buffer (the kernel's count for that socket).
    assert stats["socket"]["found"] and stats["socket"]["drops"] == stats["udp_counters"]["RcvbufErrors"]
    lossless = stats["frames_lost"] == 0 and stats["frames_damaged"] == 0 and stats["socket"]["drops"] == 0
    assert lossless or stats["socket"]["drops"] > 0                  # a loss with no refused datagram is another fault
    assert -1.0 < m["least_ms"] and m["median_ms"] < 2.0               # the two clocks agree (receive_delays)
    # Real time: the chain takes less than a ping interval on every ping after the first (which pays for set-up).
    assert max(m["chain_s"][1:]) < m["interval_s"], m["chain_s"]
    got = lines(report)
    assert len(got) == stats["reports"] and got, "no ping came through"
    direct, _ = popoto_direct(records, cfg, engine, sequences=[r["sequence"] for r in got], recording=str(tmp_path / "direct.h5"))
    assert len(direct) == len(got)
    assert all(r["sync"]["ok"] for r in got if "sync" in r)
    assert_same_reports(got, direct)
    # What `receive` recorded is what the same chain records of the same pings without transport. (Not the assembled
    # samples themselves: with a Popoto deployment the recording differs from them by float32 rounding, 2e-9 to 7e-9 V
    # measured, transport or not.)
    raw = list(gs.sources.make_source({"type": "container", "path": str(tmp_path / f"popoto{rows}.h5")}))
    ref = list(gs.sources.make_source({"type": "container", "path": str(tmp_path / "direct.h5")}))
    assert len(raw) == len(ref) == len(got)
    assert all(np.array_equal(a.samples.array, b.samples.array) for a, b in zip(raw, ref))
    # D-187: where the loss is. In every run located (L4 and a10g-large, 52 runs) the frames lost were the first ones
    # after the receiver connected, before the first ping's window: Sensor Bridge's receiver thread is not yet reading
    # while it allocates its queue. Such a run passes if, after that start, nothing is lost and the delay bound holds.
    # sonar-h0e (the owner: "accept it if the index confirms"): a frame that arrived damaged is start-up loss too when
    # its number is in that start; on an L4 3 runs of 15 lost frames 1 and 2 and had 1 frame damaged, its number then
    # not logged (job 6b0681011460ffe1d5e9f89f). A damaged frame later, or one whose number is not known, is not.
    missing, worst_after = popoto_startup_loss(tmp_path, f"popoto{rows}", POPOTO_START_S * m["frames_per_s"])
    damaged = stats["damaged_frames"]
    print("POPOTO_START", json.dumps({"rows": rows, "engine": engine, "frames_lost": stats["frames_lost"], "missing": missing[:32],
                                      "frames_damaged": stats["frames_damaged"], "damaged": damaged,
                                      "worst_ms_after_start": worst_after, "worst_ms": m["worst_ms"],
                                      "nr_throttled_delta": m["nr_throttled_delta"]}))
    only_at_start = popoto_start_only(missing, damaged, stats["frames_damaged"], m["frames_per_s"]) \
        and len(missing) == stats["frames_lost"] and stats["reports"] == n
    if only_at_start and worst_after < 5.0:
        return
    if not lossless or m["worst_ms"] >= 5.0:
        pytest.xfail(f"measured limit (D-186): {rows * 32} channels at 102.4 kHz lost {stats['frames_lost']} frames "
                     f"({stats['frames_damaged']} damaged: frames {damaged}, {stats['socket']['drops']} datagrams refused by a "
                     f"{stats['socket']['rcvbuf']}-byte socket buffer), {stats['dropped_pings']} of {n} pings; worst receive "
                     f"delay {m['worst_ms']:.1f} ms (flank_32's bound 5 ms, nr_throttled_delta={m['nr_throttled_delta']})")


def frame_timing_tool():
    sys.path.insert(0, str(ROOT / "tools"))
    import hsb_frame_timing
    return hsb_frame_timing


def test_the_frame_timing_harness_emulates_the_one_thread_schedule_and_its_queue():
    """sonar-h1f: tools/hsb_frame_timing.py's emulation of HsbLiveApp's one thread, with chain times given. A chain that
    takes 0.1 s a ping loses nothing; one whose first ping takes 6 s overflows the 4 s queue, and every frame the queue
    dropped is one the receiver counts lost (the frames before the first ping's end were all taken by then)."""
    tool = frame_timing_tool()
    records, cfg = popoto_trial(1)
    assert tool.POPOTO == POPOTO and tool.LEAD == LEAD
    frames, fps, interval = tool.frames_of(records, FRAME)
    assert fps == pytest.approx(256.0) and interval == pytest.approx(3.0) and len(frames) == stream_numbers(records)["frames"]
    queue = hsb.queue_frames_for(stream_numbers(records)["sample_rate"], FRAME)
    quick = tool.serial_schedule(frames, cfg, FRAME, fps, queue, chain_seconds=[0.1])
    assert quick["frames_dropped_by_the_queue"] == 0 and quick["pings"] == len(records)
    assert quick["chain_s"] == [0.1] * len(records)
    assert quick["frames_lost_by_the_receiver"] == 0 and quick["peak_backlog_frames"] < 64
    slow = tool.serial_schedule(frames, cfg, FRAME, fps, queue, chain_seconds=[6.0, 0.1])
    assert slow["frames_dropped_by_the_queue"] > 0 and slow["peak_backlog_frames"] == queue
    assert slow["frames_lost_by_the_receiver"] == slow["frames_dropped_by_the_queue"]
    assert slow["pings"] + slow["dropped_pings"] == len(records)
    rows = tool.frame_path_timing(frames[:300], cfg, FRAME, fps, interval, repeats=1)
    assert rows[0]["frames"] == 300 and rows[0]["all_ms"]["n"] == 300
    # --per-board (sonar-bwu): the four boards' frames, merged by the frame path (source.boards: {}); every ping back.
    per, per_fps, _ = tool.frames_of(records, FRAME, per_board=True)
    assert per_fps == pytest.approx(4 * fps) and {len(f) for f in per} == {128 + 3 * FRAME * 8}
    cfg_boards = dict(cfg, source=dict(cfg["source"], boards={}))
    rows = tool.frame_path_timing(per, cfg_boards, FRAME, per_fps, interval, repeats=1)
    assert rows[0]["pings"] == len(records) and rows[0]["frames"] == len(per)


@pytest.mark.skipif(os.environ.get("GPUSONAR_HSB_TIMING") != "1", reason="a measurement, run with GPUSONAR_HSB_TIMING=1")
def test_frame_path_timing_study():
    """sonar-h1f, sonar-pnyv: the receive path's cost a frame and the one-thread schedule with each engine's chain on
    this host (a GPU's where there is one), for whole-array and per-board frames, one line each (HSB_TIMING {...}).
    Measures; asserts nothing. GPUSONAR_HSB_TIMING_ROWS ("3"), _ENGINES ("python,cpp")."""
    import math
    tool = frame_timing_tool()
    for rows in [int(x) for x in os.environ.get("GPUSONAR_HSB_TIMING_ROWS", "3").split(",")]:
        records, base_cfg = popoto_trial(rows)
        for per_board in (False, True):
            cfg = dict(base_cfg, source=dict(base_cfg["source"], **({"boards": {}} if per_board else {})))
            frames, fps, interval = tool.frames_of(records, FRAME, per_board=per_board)
            for row in tool.frame_path_timing(frames, cfg, FRAME, fps, interval, repeats=3):
                print("HSB_TIMING " + json.dumps(dict(row, rows=rows, per_board=per_board, what="frame_path")), flush=True)
            for engine in os.environ.get("GPUSONAR_HSB_TIMING_ENGINES", "python,cpp").split(","):
                chain = tool.make_chain(cfg, engine)
                try:
                    out = tool.serial_schedule(frames, cfg, FRAME, fps, math.ceil(POPOTO_QUEUE_S * fps), chain)
                finally:
                    chain.close()
                print("HSB_TIMING " + json.dumps(dict(out, rows=rows, per_board=per_board, engine=engine, what="serial_schedule")), flush=True)


@pytest.mark.skipif(os.environ.get("GPUSONAR_HSB_TIMING") != "1", reason="a measurement, run with GPUSONAR_HSB_TIMING=1")
def test_per_board_popoto_sensor_bridge_timing_study(tmp_path):
    """sonar-pnyv: per-board frames (4, 8 and 12 boards of 8 channels at 1024, 2048 and 3072 frames/s) vs whole-array
    frames (256 frames/s) through Sensor Bridge's emulator and LinuxReceiverOp at a Popoto build's rate, isolating Sensor
    Bridge's own per-frame cost (HSB_TIMING {...}). Measures; asserts nothing about transport loss."""
    reason = sensor_bridge_reason()
    if reason:
        pytest.skip(reason)
    tool = frame_timing_tool()
    rows_list = [int(x) for x in os.environ.get("GPUSONAR_HSB_TIMING_ROWS", "1,2,3").split(",")]
    engines = os.environ.get("GPUSONAR_HSB_TIMING_ENGINES", "cpp").split(",")
    for rows in rows_list:
        records, base_cfg = popoto_trial(rows)
        for per_board in (False, True):
            cfg = dict(base_cfg, source=dict(base_cfg["source"], **({"boards": {}} if per_board else {})))
            frames, fps, interval = tool.frames_of(records, FRAME, per_board=per_board)
            host_fp = tool.frame_path_timing(frames, cfg, FRAME, fps, interval, repeats=1)[0]
            for engine in engines:
                tag = f"pb_timing_{rows}_{int(per_board)}_{engine}"
                _, _, _, _, m = popoto_loopback(tmp_path, rows, engine, tag, frame=FRAME, check=False, per_board=per_board)
                m["host_frame_path_s_per_interval"] = host_fp["seconds_a_ping_interval"]
                m["host_frame_p50_ms"] = host_fp["all_ms"].get("p50")
                print("HSB_TIMING " + json.dumps(dict(m, what="sensor_bridge_loopback")), flush=True)
                for f in tmp_path.glob(f"{tag}*.h5"):
                    f.unlink()


def popoto_loss_location(tmp_path, tag, rows, frame=FRAME, width=4):
    """sonar-bep: where in a ping's cycle a Popoto-rate loopback loses frames, from the sender's and the receiver's
    per-frame logs and the chain's run times. A frame's `phase_s` is its place in the stream after the ping's
    transmit (the window is `window_s`). For every frame number missing from the arrival log: the phase, whether the
    board sent it while the chain ran on a ping (and how long into that run), and the sender's lateness, gap and send
    time over the frames around it. Over the whole run, per second of phase: frames missing, and the worst sender
    lateness, sender gap, send-call time and receive delay."""
    records, _ = popoto_trial(rows)
    n = stream_numbers(records, frame)
    period = 1.0 / n["frames_per_s"]
    interval = (records[1].transmit.time_ns - records[0].transmit.time_ns) * 1e-9
    r0 = records[0]
    window = [float(r0.samples.start_time), float(r0.samples.start_time) + r0.samples.array.shape[0] / n["sample_rate"]]
    send_log = json.loads((tmp_path / f"{tag}_send.json").read_text())
    send = {row[0]: row for row in send_log["rows"]}
    log = json.loads((tmp_path / f"{tag}_arrivals.json").read_text())
    arrived = {row[0]: row for row in log["rows"]}
    chain = log["chain_wall_ns"]
    first, last = min(arrived), max(arrived)
    missing = [k for k in range(first, last + 1) if k not in arrived]
    phase = lambda k: (k * period - LEAD) % interval                  # noqa: E731
    bins = {}
    for k in range(first, last + 1):
        b = bins.setdefault(int(phase(k)), {"frames": 0, "missing": 0, "late_ms": 0.0, "gap_ms": 0.0, "send_ms": 0.0, "delay_ms": 0.0})
        b["frames"] += 1
        b["missing"] += k not in arrived
        if k in send:
            b["late_ms"], b["gap_ms"] = max(b["late_ms"], send[k][2]), max(b["gap_ms"], send[k][3])
            b["send_ms"] = max(b["send_ms"], send[k][4])
            if k in arrived:
                b["delay_ms"] = max(b["delay_ms"], round((arrived[k][1] - send[k][1]) * 1e-6, 3))
    detail = []
    for k in missing[:24]:
        t = send[k][1] if k in send else None
        into = [(i, round((t - a) * 1e-6, 1)) for i, (a, b) in enumerate(chain) if t is not None and a <= t <= b]
        since = [round((t - b) * 1e-6, 1) for a, b in chain if t is not None and t > b]
        around = range(k - width, k + width + 1)
        detail.append({"frame": k, "phase_s": round(phase(k), 4), "chain_run_and_ms_into_it": into[0] if into else None,
                       "ms_after_last_chain_run": since[-1] if since and not into else None,
                       "late_ms": [send[j][2] if j in send else None for j in around],
                       "gap_ms": [send[j][3] if j in send else None for j in around],
                       "send_ms": [send[j][4] if j in send else None for j in around],
                       "delay_ms": [round((arrived[j][1] - send[j][1]) * 1e-6, 2) if j in arrived and j in send else None for j in around]})
    starts = [round(((a - send[first + 1][1]) * 1e-9 + (first + 1) * period - LEAD) % interval, 3) for a, _ in chain] if first + 1 in send else []
    return {"period_ms": 1e3 * period, "interval_s": interval, "window_s": window, "frames": last - first + 1,
            "missing": len(missing), "missing_phase_s": [round(phase(k), 3) for k in missing[:64]],
            "chain_start_phase_s": starts, "chain_s": [round((b - a) * 1e-9, 3) for a, b in chain],
            "missing_frames": missing[:64], "by_second_of_phase": {str(s): bins[s] for s in sorted(bins)}, "detail": detail[:6]}


def test_the_loss_location_places_missing_frames_in_the_pings_cycle(tmp_path):
    """Without Sensor Bridge: from made-up logs of a one-row run in which frames 300 and 301 never arrived and the
    board sent them 0.2 s into the chain's run on ping 0, the study's reading says so."""
    records, _ = popoto_trial(1)
    period = 1.0 / stream_numbers(records)["frames_per_s"]
    t0 = 1_700_000_000_000_000_000
    wall = lambda k: t0 + int(round(k * period * 1e9))                # noqa: E731
    rows = [[k, wall(k), 0.01, 1e3 * period, 0.3] for k in range(1, 1000)]
    rows[299][2:] = [9.0, 12.9, 0.4]                                   # frame 300: 9 ms late
    (tmp_path / "t_send.json").write_text(json.dumps({"rows": rows}))
    got = [[k, wall(k) + 300_000, 28, 38528] for k in range(0, 1000) if k not in (300, 301)]
    chain = [[wall(300) - 200_000_000, wall(300) + 100_000_000]]
    (tmp_path / "t_arrivals.json").write_text(json.dumps({"rows": got, "chain_wall_ns": chain}))
    w = popoto_loss_location(tmp_path, "t", 1)
    assert w["missing"] == 2 and [d["frame"] for d in w["detail"]] == [300, 301]
    assert w["detail"][0]["phase_s"] == pytest.approx((300 * period - LEAD) % w["interval_s"], abs=1e-4)
    assert w["detail"][0]["chain_run_and_ms_into_it"] == [0, 200.0] or w["detail"][0]["chain_run_and_ms_into_it"] == (0, 200.0)
    assert w["detail"][0]["late_ms"][4] == 9.0 and w["detail"][0]["delay_ms"][3] == pytest.approx(0.3)
    assert sum(b["missing"] for b in w["by_second_of_phase"].values()) == 2
    assert sum(b["frames"] for b in w["by_second_of_phase"].values()) == 1000
    assert popoto_startup_loss(tmp_path, "t", 64) == ([300, 301], pytest.approx(0.3))
    assert w["chain_s"] == [0.3] and w["interval_s"] == pytest.approx(3.0)


@pytest.mark.skipif(os.environ.get("GPUSONAR_HSB_STUDY") != "1", reason="a measurement, run with GPUSONAR_HSB_STUDY=1")
def test_popoto_rate_loopback_study(tmp_path):
    """sonar-x8v: Popoto-rate loopbacks repeated, one line per run (POPOTO_STUDY {...}). Measures; asserts nothing
    about the transport. GPUSONAR_HSB_STUDY_RUNS (10), _ROWS ("1,2,3"), _ENGINES ("cpp"), _CONFIGS (space-separated
    frame:buffer:queue_s[:omp[:catch_up]], buffer "def" or a --socket-buffer in bytes, omp "half" or a thread count,
    catch_up "spread" or "burst"; default "400:def:4"), _BUDGET_S (seconds after which no run starts; 5400),
    _RECEIVER_CORE (a core for `receive --receiver-core` in every run; unset: none, as before). On a host set up as
    Sensor Bridge's guide asks, tools/hsb_host_check.py prints this study's command for that host (sonar-02c)."""
    reason = sensor_bridge_reason()
    if reason:
        pytest.skip(reason)
    runs = int(os.environ.get("GPUSONAR_HSB_STUDY_RUNS", "10"))
    rows_list = [int(x) for x in os.environ.get("GPUSONAR_HSB_STUDY_ROWS", "1,2,3").split(",")]
    engines = os.environ.get("GPUSONAR_HSB_STUDY_ENGINES", "cpp").split(",")
    configs = os.environ.get("GPUSONAR_HSB_STUDY_CONFIGS", "400:def:4").split()
    budget = float(os.environ.get("GPUSONAR_HSB_STUDY_BUDGET_S", "5400"))
    core = os.environ.get("GPUSONAR_HSB_STUDY_RECEIVER_CORE")
    core = int(core) if core not in (None, "") else None
    isolated = pathlib.Path("/sys/devices/system/cpu/isolated")
    print("cpus: affinity", len(os.sched_getaffinity(0)), "usable", usable_cpus(), "rmem",
          {k: pathlib.Path(f"/proc/sys/net/core/{k}").read_text().strip() for k in ("rmem_default", "rmem_max")},
          "isolated", repr(isolated.read_text().strip()) if isolated.exists() else None, "receiver_core", core, flush=True)
    for rows in rows_list:
        popoto_trial(rows)                                             # simulated before the clock starts
    t0 = time.time()
    for k in range(runs):
        for cfg_text in configs:
            frame, buffer, queue_s, *more = cfg_text.split(":")
            omp = None if not more or more[0] == "half" else int(more[0])
            catch = ("--catch-up", more[1]) if len(more) > 1 else ()
            for rows in rows_list:
                for engine in engines:
                    if time.time() - t0 > budget:
                        print("POPOTO_STUDY budget reached", flush=True)
                        return
                    tag = f"s{k}_{cfg_text.replace(':', '_')}_{rows}_{engine}"
                    _, _, _, _, m = popoto_loopback(tmp_path, rows, engine, tag, frame=int(frame),
                                                    socket_buffer=None if buffer == "def" else int(buffer), queue_s=float(queue_s),
                                                    check=False, omp=omp, serve_args=catch, receiver_core=core)
                    m.update(run=k, config=cfg_text)
                    print("POPOTO_STUDY " + json.dumps(m), flush=True)
                    try:
                        where = popoto_loss_location(tmp_path, tag, rows, int(frame))
                        print("POPOTO_LOSS " + json.dumps(dict(where, run=k, config=cfg_text, rows=rows, engine=engine)), flush=True)
                    except (OSError, ValueError, KeyError, IndexError) as exc:
                        print(f"POPOTO_LOSS failed {type(exc).__name__}: {exc}", flush=True)
                    for f in tmp_path.glob(f"{tag}*.h5"):
                        f.unlink()                                     # the disk: recordings are not needed here


def loss_around(tmp_path, tag, stats, board, width=3):
    """For each frame the receiver missed or got damaged: the sender's lateness and gap before it, and the
    arrival times of the frames around it (ms after the frame before)."""
    send = {row[0]: row for row in json.loads((tmp_path / f"{tag}_send.json").read_text())["rows"]}
    log = json.loads((tmp_path / f"{tag}_arrivals.json").read_text())
    arrived = {row[0]: row for row in log["rows"]}
    chain = log["chain_wall_ns"]
    out = []
    for k in stats["trouble_frames"]:
        frames = range(k - width, k + width + 1)
        t = send[k][1] if k in send else None
        during = [i for i, (a, b) in enumerate(chain) if t is not None and a <= t <= b]
        after = [round((t - b) * 1e-6, 1) for a, b in chain if t is not None and t > b]
        out.append({"frame": k, "sent_during_chain_run_of_ping": during, "ms_after_last_chain_run": after[-1] if after else None,
                    "chain_runs_ms": [round((b - a) * 1e-6, 1) for a, b in chain],
                    "sender_late_ms": [send[j][2] if j in send else None for j in frames],
                    "sender_gap_ms": [send[j][3] if j in send else None for j in frames],
                    "arrived": [j in arrived for j in frames],
                    "packets": [arrived[j][2] if j in arrived else None for j in frames]})
    return out


@pytest.mark.skipif(os.environ.get("GPUSONAR_HSB_STUDY") != "1", reason="a measurement, run with GPUSONAR_HSB_STUDY=1")
def test_loopback_loss_study(pings, tmp_path):
    """Why real time loses datagrams (STATUS open item 34). Each run prints what the sender, the
    receiver's socket and the kernel saw. Measures, asserts nothing about the transport."""
    reason = sensor_bridge_reason()
    if reason:
        pytest.skip(reason)
    import shutil
    cores = sorted(os.sched_getaffinity(0))
    receiver_core = 2 if 2 in cores else cores[-1]
    away = ",".join(str(c) for c in cores if c != receiver_core)
    print("cores:", cores, "cpu_count:", os.cpu_count(), "cpu:", hsb.cpu_throttling(), "rmem:",
          {k: pathlib.Path(f"/proc/sys/net/core/{k}").read_text().strip() for k in ("rmem_default", "rmem_max")})
    one = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    burst = ("--catch-up", "burst")
    # The kernel doubles a buffer it is asked for (socket(7)): 53248 asked is 106496, half the default.
    half = ("--socket-buffer", "53248")
    runs = [*[("pace 1.0", 1.0, (), (), ())] * 6,
            ("pace 1.0, catch-up burst (before)", 1.0, burst, (), ()),
            ("pace 1.0, catch-up burst (before)", 1.0, burst, (), ()),
            ("pace 1.0, catch-up burst (before)", 1.0, burst, (), ()),
            ("pace 1.0, receive buffer halved", 1.0, (), half, ()),
            ("pace 1.0, receive buffer halved", 1.0, (), half, ()),
            ("pace 1.0, chain on one thread, catch-up burst", 1.0, burst, (), (), one),
            ("pace 1.0, chain on one thread, catch-up burst", 1.0, burst, (), (), one),
            ("pace 1.0, sender off the receiver's core", 1.0, (), ("--receiver-core", str(receiver_core)),
             ("taskset", "-c", away) if shutil.which("taskset") and away else ())]
    table = []
    for i, (name, pace, serve_args, receive_args, prefix, *receive_env) in enumerate(runs):
        tag = f"study{i}"
        board, stats, _, _ = run_loopback(tmp_path, pings, pace, serve_args, receive_args, prefix, tag=tag,
                                          receive_env=receive_env[0] if receive_env else None)
        row = {"run": name, "frames": stats["frames"], "lost": stats["frames_lost"], "damaged": stats["frames_damaged"],
               "datagrams_dropped": stats["packets_dropped"], "pings": stats["pings"], "socket": stats["socket"],
               "udp": stats["udp_counters"], "cpu_throttled_during": stats["cpu"].get("nr_throttled_during"),
               "sender": board["timing"], "around_losses": loss_around(tmp_path, tag, stats, board)}
        print("STUDY", json.dumps(row))
        table.append(row)
    print("STUDY SUMMARY")
    for r in table:
        t = r["sender"]
        print(f"  {r['run']:42s} lost {r['lost']} damaged {r['damaged']} datagrams {r['datagrams_dropped']:3d} "
              f"socket drops {r['socket']['drops']} rcvbuf {r['socket']['rcvbuf']} RcvbufErrors {r['udp'].get('RcvbufErrors')} "
              f"sender late>period {t.get('frames_late_by_a_period')} back-to-back {t.get('back_to_back_frames')} "
              f"max late {t.get('max_late_ms', 0):.1f} ms max gc {t.get('max_gc_ms', 0):.1f} ms")


def test_hsb_live_app_clamps_linux_receiver_pages_at_4096_while_keeping_queue_budget(monkeypatch):
    """sonar-sjvq: 8- and 12-board Popoto per-board streams ask for 8192 and 12288 frames of holding budget
    (4 s at 2048 and 3072 frames/s), while Sensor Bridge 2.7.0's LinuxReceiverOp refuses pages > 4096 or
    queue_size > pages. HsbLiveApp keeps queue_frames at 8192 / 12288 and clamps LinuxReceiverOp's pages and
    queue_size at HSB_MAX_PAGES (4096)."""
    import types

    assert hsb.HSB_MAX_PAGES == 4096
    assert hsb.receiver_pages_for(640) == 640
    assert hsb.receiver_pages_for(4096) == 4096
    assert hsb.receiver_pages_for(8192) == 4096
    assert hsb.receiver_pages_for(12288) == 12288 if False else hsb.receiver_pages_for(12288) == 4096
    with pytest.raises(ValueError, match="queue_frames"):
        hsb.receiver_pages_for(0)

    seen_calls = []

    def strict_linux_receiver_op(fragment, *conditions, pages, queue_size, **kwargs):
        if pages > 4096:
            raise RuntimeError(f"pages={pages} can be at most 4096")
        if queue_size > pages:
            raise RuntimeError(f"queue_size={queue_size} cannot exceed pages={pages}")
        seen_calls.append({"pages": pages, "queue_size": queue_size, "frame_size": kwargs["frame_size"]})
        return ("rx", pages, queue_size)

    class StandInAppBase:
        def __init__(self):
            self.flows = []
            self.ops = []

        def add_flow(self, a, b, ports):
            self.flows.append((a, b, ports))

        def add_operator(self, op):
            self.ops.append(op)

    class StandInOpBase:
        def __init__(self, fragment, *args, name="", **kwargs):
            self.fragment = fragment
            self.name = name

    hololink_mod = types.ModuleType("hololink")
    hololink_mod.operators = types.SimpleNamespace(LinuxReceiverOp=strict_linux_receiver_op)
    cond_mod = types.ModuleType("holoscan.conditions")
    cond_mod.BooleanCondition = lambda frag, name="", enable_tick=True: types.SimpleNamespace(
        name=name, enable_tick=enable_tick, disable_tick=lambda: None
    )
    cond_mod.PeriodicCondition = lambda frag, recess_period=None, name="": types.SimpleNamespace(
        name=name, recess_period=recess_period
    )
    holoscan_mod = types.ModuleType("holoscan")
    holoscan_mod.conditions = cond_mod
    monkeypatch.setitem(sys.modules, "hololink", hololink_mod)
    monkeypatch.setitem(sys.modules, "holoscan", holoscan_mod)
    monkeypatch.setitem(sys.modules, "holoscan.conditions", cond_mod)

    _, _, _, AppCls = hsb._make_hsb_classes(StandInAppBase, StandInOpBase)
    cuda = types.SimpleNamespace(context=0)

    for sonar_name, n_boards, want_queue in (
        ("popoto_testauv_1row", 4, 4096),
        ("popoto_static_2row", 8, 8192),
        ("popoto_static_3row", 12, 12288),
    ):
        seen_calls.clear()
        rx = hsb.FrameReceiver(sonar_name, frame_samples=FRAME, boards={})
        assert rx.frames_per_period == n_boards and rx.frame_bytes == 9728
        app = AppCls(None, rx, "ch", cuda, rx.frame_bytes, n_pings=4)
        assert app.queue_frames == want_queue and app._queue == want_queue
        assert app.receiver_pages == 4096
        app.compose()
        assert seen_calls == [{"pages": 4096, "queue_size": 4096, "frame_size": 9728}]


def test_cgroup_nr_throttled_delta_is_reported_in_delay_bound_failure(tmp_path):
    """sonar-4zx: cgroup_nr_throttled reads nr_throttled from cgroup v2 cpu.stat (or returns None when absent),
    and delay_bound_message reports nr_throttled_delta alongside the unchanged 5.0 ms bound."""
    missing = tmp_path / "missing.stat"
    assert cgroup_nr_throttled(missing) is None
    stat = tmp_path / "cpu.stat"
    stat.write_text("usage_usec 120000\nnr_periods 80\nnr_throttled 14\nthrottled_usec 45000\n", encoding="ascii")
    before = cgroup_nr_throttled(stat)
    stat.write_text("usage_usec 240000\nnr_periods 160\nnr_throttled 19\nthrottled_usec 92000\n", encoding="ascii")
    after = cgroup_nr_throttled(stat)
    assert (before, after, after - before) == (14, 19, 5)
    msg = delay_bound_message(6.35, 0.24, 0.21, after - before)
    assert "6.35 ms >= 5.0 ms" in msg and "nr_throttled_delta=5" in msg
    assert "nr_throttled_delta=None" in delay_bound_message(5.10, 0.22, 0.20, None)


def test_warm_chain_has_no_side_effects_and_min_lead_s_counts_early_transmits(tmp_path, pings, monkeypatch):
    """sonar-6rs: warm_chain warms a throwaway sibling chain without advancing chain.pings, sync state, report files
    or recordings; min_lead_s (default 0.0) counts transmits within min_lead_s of the first received sample in
    pings_inside_lead and emits one RuntimeWarning across PingAssembler, PingAssemblerCpp, FlankUdpSource,
    FrameReceiver and sonar_live_hsb.py receive."""
    from gpusonar.sonar import SonarModel
    from gpusonar.sources import PingAssembler, make_source

    rx = hsb.FrameReceiver("flank_32", OVERRIDES, frame_samples=FRAME)
    rep_path = tmp_path / "warm_rep.jsonl"
    rec_path = tmp_path / "warm_rec.h5"
    for engine in ("python", "cpp"):
        with LiveChain(dict(CHAIN, engine=engine, sync={"sonar": "popoto_4x8"}), report_path=str(rep_path), recording=str(rec_path)) as chain:
            elapsed = hsb.warm_chain(chain, rx)
            assert elapsed > 0.0
            assert chain.pings == 0
        assert not rep_path.exists() or rep_path.read_text() == ""
        assert list(gs.sources.make_source({"type": "container", "path": str(rec_path)})) == []
        rep_path.unlink(missing_ok=True)
        rec_path.unlink(missing_ok=True)

    # Early transmit (lead 0.05 s < min_lead_s 0.25 s) vs sufficient lead (0.50 s >= 0.25 s).
    sonar = SonarModel.load("flank_32", OVERRIDES)
    short_lead_frames = list(hsb.frames_from_records(copies(pings[:2]), FRAME, lead_seconds=0.05))
    good_lead_frames = list(hsb.frames_from_records(copies(pings[:2]), FRAME, lead_seconds=0.50))

    # Default min_lead_s=0.0: silent, pings_inside_lead == 0.
    rx_def = hsb.FrameReceiver(sonar, frame_samples=FRAME)
    got_def = [r for f in short_lead_frames for r in rx_def.take(f)] + rx_def.finish()
    assert len(got_def) == 2 and rx_def.stats()["pings_inside_lead"] == 0

    # Configured min_lead_s=0.25 on short_lead_frames: pings_inside_lead == 1 and exactly one RuntimeWarning.
    pa_py = PingAssembler(sonar, min_lead_s=0.25)
    pa_cc = gs.core.PingAssemblerCpp(sonar.make_record(gs.core.Pose()), min_lead_s=0.25)
    rx_lead = hsb.FrameReceiver(sonar, frame_samples=FRAME, min_lead_s=0.25)
    with pytest.warns(RuntimeWarning, match="min_lead_s") as rec_py:
        out_py = [r for f in short_lead_frames for r in pa_py.feed(f)] + pa_py.finish()
    with pytest.warns(RuntimeWarning, match="min_lead_s") as rec_cc:
        out_cc = [r for f in short_lead_frames for r in pa_cc.feed(f)] + list(pa_cc.finish())
    with pytest.warns(RuntimeWarning, match="min_lead_s") as rec_rx:
        out_rx = [r for f in short_lead_frames for r in rx_lead.take(f)] + rx_lead.finish()
    assert len(rec_py) == len(rec_cc) == len(rec_rx) == 1
    assert len(out_py) == len(out_cc) == len(out_rx) == 2
    assert pa_py.pings_inside_lead == pa_cc.pings_inside_lead == rx_lead.stats()["pings_inside_lead"] == 1

    # Sufficient lead (0.50 s >= 0.25 s): zero warnings, pings_inside_lead == 0.
    pa_ok = PingAssembler(sonar, min_lead_s=0.25)
    cc_ok = gs.core.PingAssemblerCpp(sonar.make_record(gs.core.Pose()), min_lead_s=0.25)
    assert len([r for f in good_lead_frames for r in pa_ok.feed(f)] + pa_ok.finish()) == 2
    assert len([r for f in good_lead_frames for r in cc_ok.feed(f)] + list(cc_ok.finish())) == 2
    assert pa_ok.pings_inside_lead == cc_ok.pings_inside_lead == 0

    # FlankUdpSource and sonar_live_hsb.py receive option validation and forwarding.
    udp_src = make_source({"type": "flank_udp", "sonar": "flank_32", "sonar_overrides": OVERRIDES,
                           "port": 0, "timeout": 0.2, "min_lead_s": 0.25})
    try:
        assert udp_src.min_lead_s == 0.25 and udp_src.pings_inside_lead == 0
    finally:
        udp_src.close()
    for bad in (-0.1, "0.25", True, float("nan")):
        with pytest.raises(ValueError, match="min_lead_s"):
            hsb.FrameReceiver(sonar, frame_samples=FRAME, min_lead_s=bad)

    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import sonar_live_hsb as tool
    finally:
        sys.path.pop(0)
    seen = {}
    monkeypatch.setattr(hsb, "run_receiver", lambda chain, s, o, **kw: (seen.update(kw), ([], {"reports": 0, "stopped": "idle"}))[1])
    deploy = tmp_path / "lead_deploy.yaml"
    deploy.write_text(json.dumps({"source": {"sonar": "flank_32", "sonar_overrides": OVERRIDES, "min_lead_s": 0.25}, "chain": CHAIN}))
    assert tool.main(["receive", str(deploy), "--quiet"]) == 0
    assert seen["min_lead_s"] == 0.25

