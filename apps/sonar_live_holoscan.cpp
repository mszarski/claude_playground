// sonar_live_holoscan: the long-range array chain as a Holoscan application of C++ operators.
// Same inputs, options and reports as build/bin/sonar_live (see the top of apps/sonar_live.cpp):
//
//   sonar_live_holoscan --replay recording.h5 [--report out.jsonl] [--recording copy.h5] [options]
//   sonar_live_holoscan --udp PORT --template template.h5 [--nav-port PORT] [--listen --band LOW HIGH]
//                       [--recording out.h5] [--report out.jsonl] [--report-udp HOST:PORT] [--pings N] [options]
//
// Operators: libs/holoscan_ops. Needs the Holoscan SDK (cmake -DSONAR_BUILD_HOLOSCAN=ON).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>

#include <holoscan/holoscan.hpp>

#include "sonar/holoscan_ops/operators.hpp"
#include "sonar/io/record_file.hpp"
#include "sonar/live/board_merge.hpp"
#include "sonar/live/chain.hpp"
#include "sonar/live/options.hpp"

namespace ops = sonar::holoscan_ops;

struct Settings {
  std::string replay, template_path, recording, report, report_host, options, stream_options;
  int udp_port = -1, nav_port = 0, report_port = 0;
  bool listen = false;
  int64_t max_pings = -1, chunk = 0, report_max_bytes = 65000;
  double idle_seconds = 30.0;
};

class LiveApp : public holoscan::Application {
 public:
  explicit LiveApp(Settings settings) : s_(std::move(settings)) {}

  void compose() override {
    using holoscan::Arg;
    std::shared_ptr<holoscan::Operator> source;
    if (!s_.replay.empty()) {
      source = make_operator<ops::ReplaySourceOp>("replay", Arg("path", s_.replay), Arg("max_pings", s_.max_pings));
    } else {
      source = make_operator<ops::UdpSourceOp>("boards", Arg("template_path", s_.template_path), Arg("port", s_.udp_port),
                                               Arg("nav_port", s_.nav_port), Arg("listen", s_.listen),
                                               Arg("chunk_samples", s_.chunk), Arg("max_pings", s_.max_pings),
                                               Arg("idle_seconds", s_.idle_seconds), Arg("options", s_.stream_options));
    }
    auto recorder = make_operator<ops::RecordSinkOp>("recorder", Arg("path", s_.recording));
    std::shared_ptr<holoscan::Operator> process;
    if (s_.listen) {
      process = make_operator<ops::PassiveBearingsOp>("passive", Arg("options", s_.options));
    } else {
      process = make_operator<ops::LiveChainOp>("chain", Arg("options", s_.options));
    }
    auto sink = make_operator<ops::ReportSinkOp>("report", Arg("path", s_.report), Arg("udp_host", s_.report_host),
                                                 Arg("udp_port", s_.report_port), Arg("max_bytes", s_.report_max_bytes));
    add_flow(source, recorder, {{"ping", "ping"}});
    add_flow(recorder, process, {{"ping_out", "ping"}});
    add_flow(process, sink, {{"report", "report"}});
  }

 private:
  Settings s_;
};

int main(int argc, char** argv) {
  try {
    Settings s;
    sonar::live::ChainOptions chain;
    sonar::live::PassiveOptions passive;
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto next = [&]() -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(a + " needs a value");
        return argv[++i];
      };
      if (a == "--replay") s.replay = next();
      else if (a == "--udp") s.udp_port = std::atoi(next().c_str());
      else if (a == "--template") s.template_path = next();
      else if (a == "--nav-port") s.nav_port = std::atoi(next().c_str());
      else if (a == "--listen") s.listen = true;
      else if (a == "--band") {
        s.options += " f_low=" + next();
        s.options += " f_high=" + next();
      } else if (a == "--recording") s.recording = next();
      else if (a == "--report") s.report = next();
      else if (a == "--report-udp") {
        const std::string hp = next();
        const auto colon = hp.rfind(':');
        if (colon == std::string::npos || colon == 0 || colon + 1 >= hp.size()) {
          throw std::invalid_argument("--report-udp expects HOST:PORT, got '" + hp + "'");
        }
        s.report_host = hp.substr(0, colon);
        char* end = nullptr;
        const long p = std::strtol(hp.substr(colon + 1).c_str(), &end, 10);
        if (!end || *end != '\0' || p < 1 || p > 65535) {
          throw std::invalid_argument("--report-udp port must be 1..65535, got '" + hp + "'");
        }
        s.report_port = static_cast<int>(p);
      } else if (a == "--pings") s.max_pings = std::atoll(next().c_str());
      else if (a == "--options") {
        std::ifstream f(next());
        if (!f.is_open()) throw std::runtime_error("cannot open --options file");
        std::string line;
        while (std::getline(f, line)) {
          const auto hash = line.find('#');
          if (hash != std::string::npos) line.erase(hash);
          const auto first = line.find_first_not_of(" \t\r\n");
          if (first == std::string::npos) continue;
          const auto last = line.find_last_not_of(" \t\r\n");
          s.options += " " + line.substr(first, last - first + 1);
        }
      } else s.options += " " + a;
    }
    if (s.replay.empty() && (s.udp_port < 0 || s.template_path.empty())) {
      throw std::invalid_argument("give --replay FILE or --udp PORT --template FILE");
    }
    sonar::live::program_defaults(chain, passive);        // backend auto, as build/bin/sonar_live (D-147)
    ops::apply_options(s.options, chain, passive);        // fail on a bad option before the pipeline starts
    // Per-board streams (stream_boards=1) and board-clock options (stream_clock_ppm, stream_clock_estimate) are handled
    // by the UDP source operator as build/bin/sonar_live handles them (sonar-bwu, sonar-pnyv); check them here before
    // the pipeline starts so no setting is ignored in silence (D-166).
    if (!s.replay.empty()) {
      if (chain.stream.boards || chain.stream.board_align_by_tx_mark || !chain.stream.board_ppm.empty() ||
          chain.stream.clock_ppm != 0.0 || chain.stream.clock_scale_range || chain.stream.min_lead_s != 0.0 ||
          chain.stream.clock_estimate || chain.stream.clock_discipline) {
        throw std::invalid_argument("stream_*: --replay reads records from a file, not a board stream");
      }
    } else {
      sonar::PingRecord tmpl = sonar::io::RecordReader(s.template_path).read(0);
      ops::check_udp_options(chain, s.listen, tmpl);
      if (s.listen) {
        sonar::live::DecimateOptions d = chain.decimate;
        if (d.f_low <= 0.0 && d.f_high <= 0.0) {
          d.f_low = passive.f_low;
          d.f_high = passive.f_high;
        }
        if (d.enabled) tmpl.samples.sample_rate = sonar::live::plan_decimation(tmpl, d).output_rate;
        s.chunk = sonar::live::passive_span(passive, tmpl);
      }
    }
    // The stream's own settings go to the source operator; the frame length of a listening run follows from the
    // passive options and, for block sizes left to be derived, from the sonar in the template.
    s.idle_seconds = chain.stream.idle_seconds;
    s.report_max_bytes = chain.stream.report_max_bytes;
    s.stream_options = s.options;
    auto app = holoscan::make_application<LiveApp>(s);
    app->run();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "sonar_live_holoscan: %s\n", e.what());
    return 1;
  } catch (...) {                       // not a std::exception: still an error status, not std::terminate
    std::fprintf(stderr, "sonar_live_holoscan: an unknown error ended the run\n");
    return 1;
  }
}
