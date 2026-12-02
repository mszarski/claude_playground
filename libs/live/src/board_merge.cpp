// The C++ twin of python/gpusonar/sources/board_merge.py: the same rules, in the same order, so that both engines merge
// the same board blocks into the same bytes with the same counts (tests/python/test_board_streams.py). Compiled with
// floating-point contraction off (CMakeLists.txt): the alignment's arithmetic must round as Python's does.
#include "sonar/live/board_merge.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "sonar/live/chain.hpp"
#include "sonar/live/udp_source.hpp"

namespace sonar::live {
namespace {

constexpr std::size_t kHeader = 128;
constexpr std::size_t kMaxLeft = 8, kMaxDone = 64, kMaxNamed = 8, kMaxTxMarks = 64;

template <typename T>
T get(const unsigned char* p) {
  T v;
  std::memcpy(&v, p, sizeof(T));
  return v;
}
template <typename T>
void put(std::vector<unsigned char>& b, std::size_t at, T v) {
  std::memcpy(b.data() + at, &v, sizeof(T));
}

}  // namespace

std::int64_t block_samples_for(std::int64_t n_channels, std::int64_t sample_bytes) {
  return std::max<std::int64_t>(kStreamPayloadBytes / (n_channels * sample_bytes), 1);
}

std::int64_t half_up(double x) { return static_cast<std::int64_t>(std::floor(x + 0.5)); }

std::int64_t stamp_offset_ns(std::int64_t sample, double sample_rate, double ppm) {
  return half_up(static_cast<double>(sample) / (sample_rate * (1.0 + ppm * 1e-6)) * 1e9);
}

double clock_rate(double ppm, const std::string& where) {
  if (!std::isfinite(ppm) || std::fabs(ppm) > kMaxClockPpm) {
    throw std::invalid_argument(where + ": a finite number of ppm within 1000");
  }
  return ppm;
}

std::vector<std::pair<int, double>> parse_board_ppm(const std::string& text) {
  std::vector<std::pair<int, double>> out;
  std::stringstream s(text);
  std::string item;
  while (std::getline(s, item, ',')) {
    if (item.empty()) continue;
    std::istringstream in(item);
    long long id = 0;
    char c = 0;
    double ppm = 0.0;
    if (!(in >> id >> c >> ppm) || c != ':' || !(in >> std::ws).eof()) throw std::invalid_argument("stream_board_ppm: " + item + ": id:ppm");
    out.emplace_back(static_cast<int>(id), clock_rate(ppm, "stream_board_ppm"));
  }
  return out;
}

std::string ClockEstimate::json() const {
  std::ostringstream s;
  s << std::setprecision(17) << "{\"ppm\": ";
  if (valid) s << ppm << ", \"sigma_ppm\": " << sigma_ppm;
  else s << "null, \"sigma_ppm\": null";
  s << ", \"span_s\": " << span_s << ", \"bins\": " << bins << "}";
  return s.str();
}

ClockEstimator::ClockEstimator(double sample_rate, const ClockOptions& o) : fs_(sample_rate), o_(o) {
  for (const auto& kv : {std::pair<const char*, double>{"bin_s", o.bin_s}, {"window_s", o.window_s}, {"min_span_s", o.min_span_s},
                         {"max_sigma_ppm", o.max_sigma_ppm}}) {
    if (!std::isfinite(kv.second) || kv.second < 0.0) throw std::invalid_argument(std::string("clock.") + kv.first + ": a number, 0 or more");
  }
  bin_ = std::max<std::int64_t>(half_up(o.bin_s * fs_), 1);
  window_bins_ = std::max<std::int64_t>(half_up(o.window_s / std::max(o.bin_s, 1e-12)), 1);
}

bool ClockEstimator::feed(std::int64_t sample_end, std::int64_t start_ns, std::int64_t arrival_ns) {
  if (!started_) {
    started_ = true;
    start_ns_ = start_ns;
  } else if (start_ns != start_ns_) {
    ++restarts;
    start_ns_ = start_ns;
    bins_.clear();
    have_latest_ = false;
  }
  const double x = static_cast<double>(sample_end) / fs_;
  const double y = static_cast<double>(arrival_ns - start_ns) * 1e-9 - x;
  const std::int64_t k = sample_end / bin_;
  auto it = bins_.find(k);
  if (it == bins_.end() || y < it->second.second) bins_[k] = {x, y};
  if (!have_latest_ || k > latest_) {
    have_latest_ = true;
    latest_ = k;
    bins_.erase(bins_.begin(), bins_.upper_bound(k - window_bins_));
    return true;
  }
  return false;
}

ClockEstimate ClockEstimator::estimate() const {
  ClockEstimate e;
  e.bins = static_cast<std::int64_t>(bins_.size());
  if (bins_.empty()) return e;
  double lo = bins_.begin()->second.first, hi = lo;
  for (const auto& kv : bins_) {
    lo = std::min(lo, kv.second.first);
    hi = std::max(hi, kv.second.first);
  }
  e.span_s = hi - lo;
  if (e.bins < 3) return e;
  const auto m = static_cast<double>(e.bins);
  double sx = 0.0, sy = 0.0;
  for (const auto& kv : bins_) {
    sx += kv.second.first;
    sy += kv.second.second;
  }
  const double mx = sx / m, my = sy / m;
  double sxx = 0.0, sxy = 0.0;
  for (const auto& kv : bins_) {
    sxx += (kv.second.first - mx) * (kv.second.first - mx);
    sxy += (kv.second.first - mx) * (kv.second.second - my);
  }
  const double slope = sxy / sxx;
  double rr = 0.0;
  for (const auto& kv : bins_) {
    const double r = kv.second.second - my - slope * (kv.second.first - mx);
    rr += r * r;
  }
  const double sigma = std::sqrt(rr / (m - 2.0) / sxx);
  e.valid = true;
  e.ppm = -slope / (1.0 + slope) * 1e6;
  e.sigma_ppm = sigma / ((1.0 + slope) * (1.0 + slope)) * 1e6;
  return e;
}

double ClockEstimator::stamp_ppm(double configured) const {
  if (!o_.discipline) return configured;
  const ClockEstimate e = estimate();
  if (!e.valid || e.span_s < o_.min_span_s || e.sigma_ppm > o_.max_sigma_ppm) return configured;
  return e.ppm;
}

std::vector<unsigned char> encode_block(const std::int32_t* counts, std::int64_t n, std::int64_t n_channels, std::int64_t first,
                                        std::int64_t tx, std::int64_t index, std::uint16_t gain, std::uint16_t flags,
                                        std::int64_t start_ns, std::int64_t sample_bytes, int board, int template_id) {
  std::vector<unsigned char> b(kHeader + static_cast<std::size_t>(n * n_channels * sample_bytes), 0);
  std::memcpy(b.data(), "GSFB", 4);
  put<std::uint16_t>(b, 4, 1);
  put<std::uint16_t>(b, 6, static_cast<std::uint16_t>(n_channels));
  put<std::uint32_t>(b, 8, static_cast<std::uint32_t>(n));
  put<std::uint64_t>(b, 12, static_cast<std::uint64_t>(first));
  put<std::int64_t>(b, 20, tx);
  put<std::uint32_t>(b, 28, static_cast<std::uint32_t>(index));
  put<std::uint16_t>(b, 32, gain);
  std::uint16_t out_flags = flags;
  if (board >= 0) out_flags = static_cast<std::uint16_t>(out_flags | kFlagBoard);
  if (tx >= 0 && template_id > 0) out_flags = static_cast<std::uint16_t>(out_flags | kFlagTemplate);
  put<std::uint16_t>(b, 34, out_flags);
  put<std::uint64_t>(b, 36, static_cast<std::uint64_t>(start_ns));
  if (board >= 0) put<std::uint16_t>(b, 44, static_cast<std::uint16_t>(board));
  if (tx >= 0 && template_id > 0) put<std::uint16_t>(b, 46, static_cast<std::uint16_t>(template_id));
  unsigned char* q = b.data() + kHeader;
  for (std::int64_t k = 0; k < n * n_channels; ++k) {
    const auto v = static_cast<std::uint32_t>(counts[k]);
    for (std::int64_t i = 0; i < sample_bytes; ++i) *q++ = static_cast<unsigned char>((v >> (8 * i)) & 0xFF);
  }
  return b;
}

std::vector<BoardSpec> parse_board_channels(const std::string& text) {
  std::vector<BoardSpec> out;
  std::stringstream s(text);
  std::string item;
  while (std::getline(s, item, ',')) {
    if (item.empty()) continue;
    BoardSpec b;
    char c1 = 0, c2 = 0;
    long long id = 0, first = 0, count = 0;
    std::istringstream in(item);
    if (!(in >> id >> c1 >> first >> c2 >> count) || c1 != ':' || c2 != ':' || !(in >> std::ws).eof()) {
      throw std::invalid_argument("stream_board_channels: " + item + ": id:first:count");
    }
    b.id = static_cast<int>(id);
    b.first = first;
    b.count = count;
    out.push_back(b);
  }
  return out;
}

std::vector<BoardSpec> boards_from_template(const PingRecord& record) {
  const auto& cb = record.metadata.channel_board;
  std::vector<BoardSpec> out;
  for (std::size_t c = 0; c < cb.size(); ++c) {
    const int b = cb[c];
    if (!out.empty() && out.back().id == b) {
      ++out.back().count;
      continue;
    }
    for (const BoardSpec& x : out) {
      if (x.id == b) throw std::invalid_argument("stream_boards: the template's board " + std::to_string(b) + " is not one run of channels; give stream_board_channels");
    }
    out.push_back({b, static_cast<std::int64_t>(c), 1});
  }
  if (out.empty()) out.push_back({0, 0, static_cast<std::int64_t>(record.samples.n_channels)});
  return out;
}

BoardMerger::BoardMerger(const BoardMergeOptions& o, std::int64_t n_channels, double sample_rate)
    : n_channels_(n_channels), sample_bytes_(o.sample_bytes), sample_rate_(sample_rate), zero_(o.zero), align_by_tx_mark_(o.align_by_tx_mark) {
  const std::string where = "boards.";
  block_full_scale(sample_bytes_);   // 2, 3 or 4, or an error
  if (o.boards.empty()) throw std::invalid_argument(where + "channels: no board");
  std::vector<int> on(static_cast<std::size_t>(std::max<std::int64_t>(n_channels, 0)), 0);
  for (const BoardSpec& b : o.boards) {
    if (b.id < 0 || b.id >= (1 << 16)) {
      throw std::invalid_argument(where + "channels: board id " + std::to_string(b.id) + " does not fit the block header (0 to 65535)");
    }
    for (const Board& x : boards_) {
      if (x.spec.id == b.id) throw std::invalid_argument(where + "channels: board " + std::to_string(b.id) + " given twice");
    }
    if (b.count < 1 || b.first < 0 || b.first + b.count > n_channels) {
      throw std::invalid_argument(where + "channels: board " + std::to_string(b.id) + ": channels " + std::to_string(b.first) + " to " +
                                  std::to_string(b.first + b.count - 1) + " are not channels of the array's " + std::to_string(n_channels));
    }
    for (std::int64_t c = b.first; c < b.first + b.count; ++c) ++on[static_cast<std::size_t>(c)];
    Board board;
    board.spec = b;
    boards_.push_back(board);
  }
  for (std::size_t c = 0; c < on.size(); ++c) {
    if (on[c] != 1) {
      throw std::invalid_argument(where + "channels: channel " + std::to_string(c) + " is on " + (on[c] == 0 ? "no" : "more than one") + " board");
    }
  }
  const int reference = o.reference < 0 ? boards_.front().spec.id : o.reference;
  ref_ = boards_.size();
  for (std::size_t i = 0; i < boards_.size(); ++i) {
    if (boards_[i].spec.id == reference) ref_ = i;
  }
  for (const auto& kv : o.clock_ppm) {
    Board* hit = nullptr;
    for (Board& b : boards_) {
      if (b.spec.id == kv.first) hit = &b;
    }
    if (hit == nullptr) throw std::invalid_argument(where + "clock_ppm: board " + std::to_string(kv.first) + " is not in the board map");
    hit->spec.ppm = clock_rate(kv.second, where + "clock_ppm");
  }
  if (ref_ == boards_.size()) throw std::invalid_argument(where + "reference: board " + std::to_string(reference) + " is not in the board map");
  if (!std::isfinite(o.wait_s) || o.wait_s < 0.0) throw std::invalid_argument(where + "wait_s: a number of seconds, 0 or more");
  wait_ = half_up(o.wait_s * sample_rate_);
  block_samples_ = o.block_samples > 0 ? o.block_samples : block_samples_for(n_channels_, sample_bytes_);
}

int BoardMerger::reference() const { return boards_[ref_].spec.id; }

double BoardMerger::clock_ppm(int id) const {
  for (const Board& b : boards_) {
    if (b.spec.id == id) return b.spec.ppm;
  }
  return 0.0;
}

bool BoardMerger::refuse(const std::string& message, Board* board) {
  ++bad_blocks;
  if (board != nullptr) ++board->bad;
  last_error = message;
  return false;
}

bool BoardMerger::tx_pair(const Board& b, std::int64_t start_ns, std::int64_t& tx_ref, std::int64_t& tx_b,
                          std::int64_t anchor, bool use_anchor) const {
  if (!align_by_tx_mark_ || ref_tx_.empty()) return false;
  const auto it = b.tx_marks.find(start_ns);
  if (it == b.tx_marks.end()) return false;
  if (use_anchor) {
    for (auto rit = it->second.rbegin(); rit != it->second.rend(); ++rit) {
      const auto r = ref_tx_.find(rit->first);
      if (r != ref_tx_.end() && r->second <= anchor) {
        tx_ref = r->second;
        tx_b = rit->second;
        return true;
      }
    }
  }
  for (const auto& mk : it->second) {
    const auto r = ref_tx_.find(mk.first);
    if (r != ref_tx_.end()) {
      tx_ref = r->second;
      tx_b = mk.second;
      return true;
    }
  }
  return false;
}

void BoardMerger::record_ref_tx(std::int64_t index, std::int64_t tx) {
  if (ref_tx_.count(index) != 0) return;
  ref_tx_[index] = tx;
  ref_tx_order_.push_back(index);
  if (ref_tx_order_.size() > kMaxTxMarks) {
    ref_tx_.erase(ref_tx_order_.front());
    ref_tx_order_.erase(ref_tx_order_.begin());
  }
}

void BoardMerger::record_board_tx(Board& b, std::int64_t start_ns, std::int64_t index, std::int64_t tx) {
  auto& marks = b.tx_marks[start_ns];
  for (const auto& mk : marks) {
    if (mk.first == index) return;
  }
  marks.emplace_back(index, tx);
  if (marks.size() > kMaxTxMarks) marks.erase(marks.begin());
}

std::int64_t BoardMerger::offset(const Board& b, std::int64_t start_ns, std::int64_t anchor) const {
  const double eb = b.spec.ppm * 1e-6, er = boards_[ref_].spec.ppm * 1e-6;
  std::int64_t tx_ref = 0, tx_b = 0;
  if (tx_pair(b, start_ns, tx_ref, tx_b, anchor, true)) {
    const double d = static_cast<double>(tx_b - tx_ref) + static_cast<double>(anchor - tx_ref) * (eb - er) / (1.0 + er);
    return -half_up(d);
  }
  const double x = static_cast<double>(boards_[ref_].start_ns - start_ns) * 1e-9 * sample_rate_;
  const double d = x * (1.0 + eb) + static_cast<double>(anchor) * (eb - er) / (1.0 + er);
  return -half_up(d);
}

std::vector<BoardMerger::Span> BoardMerger::spans(const Board& b, std::int64_t anchor) const {
  std::vector<Span> out;
  out.reserve(b.blocks.size());
  for (const auto& kv : b.blocks) {
    const std::int64_t f = kv.first.second + offset(b, kv.first.first, anchor);
    out.push_back({f, f + kv.second.n, kv.first});
  }
  std::sort(out.begin(), out.end(), [](const Span& x, const Span& y) { return std::tie(x.f, x.e, x.key) < std::tie(y.f, y.e, y.key); });
  return out;
}

bool BoardMerger::frontier(const Board& b, std::int64_t anchor, std::int64_t& out) const {
  if (!b.have_frontier) return false;
  out = b.frontier + offset(b, b.start_ns, anchor);
  return true;
}

bool BoardMerger::feed(const unsigned char* data, std::size_t size, std::vector<std::vector<unsigned char>>& out) {
  if (size < kHeader) return refuse("block shorter than its header");
  if (std::memcmp(data, "GSFB", 4) != 0) return refuse("bad magic");
  const auto version = get<std::uint16_t>(data + 4);
  if (version != 1) return refuse("unsupported block version " + std::to_string(version));
  const auto ch = static_cast<std::int64_t>(get<std::uint16_t>(data + 6));
  const auto n = static_cast<std::int64_t>(get<std::uint32_t>(data + 8));
  if (size != kHeader + static_cast<std::size_t>(n * ch * sample_bytes_)) {
    return refuse("block length does not match its header for samples of " + std::to_string(sample_bytes_) + " bytes");
  }
  const auto flags = get<std::uint16_t>(data + 34);
  if (!(flags & kFlagBoard)) return refuse("a whole-array block (no board id) where per-board streams are merged");
  const int bid = get<std::uint16_t>(data + 44);
  Board* board = nullptr;
  for (Board& b : boards_) {
    if (b.spec.id == bid) board = &b;
  }
  if (board == nullptr) {
    std::string ids;
    for (const Board& b : boards_) ids += (ids.empty() ? "" : ", ") + std::to_string(b.spec.id);
    return refuse("board " + std::to_string(bid) + " is not in the board map (boards " + ids + ")");
  }
  if (ch != board->spec.count) {
    return refuse("board " + std::to_string(bid) + " sent " + std::to_string(ch) + " channels, the board map gives it " +
                  std::to_string(board->spec.count), board);
  }
  const auto ufirst = get<std::uint64_t>(data + 12);
  const auto tx = get<std::int64_t>(data + 20);
  if (n < 1 || ufirst >= static_cast<std::uint64_t>(kMaxSampleIndex) || tx < -1 || tx >= kMaxSampleIndex ||
      tx >= static_cast<std::int64_t>(ufirst) + n) {
    return refuse("board " + std::to_string(bid) + ": a block without samples, or its sample index or transmit out of range", board);
  }
  const int tid = (flags & kFlagTemplate) ? static_cast<int>(get<std::uint16_t>(data + 46)) : 0;
  if (tid != 0 && tid != 1 && tid != 2) {
    return refuse("board " + std::to_string(bid) + ": unsupported template id " + std::to_string(tid) + " (expected 1 or 2)", board);
  }
  const auto first = static_cast<std::int64_t>(ufirst);
  const auto ns = static_cast<std::int64_t>(get<std::uint64_t>(data + 36));
  const auto index = static_cast<std::int64_t>(get<std::uint32_t>(data + 28));
  Board& ref = boards_[ref_];
  if (!board->started) {
    board->started = true;
    board->start_ns = ns;
  } else if (ns != board->start_ns) {
    if (std::find(board->left.begin(), board->left.end(), ns) != board->left.end()) {   // a capture this board has left
      ++board->repeated_blocks;
      return true;
    }
    ++board->restarts;
    if (board->left.size() >= kMaxLeft) board->tx_marks.erase(board->left.front());
    board->left.push_back(board->start_ns);
    if (board->left.size() > kMaxLeft) board->left.erase(board->left.begin());
    if (board == &ref) {
      decide(true, out);               // the old capture's spans, with what the boards gave
      pending_.clear();
      done_.clear();
      named_.clear();
      ref_tx_.clear();
      ref_tx_order_.clear();
      have_ref_frontier_ = have_decided_ = false;
    }
    board->start_ns = ns;
    board->have_frontier = false;
  }
  ++board->n_blocks;
  // Samples, sign-extended, [n][count].
  std::vector<std::int32_t> counts(static_cast<std::size_t>(n * ch));
  const unsigned char* q = data + kHeader;
  for (std::size_t k = 0; k < counts.size(); ++k, q += sample_bytes_) counts[k] = block_sample(q, sample_bytes_);
  if (board == &ref) {
    if (std::find(done_.begin(), done_.end(), first) != done_.end() ||
        std::any_of(pending_.begin(), pending_.end(), [&](const Pending& p) { return p.first == first; })) {
      ++board->repeated_blocks;
      return true;
    }
    if (tx >= 0) record_ref_tx(index, tx);
    Pending p;
    p.first = first;
    p.n = n;
    p.tx = tx;
    p.index = index;
    p.gain = get<std::uint16_t>(data + 32);
    p.flags = flags & kFlagOverflow;
    p.tid = tid;
    p.start_ns = ns;
    p.counts = std::move(counts);
    p.anchor = tx >= 0 ? tx : first;
    std::size_t at = pending_.size();
    while (at > 0 && pending_[at - 1].first > first) --at;
    anchor_ = p.anchor;
    if (tx >= 0) {
      const bool seen = std::any_of(named_.begin(), named_.end(),
                                    [&](const auto& t) { return std::get<0>(t) == tx && std::get<1>(t) == index; });
      if (!seen) {
        named_.emplace_back(tx, index, tid);
        std::sort(named_.begin(), named_.end());
        if (named_.size() > kMaxNamed) named_.erase(named_.begin());
      }
    }
    pending_.insert(pending_.begin() + static_cast<std::ptrdiff_t>(at), std::move(p));
    ref_frontier_ = have_ref_frontier_ ? std::max(ref_frontier_, first + n) : first + n;
    have_ref_frontier_ = true;
  } else {
    const std::pair<std::int64_t, std::int64_t> key{ns, first};
    if (board->blocks.count(key) != 0) {
      ++board->repeated_blocks;
      return true;
    }
    if (tx >= 0) record_board_tx(*board, ns, index, tx);
    if (!wanted(*board, ns, first, n)) {
      ++board->late_blocks;
      return true;
    }
    Block blk;
    blk.n = n;
    blk.counts = std::move(counts);
    blk.flags = flags & kFlagOverflow;
    board->blocks.emplace(key, std::move(blk));
    board->frontier = board->have_frontier ? std::max(board->frontier, first + n) : first + n;
    board->have_frontier = true;
  }
  decide(false, out);
  prune();
  return true;
}

void BoardMerger::finish(std::vector<std::vector<unsigned char>>& out) {
  decide(true, out);
  prune();
}

bool BoardMerger::wanted(const Board& b, std::int64_t ns, std::int64_t first, std::int64_t n) const {
  if (!boards_[ref_].started) return true;
  std::int64_t tx_r = 0, tx_b = 0;
  if (align_by_tx_mark_ && !tx_pair(b, ns, tx_r, tx_b)) {
    return !b.have_frontier || first + n > b.frontier - wait_;
  }
  const std::int64_t f = first + offset(b, ns, anchor_), e = f + n;
  for (const Pending& p : pending_) {
    if (std::min(e, p.first + p.n) > std::max(f, p.first)) return true;
  }
  std::int64_t front = 0;
  if (frontier(b, anchor_, front) && e <= front - wait_) return false;
  return !(have_decided_ && e <= decided_to_);
}

std::pair<std::int64_t, std::uint16_t> BoardMerger::cover(Board& b, std::int64_t a, std::int64_t e, std::int64_t anchor, std::int32_t* dest) {
  std::int64_t pos = a, covered = 0;
  std::uint16_t flags = 0;
  const std::int64_t count = b.spec.count;
  for (const Span& s : spans(b, anchor)) {
    if (s.f >= e) break;
    const std::int64_t x0 = std::max(s.f, pos), x1 = std::min(s.e, e);
    if (x1 <= x0) continue;
    Block& blk = b.blocks.at(s.key);
    if (dest != nullptr) {
      std::copy(blk.counts.begin() + (x0 - s.f) * count, blk.counts.begin() + (x1 - s.f) * count, dest + (x0 - a) * count);
      if (!blk.used) {
        blk.used = true;
        ++b.used_blocks;
      }
    }
    covered += x1 - x0;
    flags = static_cast<std::uint16_t>(flags | blk.flags);
    pos = x1;
  }
  return {covered, flags};
}

int BoardMerger::status(const Pending& p, Board& b, bool force) {   // 0 have, 1 wait, 2 missing
  const std::int64_t end = p.first + p.n;
  std::int64_t tx_r = 0, tx_b = 0;
  if (align_by_tx_mark_ && (!b.started || !tx_pair(b, b.start_ns, tx_r, tx_b))) {
    if (force || ref_frontier_ >= end + wait_) {
      if (b.started && cover(b, p.first, end, p.anchor, nullptr).first == p.n) return 0;
      return 2;
    }
    return 1;
  }
  if (b.started && cover(b, p.first, end, p.anchor, nullptr).first == p.n) return 0;
  std::int64_t front = 0;
  const bool have_front = b.started && frontier(b, p.anchor, front);
  if (force || ref_frontier_ >= end + wait_ || (have_front && front >= end + wait_)) return 2;
  return 1;
}

void BoardMerger::decide(bool force, std::vector<std::vector<unsigned char>>& out) {
  while (!pending_.empty()) {
    bool wait = false;
    for (std::size_t i = 0; i < boards_.size() && !wait; ++i) {
      if (i != ref_ && status(pending_.front(), boards_[i], force) == 1) wait = true;
    }
    if (wait) break;
    Pending p = std::move(pending_.front());
    pending_.erase(pending_.begin());
    done_.push_back(p.first);
    if (done_.size() > kMaxDone) done_.erase(done_.begin());
    const std::int64_t end = p.first + p.n;
    decided_to_ = have_decided_ ? std::max(decided_to_, end) : end;
    have_decided_ = true;
    bool short_ = false;
    for (std::size_t i = 0; i < boards_.size(); ++i) {
      if (i == ref_) continue;
      Board& b = boards_[i];
      const std::int64_t miss = p.n - (b.started ? cover(b, p.first, end, p.anchor, nullptr).first : 0);
      if (miss != 0) {
        b.missing_samples += miss;
        short_ = true;
      }
    }
    if (short_ && !zero_) {
      ++dropped_blocks;
      continue;
    }
    if (short_) ++zero_filled_blocks;
    ++merged_blocks;
    ++boards_[ref_].used_blocks;
    emit(p, out);
  }
}

void BoardMerger::emit(const Pending& p, std::vector<std::vector<unsigned char>>& out) {
  const Board& ref = boards_[ref_];
  for (std::int64_t k0 = 0; k0 < p.n; k0 += block_samples_) {
    const std::int64_t k1 = std::min(k0 + block_samples_, p.n), m = k1 - k0;
    const std::int64_t p0 = p.first + k0, p1 = p.first + k1;
    std::vector<std::int32_t> counts(static_cast<std::size_t>(m * n_channels_), 0);
    for (std::int64_t r = 0; r < m; ++r) {
      std::copy(p.counts.begin() + (k0 + r) * ref.spec.count, p.counts.begin() + (k0 + r + 1) * ref.spec.count,
                counts.begin() + r * n_channels_ + ref.spec.first);
    }
    std::uint16_t flags = p.flags;
    for (std::size_t i = 0; i < boards_.size(); ++i) {
      if (i == ref_) continue;
      Board& b = boards_[i];
      std::vector<std::int32_t> part(static_cast<std::size_t>(m * b.spec.count), 0);
      flags = static_cast<std::uint16_t>(flags | cover(b, p0, p1, p.anchor, part.data()).second);
      for (std::int64_t r = 0; r < m; ++r) {
        std::copy(part.begin() + r * b.spec.count, part.begin() + (r + 1) * b.spec.count, counts.begin() + r * n_channels_ + b.spec.first);
      }
    }
    std::int64_t tx = -1, index = p.index;
    int tid = 0;
    if (p.tx >= 0 && p.tx < p1) {
      tx = p.tx;
      tid = p.tid;
    } else {
      for (const auto& t : named_) {
        if (std::get<0>(t) < p1) {
          tx = std::get<0>(t);
          index = std::get<1>(t);
          tid = std::get<2>(t);
        }
      }
    }
    out.push_back(encode_block(counts.data(), m, n_channels_, p0, tx, index, p.gain, flags, p.start_ns, sample_bytes_, -1, tid));
  }
}

void BoardMerger::prune() {
  if (!boards_[ref_].started) return;
  for (std::size_t i = 0; i < boards_.size(); ++i) {
    if (i == ref_) continue;
    Board& b = boards_[i];
    if (b.blocks.empty()) continue;
    std::int64_t tx_r = 0, tx_b = 0;
    if (align_by_tx_mark_ && b.started && !tx_pair(b, b.start_ns, tx_r, tx_b)) {
      if (!b.have_frontier) continue;
      const std::int64_t own_limit = b.frontier - wait_;
      for (auto it = b.blocks.begin(); it != b.blocks.end();) {
        if (it->first.first == b.start_ns && it->first.second + it->second.n <= own_limit) it = b.blocks.erase(it);
        else ++it;
      }
      continue;
    }
    std::int64_t front = 0;
    const bool have_front = frontier(b, anchor_, front);
    for (const Span& s : spans(b, anchor_)) {
      bool needed = false;
      for (const Pending& p : pending_) needed = needed || std::min(s.e, p.first + p.n) > std::max(s.f, p.first);
      if (needed) continue;
      if ((have_front && s.e <= front - wait_) || (have_decided_ && s.e <= decided_to_)) b.blocks.erase(s.key);
    }
  }
}

std::string BoardMerger::stats_json() const {
  std::ostringstream s;
  s << "{\"boards\": {";
  for (std::size_t i = 0; i < boards_.size(); ++i) {
    const Board& b = boards_[i];
    s << (i ? ", " : "") << "\"" << b.spec.id << "\": {\"blocks\": " << b.n_blocks << ", \"used_blocks\": " << b.used_blocks
      << ", \"late_blocks\": " << b.late_blocks << ", \"repeated_blocks\": " << b.repeated_blocks << ", \"restarts\": " << b.restarts
      << ", \"missing_samples\": " << b.missing_samples << ", \"bad_blocks\": " << b.bad << ", \"start_ns\": ";
    if (b.started) s << b.start_ns;
    else s << "null";
    s << "}";
  }
  s << "}, \"merged_blocks\": " << merged_blocks << ", \"dropped_blocks\": " << dropped_blocks << ", \"zero_filled_blocks\": "
    << zero_filled_blocks << ", \"bad_blocks\": " << bad_blocks << ", \"pending\": " << pending_.size() << "}";
  return s.str();
}

std::unique_ptr<BoardMerger> make_board_merger(const StreamOptions& stream, const PingRecord& template_record) {
  if (!stream.boards) {
    if (!stream.board_ppm.empty()) {
      throw std::invalid_argument("stream_board_ppm: per-board rates need stream_boards=1 (one whole-array stream: stream_clock_ppm)");
    }
    if (stream.board_align_by_tx_mark) {
      throw std::invalid_argument("stream_board_align_by_tx_mark: needs stream_boards=1");
    }
    return nullptr;
  }
  if (stream.clock_ppm != 0.0) throw std::invalid_argument("stream_clock_ppm: with stream_boards give each board's rate in stream_board_ppm");
  BoardMergeOptions o;
  o.boards = stream.board_channels.empty() ? boards_from_template(template_record) : parse_board_channels(stream.board_channels);
  o.reference = stream.board_reference;
  o.zero = stream.board_zero;
  o.wait_s = stream.board_wait_s;
  o.sample_bytes = stream.sample_bytes;
  o.clock_ppm = parse_board_ppm(stream.board_ppm);
  o.align_by_tx_mark = stream.board_align_by_tx_mark;
  return std::make_unique<BoardMerger>(o, template_record.samples.n_channels, template_record.samples.sample_rate);
}

}  // namespace sonar::live
