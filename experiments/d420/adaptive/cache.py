from pathlib import Path
src=Path('../../d420-perf/libs/live')
hdr='include/sonar/live/raytrace.hpp'
Path(hdr).parent.mkdir(parents=True,exist_ok=True)
h=(src/hdr).read_text()
s=(src/'src/raytrace.cpp').read_text()
def sub(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)
h=sub(h,'  SectionRayEnd step_range(double r_end, double t_limit, bool stop_at_time, int max_bounces, std::int64_t max_steps);','''  friend class SectionRayFan;
  SectionRayEnd step_range(double r_end, double t_limit, bool stop_at_time, int max_bounces, std::int64_t max_steps, std::int64_t* remaining = nullptr);''')
s=sub(s,'''SectionRayEnd SectionRayStepper::step_range(double r_end, double t_limit, bool stop_at_time, int max_bounces,
                                            std::int64_t max_steps) {''','''SectionRayEnd SectionRayStepper::step_range(double r_end, double t_limit, bool stop_at_time, int max_bounces,
                                            std::int64_t max_steps, std::int64_t* remaining) {''')
s=sub(s,'''    if (rem < 0.25) h = rem;''','''    if (rem < 0.25) h = rem;
    // A clipped last step can change the trajectory. Keep the exact prefix,
    // finish only the final partial step on a separate state.
    if (remaining && r_knot == r_end && rem < std::clamp(h_z, 0.25, h_cap)) {
      *remaining -= steps;
      auto tail = *this;
      return tail.to(r_end, max_bounces, *remaining);
    }''')
s=sub(s,'''  if (steps >= max_steps) dead_ = true;
  SectionRayEnd out;''','''  if (remaining) *remaining -= steps;
  if (steps >= max_steps) dead_ = true;
  SectionRayEnd out;''')
pre,s=s.split("void SectionRayFan::shoot(int max_bounces) {")
s=sub(s,'''    std::vector<TaggedSegment>& local_out = pair_edges[u];''','''    std::vector<TaggedSegment>& local_out = pair_edges[u];
    struct Cached {
      double launch;
      SectionRayStepper ray;
      std::int64_t remaining;
    };
    std::array<std::optional<Cached>,22> prefix;''')
s=sub(s,'''      const SectionRayEnd rm = SectionRayStepper(sec_, z_source_, mid, max_step_m_).to(ranges_[k], max_bounces);''','''      auto& slot = prefix[static_cast<unsigned>(level)];
      if (!slot || slot->launch != mid || (k > 0 && ranges_[k] < ranges_[k-1]) || ranges_[k] < slot->ray.r()) {
        slot.emplace(Cached{mid, SectionRayStepper(sec_, z_source_, mid, max_step_m_), 200000});
      }
      const SectionRayEnd rm = slot->ray.step_range(ranges_[k], 0., false, max_bounces, slot->remaining, &slot->remaining);''')
s=pre+"void SectionRayFan::shoot(int max_bounces) {"+s
Path(hdr).write_text(h)
Path('raytrace.cpp').write_text('#include <array>\n#include <optional>\n'+s)
