// k4BenchStepLedger.h
//
// Which detector pays for which Geant4 step: the bookkeeping behind
// k4BenchRegionTimingAction, free of Geant4 so a unit test can compile it.

#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>

namespace k4bench
{

  // One event's timer ticks per detector.
  //
  // Geant4 calls the stepping action after a step is done, so the time since
  // the previous call belongs to the step just finished. The clock restarts
  // when the action returns (resume), which leaves the action's own work out
  // of every detector's time. It runs on between tracks: ending one and starting
  // the next, track_started and its caller included, is charged with the next
  // track's first step.
  class StepLedger
  {
  public:
    using Counts = std::map<std::string, std::uint64_t>;

    void begin_event()
    {
      m_at_location.clear();
      m_by_birth.clear();
      m_intervals.clear();
      m_birth.clear();
      m_unstamped_tracks = 0;
      m_running = false;
    }

    // A track starts, or resumes after being suspended, in *detector*. Where
    // it first started in this event stays its birth detector.
    void track_started(int track, const std::string &detector) { m_birth.try_emplace(track, detector); }

    // *track* finished a step in *detector* at tick *now*. The first step of an
    // event has no start time and is not charged.
    void step_done(int track, const std::string &detector, std::uint64_t now)
    {
      const auto [birth, unstamped] = m_birth.try_emplace(track, detector);
      m_unstamped_tracks += unstamped;
      if (!m_running)
      {
        return;
      }
      // The TSC can step back across a core migration.
      const std::uint64_t ticks = now > m_resumed ? now - m_resumed : 0;
      m_at_location[detector] += ticks;
      m_by_birth[birth->second] += ticks;
      m_intervals[detector] += 1;
    }

    // The next step starts at tick *now*.
    void resume(std::uint64_t now)
    {
      m_resumed = now;
      m_running = true;
    }

    const Counts &at_location() const { return m_at_location; }
    const Counts &by_birth() const { return m_by_birth; }
    const Counts &intervals() const { return m_intervals; }
    // Tracks that stepped without a track_started.
    std::uint64_t unstamped_tracks() const { return m_unstamped_tracks; }

  private:
    Counts m_at_location;
    Counts m_by_birth;
    Counts m_intervals;
    std::unordered_map<int, std::string> m_birth;
    std::uint64_t m_unstamped_tracks{0};
    std::uint64_t m_resumed{0};
    bool m_running{false};
  };

} // namespace k4bench
