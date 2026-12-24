// k4BenchStepLedger.h
//
// Which detector pays for which Geant4 step: the bookkeeping behind
// k4BenchRegionTimingAction, free of Geant4 so a unit test can compile it.

#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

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
    // The caller numbers the detectors from 0.
    using Detector = std::size_t;

    struct Charge
    {
      std::uint64_t ticks_in{0}; // steps made in the detector
      std::uint64_t steps_in{0};
      std::uint64_t ticks_born{0}; // steps of the tracks born in it
      std::uint64_t steps_born{0};
    };

    void begin_event()
    {
      m_charges.clear();
      m_birth.clear();
      m_unstamped_tracks = 0;
      m_track_known = false;
      m_running = false;
    }

    // A track starts, or resumes after being suspended, in *detector*. Where
    // it first started in this event stays its birth detector.
    void track_started(int track, Detector detector)
    {
      m_track = track;
      m_track_birth = m_birth.try_emplace(track, detector).first->second;
      m_track_known = true;
    }

    // *track* finished a step in *detector* at tick *now*. The first step of an
    // event has no start time and is not charged.
    void step_done(int track, Detector detector, std::uint64_t now)
    {
      if (!m_track_known || track != m_track)
      {
        m_unstamped_tracks += m_birth.count(track) == 0;
        track_started(track, detector);
      }
      if (!m_running)
      {
        return;
      }
      // The TSC can step back across a core migration.
      const std::uint64_t ticks = now > m_resumed ? now - m_resumed : 0;
      Charge &in = charge(detector);
      in.ticks_in += ticks;
      in.steps_in += 1;
      Charge &born = charge(m_track_birth);
      born.ticks_born += ticks;
      born.steps_born += 1;
    }

    // The next step starts at tick *now*.
    void resume(std::uint64_t now)
    {
      m_resumed = now;
      m_running = true;
    }

    // Indexed by detector, up to the last one charged.
    const std::vector<Charge> &charges() const { return m_charges; }
    // Tracks that stepped without a track_started.
    std::uint64_t unstamped_tracks() const { return m_unstamped_tracks; }

  private:
    Charge &charge(Detector detector)
    {
      if (detector >= m_charges.size())
      {
        m_charges.resize(detector + 1);
      }
      return m_charges[detector];
    }

    std::vector<Charge> m_charges;
    std::unordered_map<int, Detector> m_birth;
    // The track being followed, so that its steps need no lookup.
    int m_track{0};
    Detector m_track_birth{0};
    bool m_track_known{false};
    std::uint64_t m_unstamped_tracks{0};
    std::uint64_t m_resumed{0};
    bool m_running{false};
  };

} // namespace k4bench
