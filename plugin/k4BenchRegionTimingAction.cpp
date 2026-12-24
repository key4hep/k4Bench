// k4BenchRegionTimingAction.cpp
//
// DDG4 stepping + tracking + event actions that record per-event,
// per-(top-level-)detector wall time spent inside Geant4 stepping. The
// attribution is based on DD4hep DetElement children of the world (the
// same notion of "subdetector" used by ablation tools), not on Geant4
// G4Region. This matters because in many production geometries
// (e.g. FCCee ALLEGRO o1_v03) only a subset of detectors have explicit
// regions, so a region-based view dumps most of the simulation time into
// "DefaultRegionForTheWorld".
//
// Two complementary views are produced:
//
//   - "at_location": time charged to the detector the step is currently in.
//   - "by_birth":    time charged to the detector in which the track was
//                    created, resolved from the placement the track starts
//                    in when Geant4 begins tracking it. Primaries born in
//                    vacuum (e.g., the IP) attribute to
//                    "unattributed" since they truly are not inside any
//                    subdetector at creation.
//
// The gap between the two views is informative: it tells you how much of a
// detector's cost is intrinsic (born and tracked there) vs. imported
// (born there but tracked through downstream detectors).
//
// Steps that fall outside any DetElement (typically vacuum transport
// through the world volume, or beampipe-like structures that are not
// modelled as their own DetElement) are bucketed as "unattributed".
//
// Output path is controlled via:
//
//   K4BENCH_REGION_JSON=/path/to/output.json
//
// If unset, defaults to:
//
//   k4bench_regions.json
//
// (The env var name and class names keep the word "Region" for backward
// compatibility with the build system and steering scripts. The output
// schema is keyed by DD4hep DetElement name; see "attribution" field.)
//
// Overhead notes:
// - Uses __rdtscp where available (x86_64 Linux), falling back to
//   std::chrono::steady_clock otherwise.
// - TSC frequency is calibrated against steady_clock at first event begin.
// - A step costs two timer reads, a walk up its placement hierarchy and a
//   few map lookups. The clock is stopped meanwhile (k4BenchStepLedger.h),
//   so that work is in the event's unaccounted time, not in a detector's.
// - A track costs one more walk and a map insert when it starts. That is
//   charged with its first step, like Geant4's own work between tracks.
//
// Multithreading:
// - This plugin assumes single-threaded simulation. At first event begin
//   it checks G4Threading::IsMultithreadedApplication() and disables
//   itself (with an ERROR printout) if MT is detected.
//
// Output schema version: 1.

#include <DDG4/Geant4SteppingAction.h>
#include <DDG4/Geant4TrackingAction.h>
#include <DDG4/Geant4EventAction.h>
#include <DDG4/Geant4Context.h>
#include <DDG4/Geant4Mapping.h>
#include <DD4hep/Detector.h>
#include <DD4hep/DetElement.h>
#include <DD4hep/Volumes.h>
#include <DD4hep/Printout.h>

#include <TGeoNode.h>
#include <TGeoVolume.h>

#include <G4Step.hh>
#include <G4Track.hh>
#include <G4Event.hh>
#include <G4LogicalVolume.hh>
#include <G4VPhysicalVolume.hh>
#include <G4TouchableHandle.hh>
#include <G4Threading.hh>

#include "k4BenchStepLedger.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#define K4BENCH_HAVE_RDTSCP 1
#else
#define K4BENCH_HAVE_RDTSCP 0
#endif

namespace dd4hep
{
  namespace sim
  {

    static const std::string kUnattributed = "unattributed";

    // -----------------------------------------------------------------------
    // Low-overhead timer
    //
    // On x86_64 Linux we use __rdtscp (read TSC + serialize). The TSC is
    // calibrated against std::chrono::steady_clock with three short rounds,
    // taking the median to reduce sensitivity to scheduling jitter and
    // transient frequency events. On other platforms we fall back to
    // steady_clock::now() directly.
    // -----------------------------------------------------------------------

    struct TscTimer
    {
      double nsPerTick{1.0};
      bool useRdtscp{false};

      static inline std::uint64_t rdtscpNow()
      {
#if K4BENCH_HAVE_RDTSCP
        unsigned int aux;
        return __rdtscp(&aux);
#else
        return 0;
#endif
      }

      static inline std::uint64_t steadyNs()
      {
        using namespace std::chrono;
        return duration_cast<nanoseconds>(
                   steady_clock::now().time_since_epoch())
            .count();
      }

      void calibrate()
      {
#if K4BENCH_HAVE_RDTSCP
        constexpr int kRounds = 3;
        constexpr auto kWindow = std::chrono::milliseconds(15);

        std::vector<double> samples;
        samples.reserve(kRounds);

        for (int r = 0; r < kRounds; ++r)
        {
          const std::uint64_t tsc0 = rdtscpNow();
          const std::uint64_t ns0 = steadyNs();

          const auto deadline = std::chrono::steady_clock::now() + kWindow;
          while (std::chrono::steady_clock::now() < deadline)
          {
            // Spin.
          }

          const std::uint64_t tsc1 = rdtscpNow();
          const std::uint64_t ns1 = steadyNs();

          const double dTsc = static_cast<double>(tsc1 - tsc0);
          const double dNs = static_cast<double>(ns1 - ns0);

          if (dTsc > 0.0 && dNs > 0.0)
          {
            samples.push_back(dNs / dTsc);
          }
        }

        if (samples.empty())
        {
          nsPerTick = 1.0;
          useRdtscp = false;
          return;
        }

        std::sort(samples.begin(), samples.end());
        nsPerTick = samples[samples.size() / 2];
        useRdtscp = true;
#else
        nsPerTick = 1.0;
        useRdtscp = false;
#endif
      }

      inline std::uint64_t now() const
      {
#if K4BENCH_HAVE_RDTSCP
        if (useRdtscp)
        {
          return rdtscpNow();
        }
#endif
        return steadyNs();
      }

      inline double toSeconds(std::uint64_t ticks) const
      {
#if K4BENCH_HAVE_RDTSCP
        if (useRdtscp)
        {
          return static_cast<double>(ticks) * nsPerTick * 1e-9;
        }
#endif
        return static_cast<double>(ticks) * 1e-9;
      }
    };

    // -----------------------------------------------------------------------
    // Detector-volume index
    //
    // Built once at first event begin from the DD4hep Detector singleton.
    // Holds two structures:
    //
    //   - topLogVols:  set of G4LogicalVolume* corresponding to the
    //                  placement of each top-level DetElement.
    //                  (i.e. detector.world().children())
    //   - lvToDetector: cache of "ancestor walk" results. For a given
    //                   LogicalVolume L, lvToDetector[L] is the name of
    //                   the top-level detector that contains L (or
    //                   "unattributed" if none does).
    //
    // The cache is populated lazily by the stepping action: on first
    // encounter of an L, we walk up its placement hierarchy to the world
    // and check at each level whether the volume is in topLogVols. The
    // result is memoized so subsequent steps in the same L are O(1).
    // -----------------------------------------------------------------------

    struct DetectorVolumeIndex
    {
      // top-level placement LV -> detector name
      std::unordered_map<const G4LogicalVolume *, std::string> topLogVols;

      // any LV -> resolved detector name (after walk)
      std::unordered_map<const G4LogicalVolume *, std::string> lvToDetector;

      // Pairs of (LV, losing detector name) for which we've already
      // issued an ownership-collision warning. Prevents one collision
      // from spamming once per daughter placement.
      std::set<std::pair<const G4LogicalVolume *, std::string>> warnedCollisions;

      bool built{false};

      // Walk the DD4hep DetElement tree starting from the world's children
      // and record the G4 logical volumes that should attribute time to
      // each top-level detector.
      //
      // Two cases:
      //
      //   1. Solid top-level volume (e.g. ECalBarrel's envelope): record
      //      its G4LogicalVolume directly.
      //
      //   2. Assembly top-level volume (e.g. BeBeampipe_assembly):
      //      Geant4 dissolves assemblies at translation, so the assembly
      //      LV itself does not exist in G4LogicalVolumeStore. Instead we
      //      index every G4LogicalVolume reachable from the assembly's
      //      child placements, all mapped to the top-level DetElement
      //      name.
      //
      // For assemblies we walk the TGeo daughter tree recursively because
      // assemblies can nest other assemblies. Each "real" (non-assembly)
      // daughter volume found contributes its G4LV to topLogVols.
      void buildFromDD4hep()
      {
        if (built)
        {
          return;
        }
        built = true;

        Detector &detector = Detector::getInstance();

        const auto children = detector.world().children();

        std::size_t solidCount = 0;
        std::size_t assemblyCount = 0;
        std::size_t assemblyLeafCount = 0;
        std::size_t failedCount = 0;

        for (const auto &kv : children)
        {
          const std::string &name = kv.first;
          DetElement de = kv.second;

          PlacedVolume pv = de.placement();
          if (!pv.isValid())
          {
            continue;
          }
          Volume vol = pv.volume();
          if (!vol.isValid())
          {
            continue;
          }

          if (vol.isAssembly())
          {
            // Walk the assembly's TGeo node tree and index every concrete
            // (non-assembly) descendant's G4LV under this detector's name.
            const std::size_t before = topLogVols.size();
            const std::size_t daughterCount = countAssemblyDaughters(vol);
            const std::size_t lostToOther =
                indexAssemblyDescendants(vol, name);
            const std::size_t added = topLogVols.size() - before;

            if (added == 0)
            {
              if (daughterCount == 0)
              {
                // Empty assembly with no daughter nodes at all. This is a
                // legitimate geometry pattern: DetElements registered
                // purely for field maps, alignment frames, or other
                // bookkeeping have no placed volumes. Nothing to
                // attribute, and that's correct.
                printout(
                    INFO,
                    "k4BenchRegionTimingAction",
                    "Top-level detector '%s' is an empty assembly "
                    "(no daughter volumes). Skipping; no time can be "
                    "attributed to it.",
                    name.c_str());
              }
              else if (lostToOther > 0)
              {
                // All resolvable daughters were already claimed by other
                // top-level detectors: two DetElements place the same
                // volumes. The per-LV warnings above already explained
                // where the time went.
                printout(
                    INFO,
                    "k4BenchRegionTimingAction",
                    "Top-level detector '%s' shares all %zu of its "
                    "resolvable daughters with another detector "
                    "(see collision warnings above). Time will be "
                    "attributed to the first-claiming detector.",
                    name.c_str(),
                    lostToOther);
              }
              else
              {
                // Assembly had daughters but none resolved to a
                // G4LogicalVolume. This IS a problem worth warning
                // about -- the geometry has real volumes here that we
                // can't attribute.
                printout(
                    WARNING,
                    "k4BenchRegionTimingAction",
                    "Top-level detector '%s' is an assembly with %zu "
                    "daughter node(s) but none resolved to a "
                    "G4LogicalVolume; steps inside it will be "
                    "'unattributed'.",
                    name.c_str(),
                    daughterCount);
              }
              failedCount += 1;
            }
            else
            {
              assemblyCount += 1;
              assemblyLeafCount += added;
            }
            continue;
          }

          // Regular solid volume: index it directly.
          const std::string volName = vol.name();
          const G4LogicalVolume *lv = g4LogicalVolume(vol);
          if (lv == nullptr)
          {
            printout(
                WARNING,
                "k4BenchRegionTimingAction",
                "Could not find G4LogicalVolume for top-level detector "
                "'%s' (volume '%s'); steps inside it will be "
                "'unattributed'.",
                name.c_str(),
                volName.c_str());
            failedCount += 1;
            continue;
          }

          topLogVols[lv] = name;
          lvToDetector[lv] = name;
          solidCount += 1;
        }

        printout(
            INFO,
            "k4BenchRegionTimingAction",
            "Indexed %zu top-level detectors for timing attribution "
            "(%zu solid + %zu assemblies covering %zu child LVs; %zu failed).",
            solidCount + assemblyCount,
            solidCount,
            assemblyCount,
            assemblyLeafCount,
            failedCount);
      }

      // Count direct daughters of an assembly without descending. Used to
      // distinguish "empty assembly" (legitimate, e.g., field-only
      // DetElement) from "assembly with daughters we couldn't resolve"
      // (real problem).
      static std::size_t countAssemblyDaughters(const Volume &assemblyVol)
      {
        TGeoVolume *tvol = assemblyVol.ptr();
        if (tvol == nullptr)
        {
          return 0;
        }
        return static_cast<std::size_t>(tvol->GetNdaughters());
      }

      // Recursively walk an assembly volume's daughter tree, registering
      // every concrete (non-assembly) G4LogicalVolume found under the
      // given detector name. Nested assemblies are descended into.
      //
      // Returns the number of daughters that resolved to a G4LV but were
      // *not* registered because another top-level detector already
      // claimed them. This lets the caller distinguish "no resolvable
      // children" from "all children belong to another detector".
      std::size_t indexAssemblyDescendants(
          const Volume &assemblyVol,
          const std::string &detectorName)
      {
        std::size_t lostToOtherDetector = 0;
        TGeoVolume *tvol = assemblyVol.ptr();
        if (tvol == nullptr)
        {
          return 0;
        }
        const Int_t nDaughters = tvol->GetNdaughters();
        for (Int_t i = 0; i < nDaughters; ++i)
        {
          TGeoNode *node = tvol->GetNode(i);
          if (node == nullptr)
          {
            continue;
          }
          TGeoVolume *daughterTVol = node->GetVolume();
          if (daughterTVol == nullptr)
          {
            continue;
          }
          Volume daughter(daughterTVol);
          if (daughter.isAssembly())
          {
            // Nested assembly: recurse without registering this level.
            lostToOtherDetector += indexAssemblyDescendants(daughter, detectorName);
            continue;
          }
          // Concrete volume: find its G4LV and register it.
          const std::string daughterName = daughterTVol->GetName();
          const G4LogicalVolume *lv = g4LogicalVolume(daughter);
          if (lv == nullptr)
          {
            // Not converted to Geant4 (a vetoed volume). Skip silently; the
            // assembly-level warning will fire only if NOTHING is indexed.
            continue;
          }
          // First registration wins. If an LV is somehow reachable from
          // two top-level detectors, the first one named owns it. We log
          // the collision exactly once per (LV, losing_detector) pair
          // so duplicate placements within one assembly don't spam.
          auto existing = topLogVols.find(lv);
          if (existing == topLogVols.end())
          {
            topLogVols[lv] = detectorName;
            lvToDetector[lv] = detectorName;
          }
          else if (existing->second != detectorName)
          {
            lostToOtherDetector += 1;
            const auto warnKey = std::make_pair(lv, detectorName);
            if (warnedCollisions.insert(warnKey).second)
            {
              printout(
                  WARNING,
                  "k4BenchRegionTimingAction",
                  "G4LogicalVolume '%s' is reachable from both top-level "
                  "detector '%s' (first claim) and '%s' (ignored). Steps "
                  "in this LV will be attributed to the first claimer.",
                  daughterName.c_str(),
                  existing->second.c_str(),
                  detectorName.c_str());
            }
          }
        }
        return lostToOtherDetector;
      }

      // Resolve a LogicalVolume to its containing top-level detector name.
      //
      // Caching policy: we ONLY cache positive results that depend solely
      // on the LogicalVolume identity (i.e., the LV is itself a registered
      // top-level placement). We do NOT cache results obtained by walking
      // the touchable ancestry, because the same LV can be placed under
      // different parents in principle, reaching different top-level
      // detectors. Caching the walk result would force one answer
      // globally and silently misattribute on the second placement.
      //
      // In practice for ALLEGRO each detector's LVs are unique to that
      // detector, so the touchable walk gives the same answer every time,
      // but we don't rely on that assumption.
      const std::string &resolveByTouchable(
          const G4LogicalVolume *currentLv,
          const G4VTouchable *touch)
      {
        if (currentLv == nullptr)
        {
          return kUnattributed;
        }

        // Direct hit: currentLv is itself a registered top-level placement.
        // This case is LV-only and safe to cache (and was pre-cached at
        // index time).
        auto direct = lvToDetector.find(currentLv);
        if (direct != lvToDetector.end())
        {
          return direct->second;
        }

        // Walk up the touchable hierarchy looking for an ancestor that IS
        // registered. Do NOT cache the result against currentLv, because
        // the answer depended on the specific placement chain, not on the
        // LV identity alone.
        if (touch != nullptr)
        {
          const int depth = touch->GetHistoryDepth();
          for (int d = 0; d <= depth; ++d)
          {
            const G4VPhysicalVolume *pv = touch->GetVolume(d);
            if (pv == nullptr)
            {
              continue;
            }
            const G4LogicalVolume *lv = pv->GetLogicalVolume();
            auto it = topLogVols.find(lv);
            if (it != topLogVols.end())
            {
              return it->second;
            }
          }
        }

        // No ancestor matched. We deliberately do not cache an
        // "unattributed" verdict against currentLv: the same LV may be
        // visited again under a different placement chain that DOES
        // reach a registered detector, and a cached negative result
        // would force it to remain unattributed forever.
        return kUnattributed;
      }

    private:
      // The G4LogicalVolume DDG4 made from a DD4hep volume, or nullptr. Not
      // looked up by name: names are not unique (both sides of a beam pipe
      // element, or the endcaps of several detectors, may share one).
      static const G4LogicalVolume *g4LogicalVolume(const Volume &volume)
      {
        const auto &volumes = Geant4Mapping::instance().data().g4Volumes;
        const auto it = volumes.find(volume);
        return it == volumes.end() ? nullptr : it->second;
      }
    };

    // -----------------------------------------------------------------------
    // Shared state between stepping action, tracking action, and event
    // action.
    //
    // Single-threaded by design. Held as a function-local static so all
    // three plugins see the same instance regardless of construction order.
    // -----------------------------------------------------------------------

    struct RegionTimingState
    {
      TscTimer timer;
      DetectorVolumeIndex detIndex;
      std::once_flag initialised;
      bool enabled{true};

      // The current event's time per detector.
      k4bench::StepLedger ledger;

      // Per-event history.
      std::vector<int> eventNumbers;
      std::vector<std::map<std::string, double>> atLocationHistory;
      std::vector<std::map<std::string, double>> byBirthHistory;
      std::vector<std::map<std::string, std::uint64_t>> intervalCountHistory;
      std::vector<double> eventWallSeconds;
      std::vector<double> eventRegionSumSeconds;
      std::vector<double> eventUnaccountedSeconds;
      std::vector<std::uint64_t> eventBirthFallbacks;

      double perStepOverheadSeconds{0.0};
      std::string outputFile{"k4bench_regions.json"};
      bool finalized{false};

      static RegionTimingState &instance()
      {
        static RegionTimingState s;
        return s;
      }

      void initOnFirstEvent()
      {
        // Returns only once the initialisation is over, so no thread sees
        // "enabled" before the multithreading check below has set it.
        std::call_once(initialised, [this] { init(); });
      }

      void init()
      {
        if (G4Threading::IsMultithreadedApplication())
        {
          enabled = false;
          printout(
              ERROR,
              "k4BenchRegionTimingAction",
              "Multithreaded Geant4 detected; disabling per-detector "
              "timing. This plugin is single-threaded only.");
          return;
        }

        timer.calibrate();
        measureOverhead();
        detIndex.buildFromDD4hep();
      }

      void measureOverhead()
      {
        constexpr int kIterations = 200000;
        std::map<std::string, std::uint64_t> dummy;
        const std::string key = "__overhead_probe__";
        dummy[key] = 0;

        const std::uint64_t wallStart = TscTimer::steadyNs();

        std::uint64_t prev = timer.now();
        for (int i = 0; i < kIterations; ++i)
        {
          const std::uint64_t cur = timer.now();
          dummy[key] += (cur - prev);
          prev = cur;
        }

        const std::uint64_t wallEnd = TscTimer::steadyNs();
        const double totalSeconds = (wallEnd - wallStart) * 1e-9;

        perStepOverheadSeconds = totalSeconds / static_cast<double>(kIterations);
      }
    };

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    // Resolve a G4Step to a detector name using the cached index.
    static inline const std::string &stepDetectorName(
        const G4Step *step,
        DetectorVolumeIndex &index)
    {
      if (step == nullptr)
      {
        return kUnattributed;
      }
      const G4StepPoint *pre = step->GetPreStepPoint();
      if (pre == nullptr)
      {
        return kUnattributed;
      }
      const G4VPhysicalVolume *phys = pre->GetPhysicalVolume();
      if (phys == nullptr)
      {
        return kUnattributed;
      }
      const G4LogicalVolume *lv = phys->GetLogicalVolume();
      const G4VTouchable *touch = pre->GetTouchable();
      return index.resolveByTouchable(lv, touch);
    }

    // Resolve the detector a track starts in. Geant4 sets the track's touchable
    // before the tracking action's begin(), by locating its position when the
    // process that created it set none. A track starting outside the world has
    // no volume.
    static inline const std::string &trackStartDetectorName(
        const G4Track *track,
        DetectorVolumeIndex &index)
    {
      const G4VPhysicalVolume *phys = track->GetVolume();
      if (phys == nullptr)
      {
        return kUnattributed;
      }
      return index.resolveByTouchable(phys->GetLogicalVolume(), track->GetTouchable());
    }

    // -----------------------------------------------------------------------
    // k4BenchRegionTrackingAction
    //
    // Records the detector every track starts in, so the stepping action can
    // charge its steps there.
    // -----------------------------------------------------------------------

    class k4BenchRegionTrackingAction : public Geant4TrackingAction
    {
    public:
      k4BenchRegionTrackingAction(
          Geant4Context *ctx,
          const std::string &name)
          : Geant4TrackingAction(ctx, name)
      {
      }

      virtual ~k4BenchRegionTrackingAction() = default;

      void begin(const G4Track *track) override
      {
        auto &state = RegionTimingState::instance();
        if (!state.enabled || track == nullptr)
        {
          return;
        }

        state.ledger.track_started(track->GetTrackID(), trackStartDetectorName(track, state.detIndex));
      }
    };

    // Forward declaration.
    static void finalizeAndWrite();

    // -----------------------------------------------------------------------
    // k4BenchRegionTimingAction
    //
    // The stepping action: charges the step just finished.
    // -----------------------------------------------------------------------

    class k4BenchRegionTimingAction : public Geant4SteppingAction
    {
    public:
      k4BenchRegionTimingAction(
          Geant4Context *ctx,
          const std::string &name)
          : Geant4SteppingAction(ctx, name)
      {
        const char *env = std::getenv("K4BENCH_REGION_JSON");
        auto &state = RegionTimingState::instance();
        state.outputFile = env ? env : "k4bench_regions.json";

        constexpr std::size_t reserveSize = 10000;
        state.eventNumbers.reserve(reserveSize);
        state.atLocationHistory.reserve(reserveSize);
        state.byBirthHistory.reserve(reserveSize);
        state.intervalCountHistory.reserve(reserveSize);
        state.eventWallSeconds.reserve(reserveSize);
        state.eventRegionSumSeconds.reserve(reserveSize);
        state.eventUnaccountedSeconds.reserve(reserveSize);
        state.eventBirthFallbacks.reserve(reserveSize);

        printout(
            INFO,
            "k4BenchRegionTimingAction",
            "Will write per-detector metrics to %s at end of run",
            state.outputFile.c_str());
      }

      virtual ~k4BenchRegionTimingAction()
      {
        finalizeAndWrite();
      }

      void operator()(const G4Step *step, G4SteppingManager * /*mgr*/) override
      {
        auto &state = RegionTimingState::instance();
        if (!state.enabled || step == nullptr)
        {
          return;
        }

        const std::uint64_t nowTick = state.timer.now();

        state.ledger.step_done(
            step->GetTrack()->GetTrackID(), stepDetectorName(step, state.detIndex), nowTick);
        state.ledger.resume(state.timer.now());
      }
    };

    // -----------------------------------------------------------------------
    // k4BenchRegionEventAction
    // -----------------------------------------------------------------------

    class k4BenchRegionEventAction : public Geant4EventAction
    {
    private:
      using Clock = std::chrono::steady_clock;
      Clock::time_point m_eventWallStart;

    public:
      k4BenchRegionEventAction(
          Geant4Context *ctx,
          const std::string &name)
          : Geant4EventAction(ctx, name)
      {
      }

      virtual ~k4BenchRegionEventAction()
      {
        finalizeAndWrite();
      }

      void begin(const G4Event * /*event*/) override
      {
        auto &state = RegionTimingState::instance();

        state.initOnFirstEvent();

        if (!state.enabled)
        {
          return;
        }

        state.ledger.begin_event();
        m_eventWallStart = Clock::now();
      }

      void end(const G4Event *event) override
      {
        auto &state = RegionTimingState::instance();
        if (!state.enabled)
        {
          return;
        }

        const double wallSeconds =
            std::chrono::duration<double>(Clock::now() - m_eventWallStart).count();

        std::map<std::string, double> atLocSec;
        std::map<std::string, double> byBirthSec;
        double regionSum = 0.0;

        for (const auto &kv : state.ledger.at_location())
        {
          const double s = state.timer.toSeconds(kv.second);
          atLocSec[kv.first] = s;
          regionSum += s;
        }
        for (const auto &kv : state.ledger.by_birth())
        {
          byBirthSec[kv.first] = state.timer.toSeconds(kv.second);
        }

        state.eventNumbers.push_back(event->GetEventID());
        state.atLocationHistory.push_back(std::move(atLocSec));
        state.byBirthHistory.push_back(std::move(byBirthSec));
        state.intervalCountHistory.push_back(state.ledger.intervals());
        state.eventWallSeconds.push_back(wallSeconds);
        state.eventRegionSumSeconds.push_back(regionSum);
        state.eventUnaccountedSeconds.push_back(wallSeconds - regionSum);
        state.eventBirthFallbacks.push_back(state.ledger.unstamped_tracks());
      }
    };

    // -----------------------------------------------------------------------
    // JSON writer
    // -----------------------------------------------------------------------

    static void writeStringQuoted(std::ofstream &out, const std::string &s)
    {
      out << "\"";
      for (char c : s)
      {
        switch (c)
        {
        case '"':
          out << "\\\"";
          break;
        case '\\':
          out << "\\\\";
          break;
        case '\n':
          out << "\\n";
          break;
        case '\r':
          out << "\\r";
          break;
        case '\t':
          out << "\\t";
          break;
        default:
          out << c;
        }
      }
      out << "\"";
    }

    template <typename T>
    static void writeRegionMap(
        std::ofstream &out,
        const std::map<std::string, T> &m,
        int precision)
    {
      out << "{";
      bool first = true;
      for (const auto &kv : m)
      {
        if (!first)
        {
          out << ", ";
        }
        first = false;
        writeStringQuoted(out, kv.first);
        out << ": ";
        if constexpr (std::is_floating_point_v<T>)
        {
          out << std::fixed << std::setprecision(precision) << kv.second;
        }
        else
        {
          out << kv.second;
        }
      }
      out << "}";
    }

    template <typename T>
    static void writeRegionHistory(
        std::ofstream &out,
        const std::string &key,
        const std::vector<std::map<std::string, T>> &history,
        int precision,
        bool last)
    {
      out << "  \"" << key << "\": [";
      for (std::size_t i = 0; i < history.size(); ++i)
      {
        if (i > 0)
        {
          out << ", ";
        }
        writeRegionMap(out, history[i], precision);
      }
      out << (last ? "]\n" : "],\n");
    }

    template <typename T>
    static void writeScalarArray(
        std::ofstream &out,
        const std::string &key,
        const std::vector<T> &values,
        int precision,
        bool last)
    {
      out << "  \"" << key << "\": [";
      for (std::size_t i = 0; i < values.size(); ++i)
      {
        if (i > 0)
        {
          out << ", ";
        }
        if constexpr (std::is_floating_point_v<T>)
        {
          out << std::fixed << std::setprecision(precision) << values[i];
        }
        else
        {
          out << values[i];
        }
      }
      out << (last ? "]\n" : "],\n");
    }

    static void finalizeAndWrite()
    {
      auto &state = RegionTimingState::instance();

      if (state.finalized)
      {
        return;
      }
      if (!state.enabled)
      {
        state.finalized = true;
        return;
      }
      if (state.atLocationHistory.empty())
      {
        state.finalized = true;
        return;
      }

      std::ofstream out(state.outputFile, std::ios::out | std::ios::trunc);
      if (!out.is_open())
      {
        printout(
            ERROR,
            "k4BenchRegionTimingAction",
            "Could not open output file: %s",
            state.outputFile.c_str());
        state.finalized = true;
        return;
      }

      out << "{\n";

      out << "  \"schema_version\": 1,\n";
      out << "  \"attribution\": \"dd4hep_top_level_detelement\",\n";
      out << "  \"timer\": \""
          << (state.timer.useRdtscp ? "rdtscp" : "steady_clock")
          << "\",\n";
      out << "  \"per_step_timer_overhead_ns\": "
          << std::fixed << std::setprecision(2)
          << (state.perStepOverheadSeconds * 1e9) << ",\n";
      out << "  \"per_step_timer_overhead_note\": \"Cost of two timer "
          << "reads plus a map increment, measured at startup. This and the "
          << "rest of the plugin's work per step (the touchable walk and "
          << "the map lookups) are in event_unaccounted_seconds, not in a "
          << "detector's time.\",\n";
      out << "  \"interval_counts_note\": \"Counts of timer intervals "
          << "attributed to each detector: its steps, except that the first "
          << "step of an event is not timed.\",\n";
      // Deduplicate detector names from topLogVols (which has one entry
      // per indexed G4LogicalVolume, so assemblies contribute multiple
      // entries pointing to the same name) and emit both:
      //   - a unique sorted name list (what users actually want to see)
      //   - a per-detector LV count (diagnostic: shows assembly fan-out)
      std::map<std::string, std::size_t> lvCountByDetector;
      for (const auto &kv : state.detIndex.topLogVols)
      {
        lvCountByDetector[kv.second] += 1;
      }

      out << "  \"indexed_top_level_detectors\": [";
      {
        bool first = true;
        for (const auto &kv : lvCountByDetector)
        {
          if (!first)
          {
            out << ", ";
          }
          first = false;
          writeStringQuoted(out, kv.first);
        }
      }
      out << "],\n";

      out << "  \"indexed_top_level_detector_lv_counts\": {";
      {
        bool first = true;
        for (const auto &kv : lvCountByDetector)
        {
          if (!first)
          {
            out << ", ";
          }
          first = false;
          writeStringQuoted(out, kv.first);
          out << ": " << kv.second;
        }
      }
      out << "},\n";

      writeScalarArray(out, "event_numbers", state.eventNumbers, 0, false);
      writeScalarArray(out, "event_wall_seconds", state.eventWallSeconds, 6, false);
      writeScalarArray(out, "event_region_sum_seconds", state.eventRegionSumSeconds, 6, false);
      writeScalarArray(out, "event_unaccounted_seconds", state.eventUnaccountedSeconds, 6, false);
      writeScalarArray(out, "event_birth_fallbacks", state.eventBirthFallbacks, 0, false);

      writeRegionHistory(out, "at_location_seconds", state.atLocationHistory, 6, false);
      writeRegionHistory(out, "by_birth_seconds", state.byBirthHistory, 6, false);
      writeRegionHistory(out, "interval_counts", state.intervalCountHistory, 0, true);

      out << "}\n";

      printout(
          INFO,
          "k4BenchRegionTimingAction",
          "Per-detector metrics written to %s (%zu events)",
          state.outputFile.c_str(),
          state.atLocationHistory.size());

      state.finalized = true;
    }

  } // namespace sim
} // namespace dd4hep

#include <DDG4/Factories.h>

DECLARE_GEANT4ACTION(k4BenchRegionTimingAction)
DECLARE_GEANT4ACTION(k4BenchRegionTrackingAction)
DECLARE_GEANT4ACTION(k4BenchRegionEventAction)
