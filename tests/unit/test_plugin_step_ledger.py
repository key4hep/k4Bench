"""Unit tests for plugin/k4BenchStepLedger.h, compiled without Geant4."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

PLUGIN_DIR = Path(__file__).resolve().parents[2] / "plugin"

#: Replays one command per line on a ledger, then prints it as JSON.
_DRIVER = r"""
#include "k4BenchStepLedger.h"
#include <algorithm>
#include <iostream>
#include <string>

using Charge = k4bench::StepLedger::Charge;

std::vector<std::string> names;

std::size_t number(const std::string &name)
{
  const auto it = std::find(names.begin(), names.end(), name);
  if (it != names.end()) return it - names.begin();
  names.push_back(name);
  return names.size() - 1;
}

void print(const char *label, const k4bench::StepLedger &ledger,
           std::uint64_t Charge::*value, std::uint64_t Charge::*steps)
{
  std::cout << '"' << label << "\": {";
  const char *separator = "";
  for (std::size_t n = 0; n < ledger.charges().size(); ++n)
  {
    if (ledger.charges()[n].*steps == 0) continue;
    std::cout << separator << '"' << names[n] << "\": " << ledger.charges()[n].*value;
    separator = ", ";
  }
  std::cout << "}, ";
}

int main()
{
  k4bench::StepLedger ledger;
  std::string command, detector;
  int track;
  std::uint64_t now;
  while (std::cin >> command)
  {
    if (command == "event") ledger.begin_event();
    else if (command == "track" && std::cin >> track >> detector) ledger.track_started(track, number(detector));
    else if (command == "step" && std::cin >> track >> detector >> now) ledger.step_done(track, number(detector), now);
    else if (command == "resume" && std::cin >> now) ledger.resume(now);
    else return 1;
  }
  std::cout << "{";
  print("at_location", ledger, &Charge::ticks_in, &Charge::steps_in);
  print("by_birth", ledger, &Charge::ticks_born, &Charge::steps_born);
  print("intervals", ledger, &Charge::steps_in, &Charge::steps_in);
  std::cout << "\"unstamped\": " << ledger.unstamped_tracks() << "}";
}
"""


@pytest.fixture(scope="module")
def replay(tmp_path_factory):
    """Run commands on a ledger and return what it charged."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    directory = tmp_path_factory.mktemp("step_ledger")
    source, program = directory / "driver.cpp", directory / "driver"
    source.write_text(_DRIVER)
    subprocess.run(
        [compiler, "-std=c++17", "-I", str(PLUGIN_DIR), str(source), "-o", str(program)],
        env={**os.environ, "CCACHE_DISABLE": "1"}, check=True, capture_output=True, text=True,
    )

    def run(commands: str) -> dict:
        result = subprocess.run(
            [str(program)], input=commands, check=True, capture_output=True, text=True,
        )
        return json.loads(result.stdout)

    return run


def test_a_step_is_charged_to_the_detector_it_was_made_in(replay):
    """The first step after a boundary is the new detector's, not the old one's."""
    charged = replay("""
        event
        track 1 Vertex
        step 1 Vertex 100   resume 100
        step 1 Vertex 110   resume 110
        step 1 ECal   140   resume 140
        step 1 HCal   240   resume 240
    """)
    assert charged["at_location"] == {"Vertex": 10, "ECal": 30, "HCal": 100}
    assert charged["intervals"] == {"Vertex": 1, "ECal": 1, "HCal": 1}
    assert charged["by_birth"] == {"Vertex": 140}


def test_time_between_a_step_and_resuming_is_charged_to_no_detector(replay):
    charged = replay("""
        event
        track 1 ECal
        step 1 ECal 100   resume 150
        step 1 ECal 160   resume 210
        step 1 ECal 220   resume 270
    """)
    assert charged["at_location"] == {"ECal": 20}
    assert charged["by_birth"] == {"ECal": 20}


def test_a_secondary_is_born_where_it_starts_not_where_its_parent_ended(replay):
    charged = replay("""
        event
        track 1 unattributed
        step 1 ECal 100   resume 100
        step 1 HCal 110   resume 110
        track 2 ECal
        step 2 ECal 115   resume 115
        step 2 HCal 118   resume 118
    """)
    assert charged["by_birth"] == {"unattributed": 10, "ECal": 8}


def test_a_suspended_track_keeps_its_birth_detector(replay):
    charged = replay("""
        event
        track 1 ECal
        step 1 HCal 100   resume 100
        track 1 HCal
        step 1 HCal 107   resume 107
    """)
    assert charged["by_birth"] == {"ECal": 7}


def test_an_event_starts_from_nothing(replay):
    """Neither the time since the previous event nor its tracks carry over."""
    charged = replay("""
        event
        track 1 ECal
        step 1 ECal 100   resume 100
        step 9 ECal 105   resume 105
        event
        track 1 HCal
        step 1 HCal 900   resume 900
        step 1 HCal 903   resume 903
    """)
    assert charged == {
        "at_location": {"HCal": 3}, "by_birth": {"HCal": 3}, "intervals": {"HCal": 1}, "unstamped": 0,
    }


def test_a_track_never_announced_is_born_in_its_first_step_and_counted(replay):
    charged = replay("""
        event
        step 4 ECal 100   resume 100
        step 4 HCal 106   resume 106
    """)
    assert charged["by_birth"] == {"ECal": 6}
    assert charged["unstamped"] == 1


def test_a_clock_stepping_back_charges_nothing(replay):
    charged = replay("""
        event
        track 1 ECal
        step 1 ECal 100   resume 100
        step 1 ECal 90    resume 90
        step 1 ECal 95    resume 95
    """)
    assert charged["at_location"] == {"ECal": 5}
