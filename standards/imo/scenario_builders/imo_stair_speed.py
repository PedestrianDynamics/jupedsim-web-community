"""Shared staircase scenarios for IMO Tests 2 and 3."""

import json
import tempfile
from pathlib import Path

from jupedsim_scenarios import load_scenario, run_scenario


def build_scenario(speed_factor):
    """Build the original IMO staircase configuration."""
    WALKABLE = "POLYGON ((0 0, 10.4 0, 10.4 2, 0 2, 0 0))"
    EXIT = {
        "jps-exits_0": {
            "type": "polygon",
            # Exit deliberately widened to 20 cm (was 5 cm) so the
            # direct-steering arrival waypoint lands inside the polygon.
            # See jupedsim-scenarios#15.
            "coordinates": [
                [10.20, 0.8],
                [10.4, 0.8],
                [10.4, 1.2],
                [10.20, 1.2],
                [10.20, 0.8],
            ],
        }
    }
    DIST = {
        "jps-distributions_0": {
            "type": "polygon",
            "coordinates": [
                [0.0, 0.75],
                [0.5, 0.75],
                [0.5, 1.25],
                [0.0, 1.25],
                [0.0, 0.75],
            ],
            "parameters": {
                "number": 1,
                "radius": 0.15,
                "v0": 2.0,
                "use_flow_spawning": False,
                "distribution_mode": "by_number",
                "radius_distribution": "constant",
                "v0_distribution": "constant",
            },
            "journey_weights": [{"journey_id": "jps-journeys_0", "weight": 100}],
        }
    }
    ZONES = {
        "jps-zones_0": {
            "coordinates": [[0, 0], [10.4, 0], [10.4, 2], [0, 2], [0, 0]],
            "speed_factor": speed_factor,
        }
    }
    JOURNEYS_V2 = [
        {
            "id": "jps-journeys_0",
            "name": "jps-journeys_0",
            "color": "#888888",
            "sequence": ["jps-exits_0"],
        }
    ]

    DIST["jps-distributions_0"]["parameters"]["v0"] = 1.0 / speed_factor

    raw = {
        "config": {
            "simulation_settings": {
                "baseSeed": 42,
                "simulationParams": {
                    "model_type": "CollisionFreeSpeedModel",
                    "max_simulation_time": 60,
                },
            }
        },
        "distributions": DIST,
        "exits": EXIT,
        "zones": ZONES,
        "journeys_v2": JOURNEYS_V2,
    }

    return WALKABLE, raw


def run_stair_scenario(speed_factor):
    """Run the staircase scenario and retain its measurements."""
    walkable, raw = build_scenario(speed_factor)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir)
        (path / "config.json").write_text(
            json.dumps(raw), encoding="utf-8"
        )
        (path / "geometry.wkt").write_text(
            walkable, encoding="utf-8"
        )

        scenario = load_scenario(str(path))
        result = run_scenario(scenario, seed=42)

        try:
            return {
                "evacuation_time": result.evacuation_time,
                "total_agents": result.total_agents,
                "frame_rate": result.frame_rate,
                "trajectory": result.trajectory_dataframe().copy(),
            }
        finally:
            result.cleanup()
