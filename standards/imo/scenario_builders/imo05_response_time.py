"""Shared scenario definitions for IMO Test 5."""

from copy import deepcopy

WALKABLE = "POLYGON ((0 0, 8 0, 8 5, 0 5, 0 0))"

EXIT = {
    "jps-exits_0": {
        "type": "polygon",
        "coordinates": [[0, 2], [1, 2], [1, 3], [0, 3], [0, 2]],
    }
}

DIST = {
    "jps-distributions_0": {
        "type": "polygon",
        "coordinates": [[5.5, 1.0], [7.5, 1.0], [7.5, 4.0], [5.5, 4.0], [5.5, 1.0]],
        "parameters": {
            "number": 10,
            "radius": 0.15,
            "v0": 1.2,
            "use_flow_spawning": False,
            "distribution_mode": "by_number",
            "radius_distribution": "constant",
            "v0_distribution": "constant",
            "use_premovement": True,
            "premovement_distribution": "uniform",
            "premovement_param_a": 10.0,
            "premovement_param_b": 100.0,
            "premovement_seed": 12345,
        },
        "journey_weights": [{"journey_id": "jps-journeys_0", "weight": 100}],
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


def build_scenario():
    return WALKABLE, {
        "config": {
            "simulation_settings": {
                "baseSeed": 42,
                "simulationParams": {
                    "model_type": "CollisionFreeSpeedModel",
                    "max_simulation_time": 180,
                },
            }
        },
        "distributions": deepcopy(DIST),
        "exits": deepcopy(EXIT),
        "journeys_v2": deepcopy(JOURNEYS_V2),
    }
