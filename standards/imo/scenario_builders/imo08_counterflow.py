"""Shared scenario definitions for IMO Test 8."""

from copy import deepcopy

WALKABLE = "POLYGON ((0 0, 10 0, 10 4, 20 4, 20 0, 30 0, 30 10, 20 10, 20 6, 10 6, 10 10, 0 10, 0 0))"

EXIT_RIGHT = {
    "jps-exits_0": {
        "type": "polygon",
        "coordinates": [[28, 0], [30, 0], [30, 10], [28, 10], [28, 0]],
        "enable_throughput_throttling": False,
        "max_throughput": 0,
    }
}

EXIT_BOTH = {
    **EXIT_RIGHT,
    "jps-exits_1": {
        "type": "polygon",
        "coordinates": [[0, 0], [2, 0], [2, 10], [0, 10], [0, 0]],
        "enable_throughput_throttling": False,
        "max_throughput": 0,
    },
}

DIST_LEFT_ONLY = {
    "jps-distributions_0": {
        "type": "polygon",
        "coordinates": [[0, 0], [8, 0], [8, 10], [0, 10], [0, 0]],
        "parameters": {
            "number": 20,
            "radius": 0.15,
            "v0": 1.2,
            "use_flow_spawning": False,
            "distribution_mode": "by_number",
            "radius_distribution": "constant",
            "v0_distribution": "constant",
        },
    }
}

DIST_COUNTERFLOW = {
    "jps-distributions_0": {
        "type": "polygon",
        "coordinates": [[0, 0], [8, 0], [8, 10], [0, 10], [0, 0]],
        "parameters": {
            "number": 20,
            "radius": 0.15,
            "v0": 1.2,
            "use_flow_spawning": False,
            "distribution_mode": "by_number",
            "radius_distribution": "constant",
            "v0_distribution": "constant",
        },
        "journey_weights": [{"journey_id": "journey_0", "weight": 100}],
    },
    "jps-distributions_1": {
        "type": "polygon",
        "coordinates": [[22, 0], [30, 0], [30, 10], [22, 10], [22, 0]],
        "parameters": {
            "number": 20,
            "radius": 0.15,
            "v0": 1.2,
            "use_flow_spawning": False,
            "distribution_mode": "by_number",
            "radius_distribution": "constant",
            "v0_distribution": "constant",
        },
        "journey_weights": [{"journey_id": "journey_1", "weight": 100}],
    },
}

JOURNEYS = [
    {
        "id": "journey_0",
        "name": "journey_0",
        "color": "#888888",
        "sequence": ["jps-exits_0"],
    },
    {
        "id": "journey_1",
        "name": "journey_1",
        "color": "#888888",
        "sequence": ["jps-exits_1"],
    },
]


def build_scenario(counterflow=False):
    return {
        "walkable_area_wkt": WALKABLE,
        "exits": deepcopy(EXIT_BOTH if counterflow else EXIT_RIGHT),
        "distributions": deepcopy(DIST_COUNTERFLOW if counterflow else DIST_LEFT_ONLY),
        "max_simulation_time": 300.0,
        **({"journeys_v2": deepcopy(JOURNEYS)} if counterflow else {}),
    }
