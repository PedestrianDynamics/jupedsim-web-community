"""Shared scenario definition: Exit flow rate."""

from copy import deepcopy

WALKABLE = "POLYGON ((0 0, 8 0, 8 5, 0 5, 0 0))"

EXIT = {
        "jps-exits_0": {
            "type": "polygon",
            "coordinates": [[7, 2], [8, 2], [8, 3], [7, 3], [7, 2]],
            "enable_throughput_throttling": False,
            "max_throughput": 0,
        }
    }

DIST = {
        "jps-distributions_0": {
            "type": "polygon",
            "coordinates": [[0, 0], [6, 0], [6, 5], [0, 5], [0, 0]],
            "parameters": {
                "number": 100,
                "radius": 0.15,
                "v0": 1.2,
                "use_flow_spawning": False,
                "distribution_mode": "by_number",
                "radius_distribution": "constant",
                "v0_distribution": "constant",
            },
        }
    }


def build_scenario():
    return {
        "walkable_area_wkt": WALKABLE,
        "exits": deepcopy(EXIT),
        "distributions": deepcopy(DIST),
    }
