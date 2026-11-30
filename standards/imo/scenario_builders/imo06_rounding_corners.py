"""Shared scenario definition: Rounding corners."""

from copy import deepcopy

WALKABLE = "POLYGON ((0 0, 10 0, 10 -2, 12 -2, 12 10, 10 10, 10 2, 0 2, 0 0))"

EXIT = {
        "jps-exits_0": {
            "type": "polygon",
            "coordinates": [[10, 8], [12, 8], [12, 10], [10, 10], [10, 8]],
            "enable_throughput_throttling": False,
            "max_throughput": 0,
        }
    }

DIST = {
        "jps-distributions_0": {
            "type": "polygon",
            "coordinates": [[0, 0], [4, 0], [4, 2], [0, 2], [0, 0]],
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


def build_scenario():
    return {
        "walkable_area_wkt": WALKABLE,
        "exits": deepcopy(EXIT),
        "distributions": deepcopy(DIST),
    }
