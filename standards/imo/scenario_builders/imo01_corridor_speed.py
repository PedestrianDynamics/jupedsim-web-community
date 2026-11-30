"""Shared scenario definition: Walking speed in a corridor."""

from copy import deepcopy

WALKABLE = "POLYGON ((0 0, 40 0, 40 2, 0 2, 0 0))"

EXIT = {
        "jps-exits_0": {
            "type": "polygon",
            "coordinates": [[38, 0], [40, 0], [40, 2], [38, 2], [38, 0]],
            "enable_throughput_throttling": False,
            "max_throughput": 0,
        }
    }

DIST = {
        "jps-distributions_0": {
            "type": "polygon",
            "coordinates": [[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]],
            "parameters": {
                "number": 1,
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
