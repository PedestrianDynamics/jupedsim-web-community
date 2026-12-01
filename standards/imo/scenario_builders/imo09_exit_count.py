"""Shared scenario definitions for IMO Test 9."""

from copy import deepcopy

WALKABLE = "POLYGON ((0 0, 30 0, 30 20, 0 20, 0 0))"

EXITS_4 = {
    "jps-exits_0": {
        "type": "polygon",
        "coordinates": [[29, 0], [30, 0], [30, 1], [29, 1], [29, 0]],
        "enable_throughput_throttling": False,
        "max_throughput": 0,
    },
    "jps-exits_1": {
        "type": "polygon",
        "coordinates": [[29, 5], [30, 5], [30, 6], [29, 6], [29, 5]],
        "enable_throughput_throttling": False,
        "max_throughput": 0,
    },
    "jps-exits_2": {
        "type": "polygon",
        "coordinates": [[29, 14], [30, 14], [30, 15], [29, 15], [29, 14]],
        "enable_throughput_throttling": False,
        "max_throughput": 0,
    },
    "jps-exits_3": {
        "type": "polygon",
        "coordinates": [[29, 19], [30, 19], [30, 20], [29, 20], [29, 19]],
        "enable_throughput_throttling": False,
        "max_throughput": 0,
    },
}

EXITS_2 = {"jps-exits_0": EXITS_4["jps-exits_0"], "jps-exits_1": EXITS_4["jps-exits_3"]}


def make_distributions_and_journeys(exits):
    exit_keys = list(exits)
    number_per_exit = 200 // len(exit_keys)
    distributions = {}
    journeys = []
    for index, exit_key in enumerate(exit_keys):
        distribution_key = f"jps-distributions_{index}"
        journey_id = f"journey_{index}"
        y_low = index * (20 // len(exit_keys))
        y_high = (index + 1) * (20 // len(exit_keys))
        distributions[distribution_key] = {
            "type": "polygon",
            "coordinates": [
                [0, y_low],
                [25, y_low],
                [25, y_high],
                [0, y_high],
                [0, y_low],
            ],
            "parameters": {
                "number": number_per_exit,
                "radius": 0.15,
                "v0": 1.2,
                "use_flow_spawning": False,
                "distribution_mode": "by_number",
                "radius_distribution": "constant",
                "v0_distribution": "constant",
            },
            "journey_weights": [{"journey_id": journey_id, "weight": 100}],
        }
        journeys.append(
            {
                "id": journey_id,
                "name": journey_id,
                "color": "#888888",
                "sequence": [exit_key],
            }
        )
    return (distributions, journeys)


def build_scenario(exit_count):
    """Build the four-exit or two-exit configuration."""
    if exit_count not in (2, 4):
        raise ValueError("Expected two or four exits")

    exits = deepcopy(EXITS_4 if exit_count == 4 else EXITS_2)
    distributions, journeys = make_distributions_and_journeys(exits)

    return {
        "walkable_area_wkt": WALKABLE,
        "exits": exits,
        "distributions": distributions,
        "journeys_v2": journeys,
        "max_simulation_time": 600.0,
    }
