"""IMO MSC.1/Circ.1533 Test 7 — Assignment of population demographics."""

from __future__ import annotations

import jupedsim as jps
import numpy as np
from shapely.geometry import box

WALKING_SPEED_MIN = 0.97
WALKING_SPEED_MAX = 1.62
NUMBER_OF_AGENTS = 50
SEED = 42


def build_scenario(
    seed=SEED,
    number_of_agents=NUMBER_OF_AGENTS,
    walking_speed_min=WALKING_SPEED_MIN,
    walking_speed_max=WALKING_SPEED_MAX,
):
    """Construct the IMO 7 simulation and assign demographic speeds."""

    rng = np.random.default_rng(seed)

    speeds = rng.uniform(
        walking_speed_min,
        walking_speed_max,
        number_of_agents,
    )

    geometry = box(0, 0, 40, 10)
    exit_polygon = box(38, 0.2, 39.8, 9.8)
    starting_region = box(0.3, 0.3, 3.7, 9.7)

    simulation = jps.Simulation(
        model=jps.CollisionFreeSpeedModel(),
        geometry=geometry,
        dt=0.05,
    )

    exit_id = simulation.add_exit_stage(
        list(exit_polygon.exterior.coords[:-1])
    )

    journey_id = simulation.add_journey(
        jps.JourneyDescription([exit_id])
    )

    positions = jps.distributions.distribute_by_number(
        polygon=starting_region,
        number_of_agents=number_of_agents,
        distance_to_agents=0.35,
        distance_to_polygon=0.15,
        seed=seed,
    )

    for position, speed in zip(positions, speeds):
        simulation.add_agent(
            jps.CollisionFreeSpeedModelAgentParameters(
                journey_id=journey_id,
                stage_id=exit_id,
                position=position,
                desired_speed=float(speed),
                radius=0.15,
            )
        )

    return simulation, geometry, exit_polygon, starting_region