import itertools

"""Shared scenario functions for IMO verification."""

import jupedsim as jps
import numpy as np
from shapely.geometry import box


def build_imo12_corridor(density, seed=42):
    """Build an unobstructed corridor for IMO Test 12."""

    length = 30.0
    width = 2.0
    radius = 0.15

    geometry = box(0, 0, length, width)

    simulation = jps.Simulation(
        model=jps.CollisionFreeSpeedModel(),
        geometry=geometry,
        dt=0.05,
    )

    exit_polygon = box(
        length - 0.3,
        0.2,
        length - 0.05,
        width - 0.2,
    )

    exit_id = simulation.add_exit_stage(list(exit_polygon.exterior.coords[:-1]))

    journey_id = simulation.add_journey(jps.JourneyDescription([exit_id]))

    number_of_agents = int(density * length * width)

    # 0.31 m (just above two radii) lets the densest start be placed.
    positions = jps.distributions.distribute_by_number(
        polygon=box(0.3, 0.3, length - 0.5, width - 0.3),
        number_of_agents=number_of_agents,
        distance_to_agents=0.31,
        distance_to_polygon=0.15,
        seed=seed,
    )

    for position in positions:
        simulation.add_agent(
            jps.CollisionFreeSpeedModelAgentParameters(
                journey_id=journey_id,
                stage_id=exit_id,
                position=position,
                desired_speed=1.2,
                radius=radius,
            )
        )

    return simulation


def run_imo12_corridor(simulation, dt=0.05, max_time=120.0):
    """Run IMO 12 and record pedestrian trajectories."""
    import pandas as pd

    records = []
    steps = int(max_time / dt)

    for step in range(steps):
        time = step * dt

        if simulation.agent_count() == 0:
            break

        for agent in simulation.agents():
            x, y = agent.position

            records.append(
                {
                    "time": time,
                    "id": agent.id,
                    "x": x,
                    "y": y,
                }
            )

        simulation.iterate()

    return pd.DataFrame(records)


def measure_imo12_flow_density(trajectories, interval=5.0):
    """Measure local density and pedestrian flow over time."""

    # Density measurement region: x = 13..17 m.
    measurement_area = 4.0 * 2.0

    # Calculate density at every recorded timestep.
    inside = trajectories[(trajectories["x"] >= 13.0) & (trajectories["x"] < 17.0)]

    counts = inside.groupby("time").size()

    all_times = np.sort(trajectories["time"].unique())

    density = counts.reindex(all_times, fill_value=0) / measurement_area

    # Detect crossings of x = 15 m.
    trajectories = trajectories.sort_values(["id", "time"]).copy()

    previous_x = trajectories.groupby("id")["x"].shift(1)

    crossed = (previous_x < 15.0) & (trajectories["x"] >= 15.0)

    crossing_times = trajectories.loc[crossed, "time"].to_numpy()

    # Aggregate measurements into time intervals.
    bins = np.arange(
        0,
        trajectories["time"].max() + interval,
        interval,
    )

    results = []

    for start, end in itertools.pairwise(bins):
        mask = (all_times >= start) & (all_times < end)

        if not mask.any():
            continue

        mean_density = density.iloc[mask].mean()

        crossings = np.count_nonzero((crossing_times >= start) & (crossing_times < end))

        flow = crossings / interval

        results.append(
            {
                "time_start": start,
                "time_end": end,
                "density": mean_density,
                "flow": flow,
            }
        )

    return results
