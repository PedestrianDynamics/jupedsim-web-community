"""Shared scenario functions for IMO verification."""

import jupedsim as jps
import numpy as np
from shapely.geometry import box


def build_imo11_staircase(seed=42):
    """Build IMO Test 11: room, corridor, and upward staircase.

    The staircase is approximated by a reduced-speed zone.
    Walking speeds are uniformly sampled from the IMO Table 3.4
    range for males aged 30–50.
    """

    # Geometry:
    # Room:       8 x 6 m
    # Corridor:   2 x 12 m
    # Staircase:  2 x 4 m (assumed length)

    room = box(0, 0, 8, 6)
    corridor = box(3, 6, 5, 18)
    staircase = box(3, 18, 5, 22)

    from shapely.ops import unary_union

    geometry = unary_union([room, corridor, staircase])

    simulation = jps.Simulation(
        model=jps.CollisionFreeSpeedModel(),
        geometry=geometry,
        dt=0.05,
    )

    # Exit at the upper end of the staircase.
    exit_polygon = box(3.2, 21.7, 4.8, 21.95)

    exit_id = simulation.add_exit_stage(list(exit_polygon.exterior.coords[:-1]))

    journey_id = simulation.add_journey(jps.JourneyDescription([exit_id]))

    # Generate 150 initial positions in the room.
    positions = jps.distributions.distribute_by_number(
        polygon=box(0.3, 0.3, 7.7, 5.7),
        number_of_agents=150,
        distance_to_agents=0.35,
        distance_to_polygon=0.15,
        seed=seed,
    )

    rng = np.random.default_rng(seed)

    # IMO Table 3.4: males aged 30–50.
    walking_speeds = rng.uniform(0.97, 1.62, size=150)

    for position, speed in zip(positions, walking_speeds):
        simulation.add_agent(
            jps.CollisionFreeSpeedModelAgentParameters(
                journey_id=journey_id,
                stage_id=exit_id,
                position=position,
                desired_speed=float(speed),
                radius=0.15,
            )
        )

    return simulation


def run_imo11_staircase(simulation, dt=0.05, max_time=300.0):
    """Run IMO 11 with reduced walking speed on the staircase.

    Returns
    -------
    trajectories : pandas.DataFrame
        Agent positions at each recorded timestep.
    evacuation_time : float
        Time elapsed when the simulation stops.
    """
    import pandas as pd

    # Preserve each agent's original desired speed.
    original_speeds = {
        agent.id: agent.model.desired_speed for agent in simulation.agents()
    }

    records = []
    steps = int(max_time / dt)

    for step in range(steps):
        time = step * dt

        for agent in simulation.agents():
            x, y = agent.position

            # Staircase occupies y = 18..22 m.
            factor = 0.5 if 18.0 <= y <= 22.0 else 1.0

            agent.model.desired_speed = original_speeds[agent.id] * factor

            records.append(
                {
                    "time": time,
                    "id": agent.id,
                    "x": x,
                    "y": y,
                }
            )

        if simulation.agent_count() == 0:
            break

        simulation.iterate()

    return pd.DataFrame(records), simulation.elapsed_time()


def check_imo11_congestion_and_flow(trajectories, vv_row=None):

    # Measurement regions (all 2 m wide).
    regions = {
        "room_exit": (3.0, 5.0, 5.5, 7.5),
        "corridor": (3.0, 5.0, 10.0, 12.0),
        "stair_base": (3.0, 5.0, 17.0, 19.0),
    }

    # Mean density over the congested phase (10-50 s), frames with no
    # agent in the region included. A single-frame peak in a 4 m² region
    # moves in steps of 0.25 persons/m² and is too noisy to compare.
    all_frames = np.sort(trajectories["time"].unique())
    congested = all_frames[(all_frames >= 10.0) & (all_frames < 50.0)]
    mean_densities = {}

    for name, (x0, x1, y0, y1) in regions.items():
        inside = trajectories[
            (trajectories["x"] >= x0)
            & (trajectories["x"] < x1)
            & (trajectories["y"] >= y0)
            & (trajectories["y"] < y1)
        ]

        counts = inside.groupby("time").size().reindex(congested, fill_value=0)
        mean_densities[name] = counts.mean() / ((x1 - x0) * (y1 - y0))
    # Examine how density evolves in each measurement region.
    print("\nDensity over time (10-second intervals):")

    for name, (x0, x1, y0, y1) in regions.items():
        inside = trajectories[
            (trajectories["x"] >= x0)
            & (trajectories["x"] < x1)
            & (trajectories["y"] >= y0)
            & (trajectories["y"] < y1)
        ].copy()

        area = (x1 - x0) * (y1 - y0)

        # Average density over all recorded frames in each interval,
        # including frames with zero pedestrians in the region.
        frame_counts = inside.groupby("time").size()
        all_times = np.sort(trajectories["time"].unique())
        density = frame_counts.reindex(all_times, fill_value=0) / area

        for start in range(0, 80, 10):
            mask = (all_times >= start) & (all_times < start + 10)

            if mask.any():
                mean_density = density.iloc[mask].mean()
                print(
                    f"  {name:12s} | {start:2d}–{start + 10:2d} s"
                    f" | {mean_density:.2f} persons/m²"
                )
    # Calculate actual walking speeds from trajectories.
    trajectories = trajectories.sort_values(["id", "time"]).copy()

    trajectories["dx"] = trajectories.groupby("id")["x"].diff()
    trajectories["dy"] = trajectories.groupby("id")["y"].diff()
    trajectories["dt"] = trajectories.groupby("id")["time"].diff()

    trajectories["speed"] = (
        np.sqrt(trajectories["dx"] ** 2 + trajectories["dy"] ** 2) / trajectories["dt"]
    )

    # Compare speeds during the main evacuation period.
    active = trajectories[(trajectories["time"] >= 20) & (trajectories["time"] < 50)]

    print("\nMean walking speeds (20–50 s):")

    for name, (x0, x1, y0, y1) in regions.items():
        inside = active[
            (active["x"] >= x0)
            & (active["x"] < x1)
            & (active["y"] >= y0)
            & (active["y"] < y1)
        ]

        mean_speed = inside["speed"].mean()

        print(f"  {name:12s}: {mean_speed:.3f} m/s")
    # Measure congestion immediately upstream of the staircase.
    # Staircase begins at y = 18 m.
    upstream = active[
        (active["x"] >= 3.0)
        & (active["x"] < 5.0)
        & (active["y"] >= 16.0)
        & (active["y"] < 18.0)
    ]

    upstream_speed = upstream["speed"].mean()

    print("\nStaircase approach (before speed reduction):")
    print(f"  Mean speed: {upstream_speed:.3f} m/s")

    # Compare against the corridor.
    corridor = active[
        (active["x"] >= 3.0)
        & (active["x"] < 5.0)
        & (active["y"] >= 10.0)
        & (active["y"] < 12.0)
    ]

    corridor_speed = corridor["speed"].mean()

    print(f"  Corridor mean speed: {corridor_speed:.3f} m/s")
    print(f"  Speed ratio: {upstream_speed / corridor_speed:.3f}")
    # Congestion should cause pedestrians to slow down
    # at the room exit and immediately before the staircase.

    room_exit = active[
        (active["x"] >= 3.0)
        & (active["x"] < 5.0)
        & (active["y"] >= 5.5)
        & (active["y"] < 7.5)
    ]

    room_exit_speed = room_exit["speed"].mean()

    assert np.isfinite(room_exit_speed)
    assert np.isfinite(upstream_speed)
    assert np.isfinite(corridor_speed)

    assert corridor_speed > 0

    # Project-defined congestion criterion:
    # At least 15% reduction relative to corridor speed.
    assert room_exit_speed < 0.85 * corridor_speed, (
        "No significant slowdown detected at the room exit"
    )

    assert upstream_speed < 0.85 * corridor_speed, (
        "No significant slowdown detected before the staircase"
    )
    # Count crossings of the corridor midpoint (y = 12 m).
    crossings = []

    for _, agent_data in trajectories.groupby("id"):
        agent_data = agent_data.sort_values("time")

        previous_y = agent_data["y"].shift(1)
        crossed = (previous_y < 12.0) & (agent_data["y"] >= 12.0)

        crossings.extend(agent_data.loc[crossed, "time"].tolist())

    crossings = np.asarray(crossings)

    # Measure flow in consecutive 10-second intervals.
    bins = np.arange(0, 301, 10)
    counts, _ = np.histogram(crossings, bins=bins)
    flow_rates = counts / 10.0
    print("\nCorridor flow by 10-second interval:")
    for start, rate in zip(bins[:-1], flow_rates):
        if rate > 0:
            print(f"  {start:3.0f}–{start + 10:3.0f} s: {rate:.2f} persons/s")

    print("\nIMO 11 measurements:")
    for name, density in mean_densities.items():
        print(f"  {name}: {density:.3f} persons/m²")

    print(f"  Total corridor crossings: {len(crossings)}")
    print(f"  Maximum 10-second flow: {flow_rates.max():.2f} persons/s")

    # All 150 agents should cross the corridor midpoint.
    assert len(crossings) == 150
    # Congestion should develop at the room exit and staircase base.
    assert mean_densities["room_exit"] > mean_densities["corridor"]
    assert mean_densities["stair_base"] > mean_densities["corridor"]
    # Check approximately steady corridor flow during the
    # established flow phase (10–60 seconds).
    steady_flow = flow_rates[1:6]

    mean_flow = np.mean(steady_flow)
    std_flow = np.std(steady_flow)

    coefficient_of_variation = std_flow / mean_flow

    print(f"  Mean steady flow: {mean_flow:.2f} persons/s")
    print(f"  Flow coefficient of variation: {coefficient_of_variation:.3f}")

    if vv_row is not None:
        vv_row.set(
            quantity="mean_density_room_exit_corridor_stair_base",
            unit="persons/m²",
            measured=[
                mean_densities["room_exit"],
                mean_densities["corridor"],
                mean_densities["stair_base"],
            ],
            n=150,
            seed=42,
            model="CollisionFreeSpeedModel",
            rule=(
                "comparison: room-exit and stair-base mean density (10-50 s) > "
                "corridor mean density; speed at room exit and before the "
                "stair < 0.85 x corridor speed; bound: corridor flow CV "
                "(10-60 s) < 0.15"
            ),
        )

    assert mean_flow > 0
    assert coefficient_of_variation < 0.15, (
        f"Corridor flow is not sufficiently steady: CV = {coefficient_of_variation:.3f}"
    )
    return {
        "mean_densities": mean_densities,
        "room_exit_speed": room_exit_speed,
        "upstream_speed": upstream_speed,
        "corridor_speed": corridor_speed,
        "flow_rates": flow_rates,
        "bins": bins,
        "flow_cv": coefficient_of_variation,
    }
