"""IMO MSC.1/Circ.1533 verification and validation tests.

This module provides one ordered view of IMO Tests 1 through 11. The existing
implementations are copied here under IMO-numbered class names so this file is
self-contained.

The original ``test_imo_*.py`` files are intentionally retained. The generic
behavior/property checks follow the numbered IMO cases at the end of this
module because they are useful across all IMO-inspired scenarios but do not
correspond to an individual IMO test number.
"""

import json
import pathlib
import sys
import tempfile
from typing import ClassVar

import numpy as np
import pytest
from jupedsim_scenarios import load_scenario, run_scenario
from vv_helpers import (
    DEFAULT_SEED,
    FLOW_CAP_TOLERANCE,
    HAS_VV_DEPS,
    MAX_SPECIFIC_FLOW,
    agents_outside_polygon,
    agents_within_bounds,
    run_vv_scenario,
    specific_exit_flow,
    with_flow_limiter,
)

STANDARDS_DIR = pathlib.Path(__file__).resolve().parents[2] / "standards"
if str(STANDARDS_DIR / "rimea") not in sys.path:
    sys.path.insert(0, str(STANDARDS_DIR / "rimea"))
if str(STANDARDS_DIR) not in sys.path:
    sys.path.insert(0, str(STANDARDS_DIR))

from imo.scenario_builders import (
    imo01_corridor_speed,
    imo04_exit_flow,
    imo05_response_time,
    imo06_rounding_corners,
    imo08_counterflow,
    imo09_exit_count,
    imo10_route_allocation,
)
from imo.scenario_builders.imo07_demographics import build_scenario
from imo.scenario_builders.imo11_staircase import (
    build_imo11_staircase,
    check_imo11_congestion_and_flow,
    run_imo11_staircase,
)
from imo.scenario_builders.imo12_flow_density import (
    build_imo12_corridor,
    measure_imo12_flow_density,
    run_imo12_corridor,
)
from imo.scenario_builders.imo_stair_speed import run_stair_scenario

pytestmark = [
    pytest.mark.vv,
    pytest.mark.skipif(
        not HAS_VV_DEPS, reason="V&V runtime dependencies not installed"
    ),
]


# ---------------------------------------------------------------------------
# IMO 1 - Walking speed in a corridor
# ---------------------------------------------------------------------------


class TestIMO01WalkingSpeedCorridor:
    """Single agent traverses a straight corridor at its assigned speed."""

    WALKABLE = imo01_corridor_speed.WALKABLE
    EXIT: ClassVar[dict] = imo01_corridor_speed.EXIT
    DIST: ClassVar[dict] = imo01_corridor_speed.DIST

    def test_evacuation_time(self, vv_row):
        metrics, _ = run_vv_scenario(
            walkable_area_wkt=self.WALKABLE,
            exits=self.EXIT,
            distributions=self.DIST,
            max_simulation_time=120.0,
        )
        assert metrics["agents_remaining"] == 0, "Agent did not evacuate"
        expected_time = 38.0 / 1.2
        tolerance = 0.20
        evacuation_time = metrics["evacuation_time"]
        vv_row.set(
            quantity="evacuation_time",
            unit="s",
            lower=expected_time * (1 - tolerance),
            upper=expected_time * (1 + tolerance),
            measured=evacuation_time,
            n=metrics["total_agents"],
            seed=42,
            model="CollisionFreeSpeedModel",
            rule=(
                "bound: agents_remaining = 0; 38/1.2 * (1 - 0.20) <= measured "
                "<= 38/1.2 * (1 + 0.20)"
            ),
        )
        assert (
            expected_time * (1 - tolerance)
            <= evacuation_time
            <= expected_time * (1 + tolerance)
        ), (
            f"Evacuation time {evacuation_time:.2f}s outside "
            f"{expected_time:.1f}s +/- {tolerance * 100}%"
        )

    def test_agent_stays_in_corridor(self, vv_row):
        metrics, trajectory = run_vv_scenario(
            walkable_area_wkt=self.WALKABLE,
            exits=self.EXIT,
            distributions=self.DIST,
            max_simulation_time=120.0,
        )
        violations = agents_outside_polygon(
            trajectory,
            self.WALKABLE,
            radius=self.DIST["jps-distributions_0"]["parameters"]["radius"],
        )
        vv_row.set(
            quantity="out_of_bounds_samples",
            unit="count",
            lower=0,
            upper=0,
            measured=len(violations),
            n=metrics["total_agents"],
            seed=42,
            model="CollisionFreeSpeedModel",
            rule="bound: 0 <= measured <= 0 (samples outside the walkable area)",
        )
        assert not violations, "Agent left corridor:\n" + "\n".join(violations[:5])


# ---------------------------------------------------------------------------
# IMO 2 - Walking speed up stairs
# ---------------------------------------------------------------------------


class TestIMO02WalkingSpeedUpstairs:
    """IMO Test 2: Maintaining the specified walking speed up stairs.

    IMO MSC.1/Circ.1533 Annex 3: one person on a stair 2 m wide and 10 m
    long along the incline, walking at 1 m/s, covers the distance in 10 s.
    The stair is a flat speed-factor zone (0.5), so the desired speed is
    set to 1 / 0.5 to give 1 m/s on the stair. Direction is not modelled.
    """

    STAIR_SPEED_FACTOR = 0.5

    def test_travel_time(self, vv_row):
        """1 m/s on the 10 m stair gives about 10 s."""
        result = run_stair_scenario(self.STAIR_SPEED_FACTOR)
        evac = result["evacuation_time"]
        total_agents = result["total_agents"]

        vv_row.set(
            quantity="stair_travel_time",
            unit="s",
            lower=9.5,
            upper=10.5,
            measured=evac,
            n=total_agents,
            seed=42,
            model="CollisionFreeSpeedModel",
            rule="bound: 9.5 <= measured <= 10.5",
        )
        # ~10 m at v0 * speed_factor = 1 m/s -> ~10 s.
        assert 9.5 <= evac <= 10.5, (
            f"Stair travel time {evac:.2f}s outside expected range [9.5, 10.5]"
        )


# ---------------------------------------------------------------------------
# IMO 3 - Walking speed down stairs
# ---------------------------------------------------------------------------


class TestIMO03WalkingSpeedDownstairs:
    """IMO Test 3: Maintaining the specified walking speed down stairs.

    IMO MSC.1/Circ.1533 Annex 3: one person on a stair 2 m wide and 10 m
    long along the incline, walking at 1 m/s, covers the distance in 10 s.
    The stair is a flat speed-factor zone (0.75), so the desired speed is
    set to 1 / 0.75 to give 1 m/s on the stair. Direction is not modelled.
    """

    STAIR_SPEED_FACTOR = 0.75

    def test_travel_time(self, vv_row):
        """1 m/s on the 10 m stair gives about 10 s."""
        result = run_stair_scenario(self.STAIR_SPEED_FACTOR)
        evac = result["evacuation_time"]
        total_agents = result["total_agents"]

        vv_row.set(
            quantity="stair_travel_time",
            unit="s",
            lower=9.5,
            upper=10.5,
            measured=evac,
            n=total_agents,
            seed=42,
            model="CollisionFreeSpeedModel",
            rule="bound: 9.5 <= measured <= 10.5",
        )
        # ~10 m at v0 * speed_factor = 1 m/s -> ~10 s.
        assert 9.5 <= evac <= 10.5, (
            f"Stair travel time {evac:.2f}s outside expected range [9.5, 10.5]"
        )


# ---------------------------------------------------------------------------
# IMO 4 - Exit flow rate
# ---------------------------------------------------------------------------


class TestIMO04ExitFlowRate:
    """One hundred agents evacuate through a 1 m exit.

    IMO: the exit flow must not exceed 1.33 p/s. The run enables the exit
    throughput limiter at that value; the unthrottled flow is reported only.
    The exit is a 1 x 1 m absorbing square inside the room, not a wall opening.
    """

    WALKABLE = imo04_exit_flow.WALKABLE
    EXIT: ClassVar[dict] = imo04_exit_flow.EXIT
    DIST: ClassVar[dict] = imo04_exit_flow.DIST

    def test_all_evacuate(self, vv_row):
        metrics, _ = run_vv_scenario(
            walkable_area_wkt=self.WALKABLE,
            exits=self.EXIT,
            distributions=self.DIST,
            max_simulation_time=300.0,
        )
        vv_row.set(
            quantity="agents_remaining",
            unit="count",
            lower=0,
            upper=0,
            measured=metrics["agents_remaining"],
            n=metrics["total_agents"],
            seed=42,
            model="CollisionFreeSpeedModel",
            rule="bound: total_agents = 100; 0 <= measured <= 0",
        )
        assert metrics["total_agents"] == 100
        assert metrics["agents_remaining"] == 0

    def _flow(self, limiter_on):
        metrics, trajectory = run_vv_scenario(
            walkable_area_wkt=self.WALKABLE,
            exits=with_flow_limiter(self.EXIT, limiter_on, MAX_SPECIFIC_FLOW),
            distributions=self.DIST,
            max_simulation_time=300.0,
        )
        assert metrics["agents_remaining"] == 0, "not all agents evacuated"
        return specific_exit_flow(trajectory.data, trajectory.frame_rate)

    def test_flow_within_cap_with_limiter(self, vv_row):
        """Flow must not exceed 1.33 p/s with the exit limiter enabled."""
        flow = self._flow(limiter_on=True)
        cap = MAX_SPECIFIC_FLOW * (1 + FLOW_CAP_TOLERANCE)
        vv_row.set(
            quantity="specific_exit_flow_limiter_on",
            unit="p/m/s",
            upper=cap,
            measured=flow,
            n=100,
            seed=42,
            model="CollisionFreeSpeedModel",
            rule=(
                f"bound: measured <= {MAX_SPECIFIC_FLOW} * (1 + "
                f"{FLOW_CAP_TOLERANCE}); exit limiter on, 1 m exit"
            ),
        )
        assert flow <= cap, (
            f"Flow {flow:.3f} p/s exceeds the {MAX_SPECIFIC_FLOW} p/s cap "
            f"(+{FLOW_CAP_TOLERANCE:.0%} tolerance)"
        )

    def test_emergent_flow_without_limiter_is_reported(self, vv_row):
        """Information only: the emergent flow is printed, not asserted."""
        flow = self._flow(limiter_on=False)
        vv_row.set(
            quantity="specific_exit_flow_limiter_off",
            unit="p/m/s",
            measured=flow,
            n=100,
            seed=42,
            model="CollisionFreeSpeedModel",
            rule="information only: emergent flow, not asserted",
        )
        print(f"IMO 4 emergent flow, limiter off: {flow:.2f} p/s")


# ---------------------------------------------------------------------------
# IMO 5 - Response time
# ---------------------------------------------------------------------------


class TestIMO05ResponseTime:
    """IMO Test 5: Agents respect assigned pre-movement response times.

    Geometry: 8m x 5m room, 1m exit.
    Agents: 10 persons, pre-movement U[10, 100] seconds.
    """

    WALKABLE = imo05_response_time.WALKABLE
    EXIT = imo05_response_time.EXIT
    DIST = imo05_response_time.DIST
    JOURNEYS_V2 = imo05_response_time.JOURNEYS_V2

    def test_premovement_respected(self, vv_row):
        _, raw = imo05_response_time.build_scenario()

        with tempfile.TemporaryDirectory() as tmpdir:
            scenario_dir = pathlib.Path(tmpdir)
            (scenario_dir / "config.json").write_text(json.dumps(raw), encoding="utf-8")
            (scenario_dir / "geometry.wkt").write_text(self.WALKABLE, encoding="utf-8")

            scenario = load_scenario(str(scenario_dir))
            result = run_scenario(scenario, seed=42)
            frame_rate = result.frame_rate
            df = result.trajectory_dataframe().sort_values(["id", "frame"]).copy()
            result.cleanup()

        expected_times = np.random.default_rng(12345).uniform(10.0, 100.0, 10)
        agent_ids = sorted(df["id"].unique())
        assert len(agent_ids) == 10, f"Expected 10 agents, got {len(agent_ids)}"

        movement_start = {}
        for agent_id in agent_ids:
            agent_df = df[df["id"] == agent_id].copy()
            start_x = float(agent_df.iloc[0]["x"])
            start_y = float(agent_df.iloc[0]["y"])
            displacement = np.hypot(agent_df["x"] - start_x, agent_df["y"] - start_y)
            moved = agent_df[displacement > 0.05]
            assert not moved.empty, f"Agent {agent_id} never started moving"
            movement_start[agent_id] = float(moved.iloc[0]["frame"]) / frame_rate

        observed = np.array([movement_start[agent_id] for agent_id in agent_ids])
        vv_row.set(
            quantity="movement_start_time",
            unit="s",
            lower=9.9,
            upper=101.0,
            measured=observed.tolist(),
            n=len(agent_ids),
            seed=42,
            premovement_seed=12345,
            model="CollisionFreeSpeedModel",
            rule=(
                "bound: 9.9 <= measured <= 101.0; comparison: per-agent measured "
                "vs that agent's premovement sample (premovement_seed), "
                "max abs delta <= 0.5 s"
            ),
        )
        assert np.all(observed >= 9.9), f"Observed movement before 10s: {observed}"
        assert np.all(observed <= 101.0), (
            f"Observed movement after expected window: {observed}"
        )

        # ScenarioResult does not expose the per-agent assignment. The runner
        # adds agents in spawn order (ids ascend with the spawn index) and
        # gives spawn index i the i-th draw of the uniform premovement
        # sample, so the i-th smallest agent id owns expected_times[i].
        deltas = np.abs(observed - expected_times)
        assert np.all(deltas <= 0.5), (
            "Observed movement start times do not match each agent's own "
            f"premovement delay. Expected={expected_times}, observed={observed}, "
            f"deltas={deltas}"
        )


# ---------------------------------------------------------------------------
# IMO 6 - Rounding corners
# ---------------------------------------------------------------------------


class TestIMO06RoundingCorners:
    """Twenty agents navigate a 90-degree corner."""

    WALKABLE = imo06_rounding_corners.WALKABLE
    EXIT: ClassVar[dict] = imo06_rounding_corners.EXIT
    DIST: ClassVar[dict] = imo06_rounding_corners.DIST

    def test_all_evacuate(self, vv_row):
        metrics, _ = run_vv_scenario(
            walkable_area_wkt=self.WALKABLE,
            exits=self.EXIT,
            distributions=self.DIST,
            max_simulation_time=120.0,
        )
        vv_row.set(
            quantity="agents_remaining",
            unit="count",
            lower=0,
            upper=0,
            measured=metrics["agents_remaining"],
            n=metrics["total_agents"],
            seed=42,
            model="CollisionFreeSpeedModel",
            rule="bound: 0 <= measured <= 0",
        )
        assert metrics["agents_remaining"] == 0, (
            f"{metrics['agents_remaining']} agents stuck at corner"
        )

    def test_agents_stay_in_geometry(self, vv_row):
        metrics, trajectory = run_vv_scenario(
            walkable_area_wkt=self.WALKABLE,
            exits=self.EXIT,
            distributions=self.DIST,
            max_simulation_time=120.0,
        )
        violations = agents_outside_polygon(
            trajectory,
            self.WALKABLE,
            radius=self.DIST["jps-distributions_0"]["parameters"]["radius"],
        )
        vv_row.set(
            quantity="out_of_bounds_samples",
            unit="count",
            lower=0,
            upper=0,
            measured=len(violations),
            n=metrics["total_agents"],
            seed=42,
            model="CollisionFreeSpeedModel",
            rule="bound: 0 <= measured <= 0 (samples outside the walkable area)",
        )
        assert not violations, "Agents left L-corridor:\n" + "\n".join(violations[:10])


# ---------------------------------------------------------------------------
# IMO 7 - Assignment of population demographics
# ---------------------------------------------------------------------------


class TestIMO07PopulationDemographics:
    """IMO 7: Assignment of population demographics."""

    WALKING_SPEED_MIN = 0.97
    WALKING_SPEED_MAX = 1.62
    NUMBER_OF_AGENTS = 50

    def test_population_demographics(self, vv_row):
        from scipy.stats import kstest

        simulation, _, _, _ = build_scenario(
            seed=42,
            number_of_agents=self.NUMBER_OF_AGENTS,
            walking_speed_min=self.WALKING_SPEED_MIN,
            walking_speed_max=self.WALKING_SPEED_MAX,
        )
        # Inspect the speeds assigned to the agents.
        assigned_speeds = np.array(
            [agent.model.desired_speed for agent in simulation.agents()]
        )

        assert simulation.agent_count() == self.NUMBER_OF_AGENTS

        assert np.all(assigned_speeds >= self.WALKING_SPEED_MIN)

        assert np.all(assigned_speeds <= self.WALKING_SPEED_MAX)

        # Verify the actual assigned-speed distribution.
        statistic, p_value = kstest(
            assigned_speeds,
            "uniform",
            args=(
                self.WALKING_SPEED_MIN,
                self.WALKING_SPEED_MAX - self.WALKING_SPEED_MIN,
            ),
        )

        print("\nIMO 7: Population demographics")
        print(f"Number of agents: {simulation.agent_count()}")
        print(f"Minimum speed: {assigned_speeds.min():.3f} m/s")
        print(f"Maximum speed: {assigned_speeds.max():.3f} m/s")
        print(f"Mean speed: {assigned_speeds.mean():.3f} m/s")
        print(f"KS statistic: {statistic:.4f}")
        print(f"KS p-value: {p_value:.4f}")

        vv_row.set(
            quantity="desired_speed_ks_pvalue",
            unit="1",
            lower=0.05,
            measured=p_value,
            n=self.NUMBER_OF_AGENTS,
            seed=42,
            model="CollisionFreeSpeedModel",
            rule=(
                "bound: all speeds in [0.97, 1.62] m/s; "
                "KS p-value vs Uniform(0.97, 1.62) >= 0.05"
            ),
        )

        assert p_value >= 0.05, (
            "IMO 7 failed: assigned walking speeds are inconsistent "
            "with the specified uniform distribution."
        )


# ---------------------------------------------------------------------------
# IMO 8 - Counterflow
# ---------------------------------------------------------------------------


class TestIMO08Counterflow:
    """Counterflow increases evacuation time relative to one-way movement."""

    WALKABLE = imo08_counterflow.WALKABLE
    EXIT_RIGHT = imo08_counterflow.EXIT_RIGHT
    EXIT_BOTH = imo08_counterflow.EXIT_BOTH
    DIST_LEFT_ONLY = imo08_counterflow.DIST_LEFT_ONLY
    DIST_COUNTERFLOW = imo08_counterflow.DIST_COUNTERFLOW

    def test_counterflow_increases_time(self, vv_row):
        metrics_without, _ = run_vv_scenario(**imo08_counterflow.build_scenario(False))
        metrics_counterflow, _ = run_vv_scenario(
            **imo08_counterflow.build_scenario(True)
        )
        vv_row.set(
            quantity="evacuation_time_counterflow_vs_one_way",
            unit="s",
            measured=[
                metrics_counterflow["evacuation_time"],
                metrics_without["evacuation_time"],
            ],
            n=metrics_counterflow["total_agents"],
            seed=42,
            model="CollisionFreeSpeedModel",
            rule=(
                "bound: agents_remaining = 0 in both runs; comparison: "
                "measured[0] (counterflow, 40 agents) > measured[1] "
                "(one-way, 20 agents)"
            ),
        )
        assert metrics_without["agents_remaining"] == 0
        assert metrics_counterflow["agents_remaining"] == 0
        assert (
            metrics_counterflow["evacuation_time"] > metrics_without["evacuation_time"]
        ), (
            f"Counterflow ({metrics_counterflow['evacuation_time']:.1f}s) "
            f"should be slower than no counterflow "
            f"({metrics_without['evacuation_time']:.1f}s)"
        )


# ---------------------------------------------------------------------------
# IMO 9 - Exit-count sensitivity
# ---------------------------------------------------------------------------


class TestIMO09ExitCountSensitivity:
    """Reducing the number of available exits increases evacuation time."""

    WALKABLE = imo09_exit_count.WALKABLE
    EXITS_4 = imo09_exit_count.EXITS_4
    EXITS_2 = imo09_exit_count.EXITS_2

    _make_distributions_and_journeys = staticmethod(
        imo09_exit_count.make_distributions_and_journeys
    )

    def test_time_ratio(self, vv_row):
        metrics_4, _ = run_vv_scenario(**imo09_exit_count.build_scenario(4))
        metrics_2, _ = run_vv_scenario(**imo09_exit_count.build_scenario(2))
        vv_row.set(
            quantity="evacuation_time_4_exits_vs_2_exits",
            unit="s",
            measured=[metrics_4["evacuation_time"], metrics_2["evacuation_time"]],
            n=metrics_4["total_agents"],
            seed=42,
            model="CollisionFreeSpeedModel",
            rule=(
                "bound: agents_remaining = 0 in both runs; comparison: "
                "measured[1] (2 exits) > measured[0] (4 exits)"
            ),
        )
        assert metrics_4["agents_remaining"] == 0, "4-exit: not all evacuated"
        assert metrics_2["agents_remaining"] == 0, "2-exit: not all evacuated"
        assert metrics_2["evacuation_time"] > metrics_4["evacuation_time"], (
            f"2-exit ({metrics_2['evacuation_time']:.1f}s) should be slower "
            f"than 4-exit ({metrics_4['evacuation_time']:.1f}s)"
        )


# ---------------------------------------------------------------------------
# IMO 10 - Exit route allocation
# ---------------------------------------------------------------------------


class TestIMO10ExitRouteAllocation:
    """IMO Test 10: Agents follow their assigned escape routes.

    Geometry: Corridor with 12 adjacent rooms, 23 agents.
    Expected: Agents go to their assigned exits.
    """

    SCENARIO_ZIP = imo10_route_allocation.SCENARIO_ZIP

    def _load_raw(self):
        return imo10_route_allocation.load_raw()

    _agent_to_distribution = staticmethod(imo10_route_allocation.agent_to_distribution)

    _agent_to_actual_exit = staticmethod(imo10_route_allocation.agent_to_actual_exit)

    def test_agents_use_assigned_exits(self, vv_row):
        import pedpy

        raw = self._load_raw()
        scenario = load_scenario(str(self.SCENARIO_ZIP))
        result = run_scenario(scenario, seed=42)

        assert result.agents_remaining == 0

        trajectory = pedpy.TrajectoryData(
            result.trajectory_dataframe()[["id", "frame", "x", "y"]].copy(),
            frame_rate=result.frame_rate,
        )

        agent_to_distribution = self._agent_to_distribution(
            trajectory, raw["distributions"]
        )
        distribution_to_exit = imo10_route_allocation.distribution_to_exit(raw)
        expected_agent_exit = {
            agent_id: distribution_to_exit[distribution_id]
            for agent_id, distribution_id in agent_to_distribution.items()
        }
        actual_agent_exit = self._agent_to_actual_exit(trajectory, raw["exits"])

        assert len(expected_agent_exit) == result.total_agents
        assert set(expected_agent_exit) == set(actual_agent_exit)

        mismatches = {
            agent_id: (expected_agent_exit[agent_id], actual_agent_exit[agent_id])
            for agent_id in expected_agent_exit
            if expected_agent_exit[agent_id] != actual_agent_exit[agent_id]
        }
        vv_row.set(
            quantity="wrong_exit_agents",
            unit="count",
            lower=0,
            upper=0,
            measured=len(mismatches),
            n=result.total_agents,
            seed=42,
            model="CollisionFreeSpeedModel",
            scenario_file="standards/rimea/scenario_files/Rimea-10.zip",
            rule="bound: 0 <= measured <= 0 (agents at a non-assigned exit)",
        )
        assert not mismatches, f"Agents reached wrong exits: {mismatches}"

        result.cleanup()


# ---------------------------------------------------------------------------
# IMO 11 - Staircase
# ---------------------------------------------------------------------------


class TestIMO11Staircase:
    """IMO Test 11 — Escape route via stairs.

    A population of 150 occupants evacuates through a narrow corridor
    and an upward staircase.

    The test verifies congestion at the room exit and staircase base,
    with approximately steady flow in the connecting corridor.

    Stair movement is approximated using a reduced-speed zone.
    """

    def test_scenario_initialization(self):

        simulation = build_imo11_staircase(seed=42)

        assert simulation.agent_count() == 150

    @pytest.fixture(scope="class")
    def staircase_run(self):
        simulation = build_imo11_staircase(seed=42)
        trajectories, evacuation_time = run_imo11_staircase(
            simulation,
            dt=0.05,
            max_time=300.0,
        )
        return simulation, trajectories, evacuation_time

    def test_staircase_evacuation(self, staircase_run, vv_row):
        simulation, trajectories, evacuation_time = staircase_run
        vv_row.set(
            quantity="agents_remaining",
            unit="count",
            lower=0,
            upper=0,
            measured=simulation.agent_count(),
            n=150,
            seed=42,
            model="CollisionFreeSpeedModel",
            rule="bound: 0 <= measured <= 0 (agents left after 300 s)",
        )

        assert not trajectories.empty
        assert simulation.agent_count() == 0, (
            f"{simulation.agent_count()} agents did not evacuate within 300 seconds"
        )

        print(f"\nEvacuation time: {evacuation_time:.2f} s")
        print(f"Recorded positions: {len(trajectories)}")

    def test_congestion_and_flow(self, staircase_run, vv_row):
        _, trajectories, _ = staircase_run
        check_imo11_congestion_and_flow(trajectories, vv_row)


# ---------------------------------------------------------------------------
# IMO 12 - Flow-Density Relation
# ---------------------------------------------------------------------------


class TestIMO12FlowDensityRelation:
    @pytest.mark.parametrize(
        "density",
        [0.5, 1.0, 2.0, 3.0, 3.5],
    )
    def test_scenario_initialization(self, density):
        simulation = build_imo12_corridor(
            density=density,
            seed=42,
        )

        expected_agents = int(density * 30.0 * 2.0)

        assert simulation.agent_count() == expected_agents

    def test_flow_density_measurements(self, vv_row):
        # The 3.5 start makes every seed reach measured densities >= 3.0;
        # with 3.0 as the densest start some seeds stay just below it.
        densities = [0.5, 1.0, 2.0, 3.0, 3.5]

        all_measurements = []

        for initial_density in densities:
            simulation = build_imo12_corridor(
                density=initial_density,
                seed=42,
            )

            trajectories = run_imo12_corridor(simulation)

            measurements = measure_imo12_flow_density(
                trajectories,
                interval=5.0,
            )

            print(f"\nInitial density: {initial_density:.1f} persons/m²")
            print("Measured density | Flow")

            for measurement in measurements:
                density = measurement["density"]
                flow = measurement["flow"]

                if density > 0.1:
                    print(f"  {density:.3f} persons/m² | {flow:.3f} persons/s")

            all_measurements.extend(measurements)

        # Select measurements by actual local density,
        # not by the initial density of the simulation.

        moderate_flow = [
            m["flow"] for m in all_measurements if 1.5 <= m["density"] <= 2.5
        ]

        high_flow = [m["flow"] for m in all_measurements if m["density"] >= 3.0]

        assert moderate_flow, "No moderate-density measurements found"
        assert high_flow, "No high-density measurements found"

        mean_moderate_flow = np.mean(moderate_flow)
        mean_high_flow = np.mean(high_flow)

        print("\nIMO 12 verification:")
        print(f"  Moderate-density flow: {mean_moderate_flow:.3f} persons/s")
        print(f"  High-density flow:     {mean_high_flow:.3f} persons/s")

        vv_row.set(
            quantity="mean_flow_moderate_vs_high_density",
            unit="persons/s",
            measured=[mean_moderate_flow, mean_high_flow],
            n=len(moderate_flow) + len(high_flow),
            seed=42,
            model="CollisionFreeSpeedModel",
            rule=(
                "comparison: mean 5 s flow at x = 15 m for measured density "
                ">= 3.0 persons/m² < mean flow for 1.5-2.5 persons/m²"
            ),
        )

        assert mean_high_flow < mean_moderate_flow, (
            "IMO 12 failed: flow at high density is not lower "
            "than flow at moderate density"
        )


# ---------------------------------------------------------------------------
# Additional behavior/property checks (not individual IMO test numbers)
# ---------------------------------------------------------------------------


BEHAVIOR_SCENARIOS = {
    "small_room": {
        "walkable": "POLYGON ((0 0, 8 0, 8 5, 0 5, 0 0))",
        "bounds": (0, 0, 8, 5),
        "exits": {
            "jps-exits_0": {
                "type": "polygon",
                "coordinates": [[7, 2], [8, 2], [8, 3], [7, 3], [7, 2]],
                "enable_throughput_throttling": False,
                "max_throughput": 0,
            }
        },
        "distributions": {
            "jps-distributions_0": {
                "type": "polygon",
                "coordinates": [[0, 0], [5, 0], [5, 5], [0, 5], [0, 0]],
                "parameters": {
                    "number": 30,
                    "radius": 0.15,
                    "v0": 1.2,
                    "use_flow_spawning": False,
                    "distribution_mode": "by_number",
                    "radius_distribution": "constant",
                    "v0_distribution": "constant",
                },
            }
        },
    },
    "narrow_corridor": {
        "walkable": "POLYGON ((0 0, 30 0, 30 2, 0 2, 0 0))",
        "bounds": (0, 0, 30, 2),
        "exits": {
            "jps-exits_0": {
                "type": "polygon",
                "coordinates": [[28, 0], [30, 0], [30, 2], [28, 2], [28, 0]],
                "enable_throughput_throttling": False,
                "max_throughput": 0,
            }
        },
        "distributions": {
            "jps-distributions_0": {
                "type": "polygon",
                "coordinates": [[0, 0], [4, 0], [4, 2], [0, 2], [0, 0]],
                "parameters": {
                    "number": 15,
                    "radius": 0.15,
                    "v0": 1.2,
                    "use_flow_spawning": False,
                    "distribution_mode": "by_number",
                    "radius_distribution": "constant",
                    "v0_distribution": "constant",
                },
            }
        },
    },
    "large_room": {
        "walkable": "POLYGON ((0 0, 30 0, 30 20, 0 20, 0 0))",
        "bounds": (0, 0, 30, 20),
        "exits": {
            "jps-exits_0": {
                "type": "polygon",
                "coordinates": [[28, 9], [30, 9], [30, 11], [28, 11], [28, 9]],
                "enable_throughput_throttling": False,
                "max_throughput": 0,
            }
        },
        "distributions": {
            "jps-distributions_0": {
                "type": "polygon",
                "coordinates": [[0, 0], [25, 0], [25, 20], [0, 20], [0, 0]],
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
        },
    },
}


class TestIMOBehaviorAgentsInBounds:
    """All agents remain inside each scenario's walkable bounds."""

    @pytest.mark.parametrize("scenario_name", list(BEHAVIOR_SCENARIOS))
    def test_agents_within_bounds(self, scenario_name, vv_row):
        vv_row.set(seed=DEFAULT_SEED)
        scenario = BEHAVIOR_SCENARIOS[scenario_name]
        _, trajectory = run_vv_scenario(
            walkable_area_wkt=scenario["walkable"],
            exits=scenario["exits"],
            distributions=scenario["distributions"],
            max_simulation_time=300.0,
        )
        violations = agents_within_bounds(trajectory, *scenario["bounds"])
        assert not violations, (
            f"Agents left bounds in '{scenario_name}':\n" + "\n".join(violations[:10])
        )


class TestIMOBehaviorAllEvacuate:
    """All agents evacuate within each scenario's simulation budget."""

    @pytest.mark.parametrize("scenario_name", list(BEHAVIOR_SCENARIOS))
    def test_all_agents_evacuate(self, scenario_name, vv_row):
        vv_row.set(seed=DEFAULT_SEED)
        scenario = BEHAVIOR_SCENARIOS[scenario_name]
        metrics, _ = run_vv_scenario(
            walkable_area_wkt=scenario["walkable"],
            exits=scenario["exits"],
            distributions=scenario["distributions"],
            max_simulation_time=300.0,
        )
        assert metrics["agents_remaining"] == 0, (
            f"'{scenario_name}': {metrics['agents_remaining']} agents "
            f"did not evacuate within {metrics.get('evacuation_time', 'N/A')}s"
        )
