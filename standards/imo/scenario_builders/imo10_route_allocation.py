"""Shared scenario and measurements for IMO Test 10."""

import json
import zipfile
from pathlib import Path

from shapely.geometry import Point, Polygon

SCENARIO_ZIP = (
    Path(__file__).resolve().parents[2] / "rimea" / "scenario_files" / "Rimea-10.zip"
)


def load_raw():
    with zipfile.ZipFile(SCENARIO_ZIP) as zf:
        return json.loads(zf.read("config.json"))


def agent_to_distribution(trajectory, distributions):
    first_positions = (
        trajectory.data.sort_values(["id", "frame"]).groupby("id").first().reset_index()
    )
    distribution_polygons = {
        key: Polygon(value["coordinates"]) for key, value in distributions.items()
    }
    agent_to_distribution = {}
    for row in first_positions.itertuples():
        point = Point(row.x, row.y)
        for distribution_id, polygon in distribution_polygons.items():
            if polygon.covers(point):
                agent_to_distribution[row.id] = distribution_id
                break
    return agent_to_distribution


def agent_to_actual_exit(trajectory, exits):
    last_positions = (
        trajectory.data.sort_values(["id", "frame"]).groupby("id").last().reset_index()
    )
    exit_polygons = {key: Polygon(value["coordinates"]) for key, value in exits.items()}
    agent_to_exit = {}
    for row in last_positions.itertuples():
        point = Point(row.x, row.y)
        agent_to_exit[row.id] = min(
            exit_polygons, key=lambda exit_id: exit_polygons[exit_id].distance(point)
        )
    return agent_to_exit


def distribution_to_exit(raw):
    journey_by_id = {journey["id"]: journey for journey in raw["journeys_v2"]}

    return {
        distribution_id: journey_by_id[
            distribution["journey_weights"][0]["journey_id"]
        ]["sequence"][-1]
        for distribution_id, distribution in raw["distributions"].items()
        if distribution.get("journey_weights")
    }
