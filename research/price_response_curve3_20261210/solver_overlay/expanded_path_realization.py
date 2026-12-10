"""Deterministic continuous realization of an expanded-network route path.

The expanded network uses conservative SOC flooring.  Its stored charging kWh
is the grid-level gain, which can overfill a continuous replay that retains the
discarded sub-grid SOC residual.  This module preserves route nodes, station
choices, and charging-block windows while charging only enough in each block
to reach the expanded path's post-block grid SOC target.

curve copy (10 Dec 2026, --charge-curve): at a SOC-curve station (StationPower.curved) every power check
compares TIME, with the same function as pricing: StationPower.minutes(station, s0, s1) <= window, from the
grid entry SOC for the grid charge and from the continuous SOC for the realized charge (a sub-range of the grid
charge, so it always fits when the grid charge does).  Event-mode charging blocks at a curve station follow the
curve from the stop's entry SOC (split at tariff hours) and carry the SOC at their start
(``expanded_grid_soc_before_kwh`` / ``continuous_soc_before_kwh``) so that a stored block schedule can be
validated exactly.  Constant-power stations keep the historical code and block fields unchanged.

The master-column cost is intentionally not changed here.  A realized charging
cost is reported separately because the existing reduced-cost certificate is
for the conservative expanded-grid cost space, not the continuous-cost space.
"""

from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy

from config import (
    BUS_COST_KX,
    CHARGE_START_COST,
    charge_cost_premium,
)
from station_power import StationPower
from utils_v2 import base_station_name


REALIZATION_SCHEMA = "evsp-dr-expanded-path-continuous-realization-v1"
EVENT_REALIZATION_SCHEMA = "evsp-dr-event-path-continuous-realization-v1"
BLOCK_SCHEDULE_SCHEMA = (
    "evsp-dr-continuous-realized-charging-blocks-v1"
)
TOLERANCE = 1e-6


def _canonical_sha(payload) -> str:
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()).hexdigest()


def charging_block_schedule_sha256(blocks: list[dict]) -> str:
    return _canonical_sha(blocks)


def normalize_event_station_prices(
    station_prices: dict,
    *,
    horizon_min: float,
    strict_tariff_coverage: bool = False,
) -> dict:
    """Apply one event-mode tariff identity policy through the full horizon."""

    normalized = deepcopy(station_prices)
    required_hour = int(math.ceil(float(horizon_min) / 60.0)) - 1
    required_hours = set(range(required_hour + 1))
    for curve in normalized.values():
        if not curve:
            raise ValueError("event tariff curve is empty")
        if (
            strict_tariff_coverage
            and not required_hours <= set(curve)
        ):
            raise ValueError("event tariff coverage is incomplete")
        last = curve[max(curve)]
        for hour in range(required_hour + 1):
            curve.setdefault(hour, last)
    return normalized


def _arc_map(problem):
    return {
        (source, target): (float(travel), float(deadhead))
        for source, arcs in problem.adjacency.items()
        for target, travel, deadhead, _kind in arcs
    }


def _floor_level(soc: float, *, soc_step: float, levels: int) -> int:
    return min(
        max(int(math.floor((soc + 1e-9) / soc_step)), 0),
        levels - 1,
    )


def realize_expanded_path(
    problem,
    record: dict,
    *,
    g_kwh: float,
    charge_kw: float,
    reserve_kwh: float,
    soc_step: float,
    block_min: int,
    arc_map=None,
    time_model: str = "uniform",
) -> tuple[dict | None, dict]:
    """Return a replay-valid schedule mapping or a classified rejection.

    No trip, station, route-node, cst, or cet value is changed.  Only per-stop
    kWh is reduced to hit the expanded path's grid target.  Uniform mode keeps
    the historical whole-block contract; event mode opt-in accepts irregular
    continuous windows while applying the same SOC, capacity, and power gates.
    """

    try:
        g_kwh = float(g_kwh)
        power = StationPower.coerce(charge_kw)  # scalar or station-specific
        charge_kw = power.min_kw  # only used for the positivity/finiteness gate below
        reserve_kwh = float(reserve_kwh)
        soc_step = float(soc_step)
        block_min = int(block_min)
    except (TypeError, ValueError) as exc:
        return None, {
            "classification": "infeasible_after_realization",
            "reason": f"invalid physics: {exc}",
        }
    if (
        not all(math.isfinite(value) for value in (
            g_kwh, charge_kw, reserve_kwh, soc_step
        ))
        or g_kwh <= 0
        or charge_kw <= 0
        or soc_step <= 0
        or block_min <= 0
        or not 0 <= reserve_kwh <= g_kwh
    ):
        return None, {
            "classification": "infeasible_after_realization",
            "reason": "invalid/non-finite physics",
        }
    if time_model not in {"uniform", "event"}:
        return None, {
            "classification": "infeasible_after_realization",
            "reason": f"unsupported time model: {time_model}",
        }
    if time_model == "uniform" and not power.uniform:
        return None, {
            "classification": "infeasible_after_realization",
            "reason": "uniform block time model requires one charging power",
        }
    levels = int(g_kwh / soc_step) + 1
    grid = [round(index * soc_step, 6) for index in range(levels)]
    block_kwh = power.default_kw * block_min / 60.0
    nodes = list(record.get("route_nodes", record.get("route", [])) or [])
    trips = list(record.get("trips") or [])
    node_trips = [
        node for node in nodes
        if isinstance(node, int) and not isinstance(node, bool)
    ]
    if node_trips != trips:
        return None, {
            "classification": "infeasible_after_realization",
            "reason": "trip sequence differs from route nodes",
        }
    if len(nodes) < 3:
        return None, {
            "classification": "infeasible_after_realization",
            "reason": "route nodes missing",
        }
    emitted_stops = deepcopy(record.get("charging_stops") or {})
    stops = deepcopy(
        record.get("expanded_grid_charging_stops")
        or emitted_stops
    )
    if record.get("expanded_grid_charging_stops") is not None:
        for key in ("stations", "cst", "cet"):
            if list(emitted_stops.get(key, [])) != list(
                stops.get(key, [])
            ):
                return None, {
                    "classification": "infeasible_after_realization",
                    "reason": (
                        f"emitted {key} differs from expanded-grid path"
                    ),
                }
    fields = {
        key: list(stops.get(key, []))
        for key in ("stations", "cst", "cet", "kwh")
    }
    if len({len(values) for values in fields.values()}) != 1:
        return None, {
            "classification": "infeasible_after_realization",
            "reason": "charging stop fields have different lengths",
        }
    arc = arc_map if arc_map is not None else _arc_map(problem)
    continuous_soc = g_kwh
    grid_soc = g_kwh
    stop_index = 0
    trace = []
    realized_kwh = []
    total_discarded = 0.0
    prev = nodes[0]
    for position, node in enumerate(nodes[1:], start=1):
        is_last = position == len(nodes) - 1
        key = None if (
            isinstance(prev, str) and isinstance(node, str) and prev == node
        ) else (prev, node)
        if key is not None and key not in arc:
            return None, {
                "classification": "infeasible_after_realization",
                "reason": f"missing model arc {prev}->{node}",
            }
        _travel, deadhead = arc.get(key, (0.0, 0.0))
        continuous_soc -= deadhead
        grid_soc -= deadhead
        if continuous_soc < reserve_kwh - TOLERANCE:
            return None, {
                "classification": "infeasible_after_realization",
                "reason": f"SOC below reserve before {node}",
            }
        if isinstance(node, int) and not isinstance(node, bool):
            expanded_before_floor = grid_soc
            level = _floor_level(
                grid_soc, soc_step=soc_step, levels=levels
            )
            floored = grid[level]
            discarded = max(0.0, expanded_before_floor - floored)
            total_discarded += discarded
            trace.append({
                "event": "soc_floor",
                "node": node,
                "continuous_soc_before_floor": continuous_soc,
                "expanded_soc_before_floor": expanded_before_floor,
                "expanded_grid_soc": floored,
                "discarded_residual_kwh": discarded,
                "continuous_minus_grid_kwh": (
                    continuous_soc - floored
                ),
            })
            grid_soc = floored
            energy = float(problem.trip_energy[node])
            if grid_soc - energy < reserve_kwh - TOLERANCE:
                return None, {
                    "classification": "infeasible_after_realization",
                    "reason": (
                        f"expanded grid SOC violates reserve after trip {node}"
                    ),
                }
            continuous_soc -= energy
            grid_soc -= energy
            if continuous_soc < reserve_kwh - TOLERANCE:
                return None, {
                    "classification": "infeasible_after_realization",
                    "reason": f"SOC below reserve after trip {node}",
                }
        elif not is_last:
            if (
                stop_index >= len(fields["stations"])
                or fields["stations"][stop_index] != node
            ):
                return None, {
                    "classification": "infeasible_after_realization",
                    "reason": f"charging stop alignment mismatch at {node}",
                }
            try:
                cst = float(fields["cst"][stop_index])
                cet = float(fields["cet"][stop_index])
                recorded = float(fields["kwh"][stop_index])
            except (TypeError, ValueError) as exc:
                return None, {
                    "classification": "infeasible_after_realization",
                    "reason": f"non-numeric charging stop at {node}: {exc}",
                }
            if not all(math.isfinite(value) for value in (cst, cet, recorded)):
                return None, {
                    "classification": "infeasible_after_realization",
                    "reason": f"non-finite charging stop at {node}",
                }
            duration = cet - cst
            if (
                duration < -TOLERANCE
                or cst < -TOLERANCE
                or recorded < -TOLERANCE
            ):
                return None, {
                    "classification": "infeasible_after_realization",
                    "reason": f"invalid charging window at {node}",
                }
            block_count = int(round(duration / block_min))
            if time_model == "uniform" and (
                abs(duration - block_count * block_min) > TOLERANCE
                or abs(cst / block_min - round(cst / block_min)) > TOLERANCE
                or block_count <= 0
            ):
                return None, {
                    "classification": "infeasible_after_realization",
                    "reason": f"non-grid charging window at {node}",
                }
            if time_model == "event" and duration <= TOLERANCE:
                return None, {
                    "classification": "infeasible_after_realization",
                    "reason": f"empty event charging window at {node}",
                }
            expanded_before_floor = grid_soc
            entry_level = _floor_level(
                grid_soc, soc_step=soc_step, levels=levels
            )
            grid_soc = grid[entry_level]
            station_discarded = max(
                0.0, expanded_before_floor - grid_soc
            )
            total_discarded += station_discarded
            block_trace = []
            grid_gain = 0.0
            realized_gain = 0.0
            continuous_entry_soc = continuous_soc
            grid_entry_soc = grid_soc
            if time_model == "event":
                curved = getattr(power, "curve", None) is not None and power.curved(node)
                available = None if curved else duration * power.kw(node) / 60.0
                target_soc = grid_soc + recorded
                target_level = int(round(target_soc / soc_step))
                if (
                    target_level < 0
                    or target_level >= levels
                    or not math.isclose(
                        grid[target_level], target_soc,
                        rel_tol=0.0, abs_tol=1e-5,
                    )
                ):
                    return None, {
                        "classification": "infeasible_after_realization",
                        "reason": (
                            f"event charge does not reach a grid SOC at {node}"
                        ),
                    }
                necessary = max(0.0, target_soc - continuous_soc)
                if curved:
                    # curve copy: time, not energy.  Target above capacity is reported below as before.
                    if target_soc > g_kwh + TOLERANCE:
                        return None, {
                            "classification": "infeasible_after_realization",
                            "reason": f"event target exceeds capacity at {node}",
                        }
                    if power.minutes(node, grid_soc, target_soc) > duration + TOLERANCE:
                        return None, {
                            "classification": "infeasible_after_realization",
                            "reason": (
                                f"event grid charge exceeds charge-curve time at {node}"
                            ),
                        }
                    if power.minutes(
                        node, continuous_soc, continuous_soc + necessary
                    ) > duration + TOLERANCE:
                        return None, {
                            "classification": "infeasible_after_realization",
                            "reason": (
                                f"event realized charge exceeds charge-curve time at {node}"
                            ),
                        }
                elif recorded > available + TOLERANCE:
                    return None, {
                        "classification": "infeasible_after_realization",
                        "reason": (
                            f"event grid charge exceeds charger power at {node}"
                        ),
                    }
                if not curved and necessary > available + TOLERANCE:
                    return None, {
                        "classification": "infeasible_after_realization",
                        "reason": (
                            f"event realized charge exceeds charger power at {node}"
                        ),
                    }
                if target_soc > g_kwh + TOLERANCE:
                    return None, {
                        "classification": "infeasible_after_realization",
                        "reason": f"event target exceeds capacity at {node}",
                    }
                continuous_soc += necessary
                grid_soc = target_soc
                grid_gain = recorded
                realized_gain = necessary
                block_trace.append({
                    "block_start_min": cst,
                    "block_end_min": cet,
                    "continuous_soc_before":
                        continuous_soc - necessary,
                    "expanded_grid_soc_before": target_soc - recorded,
                    "expanded_target_soc": target_soc,
                    "expanded_grid_gain_kwh": recorded,
                    "realized_kwh": necessary,
                    "continuous_soc_after": continuous_soc,
                })
            else:
                for block_offset in range(block_count):
                    target_level = _floor_level(
                        min(g_kwh, grid_soc + block_kwh),
                        soc_step=soc_step,
                        levels=levels,
                    )
                    target_soc = grid[target_level]
                    expanded_gain = max(0.0, target_soc - grid_soc)
                    necessary = max(0.0, target_soc - continuous_soc)
                    if necessary > block_kwh + TOLERANCE:
                        return None, {
                            "classification": "infeasible_after_realization",
                            "reason": (
                                f"required block energy exceeds charger at {node}"
                            ),
                        }
                    if continuous_soc + necessary > g_kwh + TOLERANCE:
                        return None, {
                            "classification": "infeasible_after_realization",
                            "reason":
                                f"continuous target exceeds capacity at {node}",
                        }
                    continuous_before = continuous_soc
                    continuous_soc += necessary
                    grid_soc = target_soc
                    grid_gain += expanded_gain
                    realized_gain += necessary
                    block_trace.append({
                        "block_start_min": cst + block_offset * block_min,
                        "block_end_min": (
                            cst + (block_offset + 1) * block_min
                        ),
                        "continuous_soc_before": continuous_before,
                        "expanded_grid_soc_before":
                            target_soc - expanded_gain,
                        "expanded_target_soc": target_soc,
                        "expanded_grid_gain_kwh": expanded_gain,
                        "realized_kwh": necessary,
                        "continuous_soc_after": continuous_soc,
                    })
            if abs(grid_gain - recorded) > 1e-5:
                return None, {
                    "classification": "infeasible_after_realization",
                    "reason": (
                        f"recorded charge {recorded} differs from expanded "
                        f"block gain {grid_gain} at {node}"
                    ),
                }
            realized_kwh.append(round(realized_gain, 9))
            trace.append({
                "event": "charge_run",
                "station": node,
                "cst": cst,
                "cet": cet,
                "continuous_soc_entry": (
                    block_trace[0]["continuous_soc_before"]
                    if block_trace else continuous_soc
                ),
                "expanded_grid_soc_entry": (
                    block_trace[0]["expanded_grid_soc_before"]
                    if block_trace else grid_soc
                ),
                "recorded_grid_kwh": recorded,
                "station_entry_discarded_residual_kwh":
                    station_discarded,
                "continuous_minus_grid_at_entry_kwh":
                    continuous_entry_soc - grid_entry_soc,
                "realized_kwh": round(realized_gain, 9),
                "blocks": block_trace,
            })
            stop_index += 1
        prev = node
    if stop_index != len(fields["stations"]):
        return None, {
            "classification": "infeasible_after_realization",
            "reason": "unconsumed charging stops",
        }
    if continuous_soc < reserve_kwh - TOLERANCE:
        return None, {
            "classification": "infeasible_after_realization",
            "reason": "final SOC below reserve",
        }
    if grid_soc < reserve_kwh - TOLERANCE:
        return None, {
            "classification": "infeasible_after_realization",
            "reason": "expanded grid final SOC below reserve",
        }
    realized = deepcopy(record)
    realized_stops = deepcopy(emitted_stops)
    realized_stops["kwh"] = realized_kwh
    realized["charging_stops"] = realized_stops
    realized["expanded_grid_charging_stops"] = deepcopy(stops)
    changed = any(
        abs(float(before) - float(after)) > TOLERANCE
        for before, after in zip(fields["kwh"], realized_kwh)
    )
    mapping = {
        "schema": (
            EVENT_REALIZATION_SCHEMA
            if time_model == "event" else REALIZATION_SCHEMA
        ),
        "trip_sequence_sha256": _canonical_sha(trips),
        "route_nodes_sha256": _canonical_sha(nodes),
        "recorded_charging_sha256": _canonical_sha(stops),
        "realized_charging_sha256": _canonical_sha(realized_stops),
        "station_choice_preserved": True,
        "charging_windows_preserved": True,
        "trip_sequence_preserved": True,
        "recorded_total_kwh": sum(float(value) for value in fields["kwh"]),
        "realized_total_kwh": sum(realized_kwh),
        "continuous_terminal_soc_kwh": continuous_soc,
        "expanded_grid_terminal_soc_kwh": grid_soc,
        "discarded_grid_residual_kwh": total_discarded,
        "changed": changed,
        **power.record(),
        "block_min": block_min,
        "trace": trace,
        "pricing_cost_semantics": "expanded_grid_cost_unchanged",
        "continuous_cost_pricing_certified": False,
        "pricing_certificate_scope": "conservative_expanded_grid_model_only",
    }
    if time_model == "event":
        mapping.update({
            "time_model": "event",
            "irregular_charging_windows_accepted": True,
        })
    mapping["mapping_sha256"] = _canonical_sha({
        key: value for key, value in mapping.items()
        if key != "trace"
    })
    realized["continuous_realization"] = {
        key: value for key, value in mapping.items() if key != "trace"
    }
    return realized, {
        "classification": (
            "deterministically_repairable" if changed else "valid_as_recorded"
        ),
        "mapping": mapping,
    }


def _tariff_identity(station, minute, station_prices):
    base = base_station_name(station)
    curve = station_prices[base]
    requested_hour = int(float(minute) // 60)
    tariff_hour = (
        requested_hour if requested_hour in curve else max(curve)
    )
    base_price = float(curve[tariff_hour])
    return {
        "tariff_hour": tariff_hour,
        "tariff_key": f"{base}:{tariff_hour}",
        "price_per_kwh": base_price * charge_cost_premium,
    }


def blocks_from_continuous_stops(
    record: dict,
    *,
    station_prices: dict,
    charge_kw: float,
    earliest_start_by_stop: list[float] | None = None,
    soc_entry_by_stop: list[float] | None = None,
) -> list[dict]:
    """Split continuous stop kWh into tariff-hour, power-bounded blocks.

    curve copy: a stop at a SOC-curve station needs ``soc_entry_by_stop`` (its SOC when charging starts);
    its blocks follow the curve from that SOC and carry the SOC at their start.
    """

    stops = record.get("charging_stops") or {}
    fields = {
        key: list(stops.get(key, []))
        for key in ("stations", "cst", "cet", "kwh")
    }
    if len({len(value) for value in fields.values()}) != 1:
        raise ValueError("charging stop fields have different lengths")
    power = StationPower.coerce(charge_kw)
    blocks = []
    for stop_index, station in enumerate(fields["stations"]):
        if getattr(power, "curve", None) is not None and power.curved(station):
            blocks.extend(_curve_stop_blocks(
                stop_index, station, fields, power, station_prices,
                earliest_start_by_stop, soc_entry_by_stop,
            ))
            continue
        station_kw = power.kw(station)
        start = float(fields["cst"][stop_index])
        end = float(fields["cet"][stop_index])
        remaining = float(fields["kwh"][stop_index])
        block_index = 0
        cursor = max(
            start,
            float(earliest_start_by_stop[stop_index])
            if earliest_start_by_stop is not None else start,
        )
        if (
            earliest_start_by_stop is not None
            and float(earliest_start_by_stop[stop_index])
            > start + TOLERANCE
            and remaining > TOLERANCE
        ):
            raise ValueError(
                "route arrives after priced charging start"
            )
        if cursor > end + TOLERANCE:
            raise ValueError("charging stop begins after its window")
        while remaining > TOLERANCE:
            hour_end = (int(cursor // 60) + 1) * 60.0
            segment_end = min(end, hour_end)
            capacity = max(0.0, segment_end - cursor) * station_kw / 60.0
            if capacity <= TOLERANCE:
                raise ValueError("charging stop lacks time for recorded kWh")
            energy = min(remaining, capacity)
            actual_end = cursor + energy * 60.0 / station_kw
            blocks.append({
                "stop_index": stop_index,
                "block_index": block_index,
                "station": station,
                "start_min": cursor,
                "end_min": actual_end,
                "realized_kwh": energy,
                "expanded_grid_kwh": energy,
                **_tariff_identity(station, cursor, station_prices),
            })
            remaining -= energy
            cursor = segment_end
            block_index += 1
        if remaining < -TOLERANCE:
            raise ValueError("charging block allocation exceeded stop kWh")
    validate_continuous_charging_blocks(
        record,
        blocks,
        station_prices=station_prices,
        charge_kw=charge_kw,
    )
    return blocks


def _curve_stop_blocks(stop_index, station, fields, power, station_prices,
                       earliest_start_by_stop, soc_entry_by_stop):
    """curve copy: tariff-hour blocks of one stop at a SOC-curve station, charging from its entry SOC."""
    if soc_entry_by_stop is None or stop_index >= len(soc_entry_by_stop):
        raise ValueError(
            f"charge-curve stop at {station} needs its entry SOC to be split into blocks"
        )
    soc = float(soc_entry_by_stop[stop_index])
    start = float(fields["cst"][stop_index])
    end = float(fields["cet"][stop_index])
    remaining = float(fields["kwh"][stop_index])
    cursor = max(
        start,
        float(earliest_start_by_stop[stop_index])
        if earliest_start_by_stop is not None else start,
    )
    if (
        earliest_start_by_stop is not None
        and float(earliest_start_by_stop[stop_index]) > start + TOLERANCE
        and remaining > TOLERANCE
    ):
        raise ValueError("route arrives after priced charging start")
    if cursor > end + TOLERANCE:
        raise ValueError("charging stop begins after its window")
    blocks = []
    block_index = 0
    while remaining > TOLERANCE:
        hour_end = (int(cursor // 60) + 1) * 60.0
        segment_end = min(end, hour_end)
        span = max(0.0, segment_end - cursor)
        capacity = power.energy_in(station, soc, span)
        if capacity <= TOLERANCE:
            raise ValueError("charging stop lacks time for recorded kWh")
        energy = min(remaining, capacity)
        actual_end = (
            segment_end if energy >= capacity
            else cursor + power.minutes(station, soc, soc + energy)
        )
        blocks.append({
            "stop_index": stop_index,
            "block_index": block_index,
            "station": station,
            "start_min": cursor,
            "end_min": actual_end,
            "realized_kwh": energy,
            "expanded_grid_kwh": energy,
            "expanded_grid_soc_before_kwh": soc,
            "continuous_soc_before_kwh": soc,
            **_tariff_identity(station, cursor, station_prices),
        })
        soc += energy
        remaining -= energy
        cursor = segment_end
        block_index += 1
    if remaining < -TOLERANCE:
        raise ValueError("charging block allocation exceeded stop kWh")
    return blocks


def _charge_run_entries(mapping):
    """curve copy: [(expanded-grid entry SOC, continuous entry SOC)] per charging stop, from a realization
    mapping's trace (realize_expanded_path)."""
    trace = mapping.get("trace")
    if trace is None:
        raise ValueError("charge-curve cost needs the realization trace (entry SOC per stop)")
    return [
        (float(event["expanded_grid_soc_entry"]), float(event["continuous_soc_entry"]))
        for event in trace if event.get("event") == "charge_run"
    ]


def validate_continuous_charging_blocks(
    record: dict,
    blocks: list[dict],
    *,
    station_prices: dict,
    charge_kw: float,
    expected_continuous_cost: float | None = None,
) -> dict:
    """Validate compact block provenance and recompute continuous route cost."""

    stops = record.get("charging_stops") or {}
    fields = {
        key: list(stops.get(key, []))
        for key in ("stations", "cst", "cet", "kwh")
    }
    if len({len(value) for value in fields.values()}) != 1:
        raise ValueError("charging stop fields have different lengths")
    grouped = {index: [] for index in range(len(fields["stations"]))}
    previous_key = None
    previous_end = {}
    global_previous_end = None
    curve_chain = {}  # curve copy: stop -> (grid SOC, continuous SOC) expected at the next block start
    for block in blocks:
        stop_index = block.get("stop_index")
        block_index = block.get("block_index")
        if (
            not isinstance(stop_index, int)
            or not isinstance(block_index, int)
            or stop_index not in grouped
        ):
            raise ValueError("continuous charging block index is invalid")
        if block_index != len(grouped[stop_index]):
            raise ValueError(
                "continuous charging block indices are not contiguous"
            )
        key = (stop_index, block_index)
        if previous_key is not None and key <= previous_key:
            raise ValueError("continuous charging blocks are not ordered")
        previous_key = key
        station = fields["stations"][stop_index]
        start = float(block["start_min"])
        end = float(block["end_min"])
        realized = float(block["realized_kwh"])
        expanded = float(block["expanded_grid_kwh"])
        if block.get("station") != station:
            raise ValueError("continuous block station mismatch")
        if (
            start < float(fields["cst"][stop_index]) - TOLERANCE
            or end > float(fields["cet"][stop_index]) + TOLERANCE
            or end <= start
        ):
            raise ValueError("continuous block lies outside stop window")
        if (
            stop_index in previous_end
            and start < previous_end[stop_index] - TOLERANCE
        ):
            raise ValueError("continuous charging blocks overlap")
        previous_end[stop_index] = end
        if (
            global_previous_end is not None
            and start < global_previous_end - TOLERANCE
        ):
            raise ValueError("continuous charging blocks overlap across stops")
        global_previous_end = end
        power_map = StationPower.coerce(charge_kw)
        if getattr(power_map, "curve", None) is not None and power_map.curved(station):
            # curve copy: the deliverable energy depends on the SOC at the block start (stored)
            if (
                "expanded_grid_soc_before_kwh" not in block
                or "continuous_soc_before_kwh" not in block
            ):
                raise ValueError("charge-curve block lacks its start SOC")
            grid_before = float(block["expanded_grid_soc_before_kwh"])
            cont_before = float(block["continuous_soc_before_kwh"])
            chain = curve_chain.get(stop_index)
            if chain is not None and (
                not math.isclose(grid_before, chain[0], rel_tol=0.0, abs_tol=1e-6)
                or not math.isclose(cont_before, chain[1], rel_tol=0.0, abs_tol=1e-6)
            ):
                raise ValueError("charge-curve block SOC chain is broken")
            curve_chain[stop_index] = (grid_before + expanded, cont_before + realized)
            if (
                realized < -TOLERANCE
                or expanded < -TOLERANCE
                or grid_before + expanded
                > power_map.curve.battery_kwh + TOLERANCE
                or cont_before + realized
                > power_map.curve.battery_kwh + TOLERANCE
                or expanded > power_map.energy_in(
                    station, grid_before, end - start) + TOLERANCE
                or realized > power_map.energy_in(
                    station, cont_before, end - start) + TOLERANCE
            ):
                raise ValueError("continuous block violates charge curve")
        else:
            capacity = (end - start) * power_map.kw(station) / 60.0
            if (
                realized < -TOLERANCE
                or expanded < -TOLERANCE
                or realized > capacity + TOLERANCE
                or expanded > capacity + TOLERANCE
            ):
                raise ValueError("continuous block violates charger power")
        tariff = _tariff_identity(station, start, station_prices)
        if end > (int(start // 60) + 1) * 60.0 + TOLERANCE:
            raise ValueError("continuous block crosses tariff hour")
        for tariff_key, expected in tariff.items():
            observed = block.get(tariff_key)
            if isinstance(expected, float):
                if not math.isclose(
                    float(observed), expected,
                    rel_tol=1e-12, abs_tol=1e-12,
                ):
                    raise ValueError("continuous block tariff mismatch")
            elif observed != expected:
                raise ValueError("continuous block tariff identity mismatch")
        grouped[stop_index].append(block)
    realized_electricity = 0.0
    expanded_electricity = 0.0
    for stop_index, stop_blocks in grouped.items():
        if not stop_blocks and abs(float(fields["kwh"][stop_index])) > TOLERANCE:
            raise ValueError("aggregate stop has no continuous blocks")
        block_sum = sum(float(block["realized_kwh"]) for block in stop_blocks)
        if not math.isclose(
            block_sum, float(fields["kwh"][stop_index]),
            rel_tol=0.0, abs_tol=1e-6,
        ):
            raise ValueError("block kWh does not equal aggregate stop kWh")
        expanded_sum = sum(
            float(block["expanded_grid_kwh"])
            for block in stop_blocks
        )
        expanded_stops = (
            record.get("expanded_grid_charging_stops") or stops
        )
        expected_expanded = float(
            (expanded_stops.get("kwh") or [])[stop_index]
        )
        if not math.isclose(
            expanded_sum, expected_expanded,
            rel_tol=0.0, abs_tol=1e-6,
        ):
            raise ValueError(
                "block grid kWh does not equal expanded stop kWh"
            )
        realized_electricity += sum(
            float(block["realized_kwh"])
            * float(block["price_per_kwh"])
            for block in stop_blocks
        )
        expanded_electricity += sum(
            float(block["expanded_grid_kwh"])
            * float(block["price_per_kwh"])
            for block in stop_blocks
        )
    starts = len(fields["stations"])
    fixed = BUS_COST_KX + starts * CHARGE_START_COST
    continuous_cost = fixed + realized_electricity
    if (
        expected_continuous_cost is not None
        and not math.isclose(
            continuous_cost,
            float(expected_continuous_cost),
            rel_tol=1e-10,
            abs_tol=1e-6,
        )
    ):
        raise ValueError(
            "continuous charging blocks do not reproduce realized cost"
        )
    return {
        "continuous_realized_cost": continuous_cost,
        "recomputed_expanded_grid_cost": fixed + expanded_electricity,
        "realized_electricity_cost": realized_electricity,
        "expanded_grid_electricity_cost": expanded_electricity,
        "block_schedule_sha256":
            charging_block_schedule_sha256(blocks),
    }


def realized_costs(
    record: dict,
    mapping: dict,
    *,
    station_prices: dict,
) -> dict:
    """Report grid and realized charging costs without changing master cost."""

    if (
        mapping.get("time_model") == "event"
        and mapping.get("charge_curve") is not None
    ):
        # curve copy: blocks follow the curve from the grid entry SOC; the realized kWh of each block is
        # what the curve delivers in it from the continuous SOC (charging as early as possible, as below)
        power = StationPower.from_mapping(mapping)
        entries = _charge_run_entries(mapping)
        expanded_record = deepcopy(record)
        expanded_record["charging_stops"] = deepcopy(
            record.get("expanded_grid_charging_stops")
            or record.get("charging_stops")
            or {}
        )
        blocks = blocks_from_continuous_stops(
            expanded_record,
            station_prices=station_prices,
            charge_kw=power,
            soc_entry_by_stop=[grid for grid, _cont in entries],
        )
        remaining_by_stop = list(
            (record.get("charging_stops") or {}).get("kwh", [])
        )
        continuous_soc = [cont for _grid, cont in entries]
        for block in blocks:
            stop_index = int(block["stop_index"])
            span = float(block["end_min"]) - float(block["start_min"])
            if power.curved(block["station"]):
                capacity = power.energy_in(
                    block["station"], continuous_soc[stop_index], span
                )
            else:
                capacity = span * power.kw(block["station"]) / 60.0
            realized = min(remaining_by_stop[stop_index], capacity)
            block["realized_kwh"] = realized
            if "continuous_soc_before_kwh" in block:
                block["continuous_soc_before_kwh"] = continuous_soc[stop_index]
            continuous_soc[stop_index] += realized
            remaining_by_stop[stop_index] -= realized
        if any(value > TOLERANCE for value in remaining_by_stop):
            raise ValueError("event realized block allocation is incomplete")
    elif mapping.get("time_model") == "event":
        expanded_record = deepcopy(record)
        expanded_record["charging_stops"] = deepcopy(
            record.get("expanded_grid_charging_stops")
            or record.get("charging_stops")
            or {}
        )
        blocks = blocks_from_continuous_stops(
            expanded_record,
            station_prices=station_prices,
            charge_kw=StationPower.from_mapping(mapping),
        )
        remaining_by_stop = list(
            (record.get("charging_stops") or {}).get("kwh", [])
        )
        for block in blocks:
            stop_index = int(block["stop_index"])
            realized = min(
                remaining_by_stop[stop_index],
                (float(block["end_min"]) - float(block["start_min"]))
                * StationPower.from_mapping(mapping).kw(block["station"]) / 60.0,
            )
            block["realized_kwh"] = realized
            remaining_by_stop[stop_index] -= realized
        if any(value > TOLERANCE for value in remaining_by_stop):
            raise ValueError("event realized block allocation is incomplete")
    else:
        blocks = []
        stop_index = 0
        for event in mapping.get("trace", []):
            if event.get("event") != "charge_run":
                continue
            station = event["station"]
            for block_index, block in enumerate(event["blocks"]):
                tariff = _tariff_identity(
                    station, block["block_start_min"], station_prices
                )
                blocks.append({
                    "stop_index": stop_index,
                    "block_index": block_index,
                    "station": station,
                    "start_min": block["block_start_min"],
                    "end_min": block["block_end_min"],
                    "realized_kwh": block["realized_kwh"],
                    "expanded_grid_kwh":
                        block["expanded_grid_gain_kwh"],
                    **tariff,
                })
            stop_index += 1
    validation = validate_continuous_charging_blocks(
        record,
        blocks,
        station_prices=station_prices,
        charge_kw=StationPower.from_mapping(mapping),
    )
    return {
        "stored_expanded_grid_cost": float(record["cost"]),
        "recomputed_expanded_grid_cost":
            validation["recomputed_expanded_grid_cost"],
        "continuous_realized_cost":
            validation["continuous_realized_cost"],
        "expanded_minus_realized_cost": (
            validation["expanded_grid_electricity_cost"]
            - validation["realized_electricity_cost"]
        ),
        "continuous_realized_charging_blocks": blocks,
        "continuous_realized_charging_blocks_sha256":
            validation["block_schedule_sha256"],
        "master_cost_changed": False,
        "master_cost_semantics": "expanded_grid_cost",
        "continuous_cost_pricing_certified": False,
    }
