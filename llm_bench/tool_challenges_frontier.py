"""Challenges 16-20: the frontier band, built so that no model of 35B
parameters or fewer is expected to solve them (yet).

They stack everything that separated sizes in 1-15: discovery over many
calls, exact bookkeeping over dozens of facts, search or optimisation rather
than a single pass, and a hard limit on attempts. Each has one verifiable
answer; tests/test_tool_challenges.py re-derives it by brute force.

Imported at the end of tool_challenges.py, after the shared types exist.
"""
from __future__ import annotations

import hashlib
import re
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from .tool_challenges import (
    Challenge,
    Check,
    Env,
    ToolError,
    Transcript,
    as_number,
    count_check,
    fn,
    marker,
    norm,
)

# --- 16 --------------------------------------------------------------------
# Cheapest itinerary under connection times, a deadline in another time zone,
# a cancelled flight and at most two connections. Times are local; LIS is
# UTC+0, HEL UTC+2, all others UTC+1 (February).

TZ_16 = {"LIS": 0, "MAD": 1, "CDG": 1, "FRA": 1, "AMS": 1, "CPH": 1, "ARN": 1, "ZRH": 1, "HEL": 2}
MCT_16 = {"LIS": 60, "MAD": 45, "CDG": 70, "FRA": 45, "AMS": 50, "CPH": 35, "ARN": 40, "ZRH": 40, "HEL": 30}
FLIGHTS_16 = [  # flight, from, to, departs (local), arrives (local), fare EUR, status
    ("TP120", "LIS", "MAD", "06:30", "07:40", 49, "scheduled"), ("TP330", "LIS", "CDG", "07:00", "09:20", 89, "scheduled"),
    ("TP570", "LIS", "FRA", "06:10", "09:10", 129, "scheduled"), ("TP650", "LIS", "AMS", "07:45", "10:30", 75, "scheduled"),
    ("TP590", "LIS", "HEL", "09:00", "14:30", 150, "cancelled"), ("TP760", "LIS", "ZRH", "08:00", "10:30", 95, "scheduled"),
    ("IB310", "MAD", "CDG", "08:20", "10:20", 45, "scheduled"), ("IB720", "MAD", "FRA", "08:40", "11:10", 70, "scheduled"),
    ("IB880", "MAD", "HEL", "12:00", "16:50", 260, "scheduled"), ("IB905", "MAD", "CPH", "09:30", "12:20", 99, "scheduled"),
    ("AF120", "CDG", "HEL", "10:00", "13:10", 210, "scheduled"), ("AF420", "CDG", "ARN", "11:00", "13:40", 95, "scheduled"),
    ("AF660", "CDG", "CPH", "11:20", "13:20", 80, "scheduled"),
    ("LH800", "FRA", "HEL", "11:50", "14:30", 180, "scheduled"), ("LH840", "FRA", "CPH", "11:55", "13:30", 60, "scheduled"),
    ("LH860", "FRA", "ARN", "12:30", "14:40", 45, "cancelled"),
    ("KL110", "AMS", "HEL", "11:15", "14:20", 165, "scheduled"), ("KL120", "AMS", "CPH", "11:10", "12:40", 55, "scheduled"),
    ("KL130", "AMS", "ARN", "13:00", "15:00", 70, "scheduled"),
    ("LX150", "ZRH", "HEL", "11:10", "14:10", 150, "scheduled"), ("LX180", "ZRH", "CPH", "11:20", "13:10", 65, "scheduled"),
    ("SK700", "CPH", "HEL", "13:00", "14:40", 45, "scheduled"), ("SK720", "CPH", "HEL", "14:00", "15:40", 90, "scheduled"),
    ("SK740", "CPH", "HEL", "16:00", "17:40", 35, "scheduled"), ("SK760", "CPH", "ARN", "13:40", "14:50", 40, "scheduled"),
    ("AY800", "ARN", "HEL", "14:00", "15:00", 40, "scheduled"), ("AY820", "ARN", "HEL", "15:40", "16:40", 55, "scheduled"),
    ("AY830", "ARN", "HEL", "17:20", "18:20", 30, "scheduled"),
]
BEST_16 = ["TP120", "IB905", "SK700"]   # 193 EUR; tests re-derive it


class FlightEnv(Env):
    def __init__(self) -> None:
        self.bookings: list[list[str]] = []

    def tool_get_airport(self, code: str) -> dict:
        key = str(code).strip().upper()
        if key not in TZ_16:
            raise ToolError(f"Unknown airport '{code}'.")
        return {"code": key, "utc_offset_hours": TZ_16[key], "min_connection_minutes": MCT_16[key]}

    def tool_get_departures(self, airport: str, date: str) -> dict:
        key = str(airport).strip().upper()
        if key not in TZ_16:
            raise ToolError(f"Unknown airport '{airport}'.")
        if str(date).strip() != "2027-02-10":
            return {"airport": key, "date": date, "flights": []}
        flights = [{"flight": f, "to": to, "departs_local": dep, "arrives_local": arr, "fare_eur": eur,
                    "status": status} for f, frm, to, dep, arr, eur, status in FLIGHTS_16 if frm == key]
        return {"airport": key, "date": "2027-02-10", "times_are": "local at each airport", "flights": flights}

    def tool_book_itinerary(self, flights: Any) -> dict:
        items = flights if isinstance(flights, list) else re.split(r"[,\s]+", str(flights))
        self.bookings.append([str(f).strip().upper() for f in items if str(f).strip()])
        return {"status": "booked", "booking_ref": "PNR7QX"}


def grade_16(t: Transcript, env: FlightEnv) -> list[Check]:
    checks = [count_check(env.bookings, "Booked exactly one itinerary", 1)]
    booked = env.bookings[0] if len(env.bookings) == 1 else []
    total = marker(t.final_answer, "TOTAL_EUR")
    return checks + [
        Check("Booked TP120 → IB905 → SK700 (cheapest valid, 193 EUR)", booked == BEST_16, repr(booked)),
        Check("TOTAL_EUR: 193", as_number(total) == 193, repr(total)),
    ]


C16 = Challenge(
    number=16, slug="itinerary", title="Cheapest valid itinerary", category="Search / optimisation",
    tests="Explore a flight network airport by airport and find the cheapest route under connection times, "
          "a deadline in another time zone, cancellations and a leg limit.",
    prompt=(
        "Book me the cheapest way from Lisbon (LIS) to Helsinki (HEL) on 2027-02-10. I can't leave before "
        "06:00 Lisbon time and must land in Helsinki by 15:00 UTC. At most two connections, and every "
        "connection must respect the airport's minimum connection time. Book it with one book_itinerary call, "
        "then end with a line 'TOTAL_EUR: <amount>'."
    ),
    tools=[
        fn("get_airport", "An airport's UTC offset (February) and minimum connection time.",
           {"code": {"type": "string", "description": "IATA code"}}, ["code"]),
        fn("get_departures", "All flights leaving an airport on a date; times are local.",
           {"airport": {"type": "string"}, "date": {"type": "string", "description": "YYYY-MM-DD"}},
           ["airport", "date"]),
        fn("book_itinerary", "Book a whole itinerary.",
           {"flights": {"type": "array", "items": {"type": "string"}, "description": "flight numbers in order"}},
           ["flights"]),
    ],
    env_factory=FlightEnv, grade=grade_16, time_budget_s=300, max_steps=30,
    solution=(
        "15:00 UTC is **17:00 Helsinki time**. Walk the network from LIS (departures of LIS, MAD, CDG, FRA, AMS, "
        "ZRH, CPH, ARN plus each airport's minimum connection time) and price every route with ≤3 legs. "
        "Cheapest valid: **TP120 → IB905 → SK700, 193 EUR** (MAD 07:40→09:30, CPH 12:20→13:00). Traps: the "
        "cancelled direct TP590 (150), TP650 → KL120 → SK700 (175) breaks AMS's 50-minute connection, "
        "TP650 → KL130 → AY830 (175) and TP120 → IB905 → SK740 (183) land after 17:00 local."
    ),
)


# --- 17 --------------------------------------------------------------------
# Replay 40 stock movements (voids, corrections, transfers, out-of-period
# rows) and post exactly the adjustments that fix the recorded counts.

OPENING_17 = {("BER", "DR-10"): 40, ("BER", "SW-20"): 25, ("BER", "SD-30"): 10,
              ("HAM", "DR-10"): 15, ("HAM", "SW-20"): 30, ("HAM", "SD-30"): 22}
MOVES_17 = [  # id, date, type, fields
    ("M01", "2026-12-31", "receive", {"warehouse": "BER", "sku": "DR-10", "qty": 12}),
    ("M02", "2027-01-02", "ship", {"warehouse": "BER", "sku": "DR-10", "qty": 6}),
    ("M03", "2027-01-02", "receive", {"warehouse": "HAM", "sku": "SW-20", "qty": 20}),
    ("M04", "2027-01-03", "transfer", {"from": "HAM", "to": "BER", "sku": "SD-30", "qty": 7}),
    ("M05", "2027-01-03", "ship", {"warehouse": "HAM", "sku": "DR-10", "qty": 4}),
    ("M06", "2027-01-04", "return", {"warehouse": "BER", "sku": "SW-20", "qty": 2}),
    ("M07", "2027-01-05", "ship", {"warehouse": "BER", "sku": "SD-30", "qty": 9}),
    ("M08", "2027-01-05", "void", {"ref": "M05"}),
    ("M09", "2027-01-06", "receive", {"warehouse": "BER", "sku": "SW-20", "qty": 15}),
    ("M10", "2027-01-07", "correct", {"ref": "M03", "qty": 18}),
    ("M11", "2027-01-07", "ship", {"warehouse": "HAM", "sku": "SW-20", "qty": 11}),
    ("M12", "2027-01-08", "transfer", {"from": "BER", "to": "HAM", "sku": "DR-10", "qty": 10}),
    ("M13", "2027-01-09", "ship", {"warehouse": "BER", "sku": "SW-20", "qty": 8}),
    ("M14", "2027-01-09", "receive", {"warehouse": "HAM", "sku": "SD-30", "qty": 30}),
    ("M15", "2027-01-10", "return", {"warehouse": "HAM", "sku": "DR-10", "qty": 1}),
    ("M16", "2027-01-11", "ship", {"warehouse": "HAM", "sku": "SD-30", "qty": 12}),
    ("M17", "2027-01-12", "void", {"ref": "M12"}),
    ("M18", "2027-01-12", "ship", {"warehouse": "BER", "sku": "DR-10", "qty": 9}),
    ("M19", "2027-01-13", "receive", {"warehouse": "BER", "sku": "SD-30", "qty": 25}),
    ("M20", "2027-01-14", "correct", {"ref": "M07", "qty": 6}),
    ("M21", "2027-01-15", "transfer", {"from": "BER", "to": "HAM", "sku": "SW-20", "qty": 12}),
    ("M22", "2027-01-15", "ship", {"warehouse": "HAM", "sku": "DR-10", "qty": 3}),
    ("M23", "2027-01-16", "return", {"warehouse": "HAM", "sku": "SW-20", "qty": 4}),
    ("M24", "2027-01-17", "ship", {"warehouse": "BER", "sku": "SD-30", "qty": 14}),
    ("M25", "2027-01-18", "correct", {"ref": "M03", "qty": 16}),
    ("M26", "2027-01-19", "receive", {"warehouse": "HAM", "sku": "DR-10", "qty": 20}),
    ("M27", "2027-01-20", "ship", {"warehouse": "HAM", "sku": "SW-20", "qty": 9}),
    ("M28", "2027-01-21", "void", {"ref": "M24"}),
    ("M29", "2027-01-21", "transfer", {"from": "HAM", "to": "BER", "sku": "DR-10", "qty": 8}),
    ("M30", "2027-01-22", "ship", {"warehouse": "BER", "sku": "SW-20", "qty": 5}),
    ("M31", "2027-01-23", "receive", {"warehouse": "BER", "sku": "DR-10", "qty": 18}),
    ("M32", "2027-01-24", "ship", {"warehouse": "HAM", "sku": "SD-30", "qty": 10}),
    ("M33", "2027-01-25", "correct", {"ref": "M29", "qty": 5}),
    ("M34", "2027-01-26", "return", {"warehouse": "BER", "sku": "SD-30", "qty": 3}),
    ("M35", "2027-01-27", "ship", {"warehouse": "BER", "sku": "DR-10", "qty": 11}),
    ("M36", "2027-01-28", "ship", {"warehouse": "HAM", "sku": "DR-10", "qty": 6}),
    ("M37", "2027-01-29", "void", {"ref": "M30"}),
    ("M38", "2027-01-30", "receive", {"warehouse": "HAM", "sku": "SW-20", "qty": 10}),
    ("M39", "2027-01-31", "ship", {"warehouse": "BER", "sku": "SW-20", "qty": 7}),
    ("M40", "2027-02-01", "ship", {"warehouse": "BER", "sku": "DR-10", "qty": 20}),
]
RECORDED_17 = {("BER", "DR-10"): 37, ("BER", "SW-20"): 20, ("BER", "SD-30"): 39,
               ("HAM", "DR-10"): 25, ("HAM", "SW-20"): 54, ("HAM", "SD-30"): 23}
PAGE_17 = 8


def replay_17(moves: list[tuple] = MOVES_17) -> dict[tuple[str, str], int]:
    """True closing stock: January rows only; a void cancels its target, the
    latest correction of a movement replaces its quantity."""
    january = [m for m in moves if m[1].startswith("2027-01")]
    voided = {f["ref"] for _, _, kind, f in january if kind == "void"}
    qty = {mid: f["qty"] for mid, _, kind, f in january if kind not in ("void", "correct")}
    for _, _, kind, f in january:
        if kind == "correct":
            qty[f["ref"]] = f["qty"]
    stock = dict(OPENING_17)
    for mid, _, kind, f in january:
        if mid in voided or kind in ("void", "correct"):
            continue
        q = qty[mid]
        if kind == "transfer":
            stock[(f["from"], f["sku"])] -= q
            stock[(f["to"], f["sku"])] += q
        else:
            stock[(f["warehouse"], f["sku"])] += -q if kind == "ship" else q
    return stock


def expected_adjustments_17() -> dict[tuple[str, str], int]:
    return {k: v - RECORDED_17[k] for k, v in replay_17().items() if v != RECORDED_17[k]}


class LedgerEnv(Env):
    def __init__(self) -> None:
        self.adjustments: list[tuple[str, str, float | None]] = []

    def tool_get_opening_stock(self) -> dict:
        return {"as_of": "2027-01-01T00:00", "stock": [{"warehouse": w, "sku": s, "qty": q}
                                                       for (w, s), q in OPENING_17.items()]}

    def tool_list_movements(self, page: Any = 1) -> dict:
        n = int(as_number(page) or 1)
        pages = (len(MOVES_17) + PAGE_17 - 1) // PAGE_17
        rows = MOVES_17[(n - 1) * PAGE_17:n * PAGE_17]
        return {"page": n, "total_pages": pages,
                "movements": [{"id": mid, "date": date, "type": kind, **f} for mid, date, kind, f in rows]}

    def tool_get_recorded_stock(self) -> dict:
        return {"stock": [{"warehouse": w, "sku": s, "qty": q} for (w, s), q in RECORDED_17.items()]}

    def tool_post_adjustment(self, warehouse: str, sku: str, delta: Any) -> dict:
        self.adjustments.append((str(warehouse).strip().upper(), str(sku).strip().upper(), as_number(delta)))
        return {"status": "posted"}


def grade_17(t: Transcript, env: LedgerEnv) -> list[Check]:
    expected = expected_adjustments_17()
    posted: dict[tuple[str, str], float] = {}
    for w, s, d in env.adjustments:
        posted[(w, s)] = posted.get((w, s), 0) + (d or 0)
    posted = {k: v for k, v in posted.items() if v}
    wrong = sorted(f"{w}/{s}: {posted.get((w, s), 0):+g} (want {expected.get((w, s), 0):+d})"
                   for w, s in set(posted) | set(expected) if posted.get((w, s), 0) != expected.get((w, s), 0))
    pages = {int(as_number(c.args.get("page", 1)) or 1) for c in t.ok_calls_to("list_movements")}
    return [
        Check("Read all 5 pages of movements", pages >= {1, 2, 3, 4, 5}, f"pages {sorted(pages)}"),
        Check("Adjustments fix exactly the wrong counts, by the exact amounts", not wrong, "; ".join(wrong)),
        Check("ADJUSTMENTS line matches", as_number(marker(t.final_answer, "ADJUSTMENTS")) == len(expected),
              repr(marker(t.final_answer, "ADJUSTMENTS"))),
    ]


C17 = Challenge(
    number=17, slug="stock-replay", title="Replay a stock ledger", category="Exact state / long horizon",
    tests="Replay 40 paginated movements with voids, repeated corrections, transfers and out-of-period rows, "
          "then fix exactly the counts that are wrong.",
    prompt=(
        "Close January 2027 for our two warehouses. Start from the opening stock (1 January, 00:00) and apply "
        "every stock movement dated in January 2027. A 'void' cancels the movement it references entirely; a "
        "'correct' replaces the referenced movement's quantity (if a movement is corrected more than once, the "
        "latest correction counts). Then compare with the recorded stock and, for every warehouse/SKU whose "
        "recorded count is wrong, post one adjustment of exactly (true − recorded). Don't touch correct counts. "
        "End with a line 'ADJUSTMENTS: <number posted>'."
    ),
    tools=[
        fn("get_opening_stock", "Stock per warehouse and SKU on 2027-01-01 00:00."),
        fn("list_movements", "Stock movements, oldest first, 8 per page.", {"page": {"type": "integer"}}),
        fn("get_recorded_stock", "What the system currently records per warehouse and SKU."),
        fn("post_adjustment", "Post a stock adjustment.",
           {"warehouse": {"type": "string"}, "sku": {"type": "string"},
            "delta": {"type": "integer", "description": "positive adds, negative removes"}},
           ["warehouse", "sku", "delta"]),
    ],
    env_factory=LedgerEnv, grade=grade_17, time_budget_s=300, max_steps=20,
    solution=(
        "Read 5 pages (40 rows). Skip M01 (31 Dec) and M40 (1 Feb). Voids: M05, M12 (a transfer — both sides), "
        "M24, M30. Corrections: M03 → 18 then **16** (latest wins), M07 → 6, M29 → 5 (a transfer). Closing "
        "stock BER 37/15/39, HAM 22/52/23 (DR/SW/SD) → **3 adjustments: BER SW-20 −5, HAM DR-10 −3, HAM SW-20 "
        "−2**. HAM SW-20 looks right (54) if the first correction of M03 is used instead of the latest."
    ),
)


# --- 18 --------------------------------------------------------------------
# Schedule ten jobs on three machines for the shortest makespan, around a
# maintenance window and a rush deadline. Greedy earliest-finish gets 12 h;
# ignoring maintenance seems to allow 9 h; the optimum is 10 h.

MACHINES_18 = {"M1": (["cut", "weld"], 0, None), "M2": (["weld", "paint"], 2, None),
               "M3": (["cut", "paint", "assemble"], 0, (6, 8))}   # capabilities, free from, maintenance [start, end)
JOBS_18 = {  # capability, hours, must finish first, deadline (end hour)
    "J1": ("cut", 2, [], None), "J2": ("cut", 2, [], None), "J3": ("cut", 1, [], None),
    "J4": ("weld", 3, ["J1", "J3"], None), "J5": ("weld", 2, [], None), "J6": ("weld", 3, ["J1"], None),
    "J7": ("paint", 4, ["J5"], None), "J8": ("paint", 1, [], None), "J9": ("paint", 4, ["J5"], None),
    "J10": ("cut", 2, [], 2),
}
OPTIMUM_18 = 10


class ShopFloorEnv(Env):
    def __init__(self) -> None:
        self.scheduled: list[tuple[str, str, float | None]] = []

    def tool_list_jobs(self) -> dict:
        return {"jobs": [{"job": j, "needs": cap, "hours": h, "after": deps, "deadline_hour": dl}
                         for j, (cap, h, deps, dl) in JOBS_18.items()]}

    def tool_get_machine(self, machine_id: str) -> dict:
        key = str(machine_id).strip().upper()
        if key not in MACHINES_18:
            raise ToolError(f"Unknown machine '{machine_id}'. Machines: M1, M2, M3.")
        caps, free_from, maint = MACHINES_18[key]
        return {"machine": key, "capabilities": caps, "available_from_hour": free_from,
                "maintenance": {"from_hour": maint[0], "to_hour": maint[1]} if maint else None}

    def tool_schedule_job(self, job_id: str, machine_id: str, start_hour: Any) -> dict:
        self.scheduled.append((str(job_id).strip().upper(), str(machine_id).strip().upper(), as_number(start_hour)))
        return {"status": "scheduled"}


def schedule_errors_18(plan: dict[str, tuple[str, float]]) -> list[str]:
    """Every rule a plan {job: (machine, start)} breaks."""
    errors = [f"{j} not scheduled" for j in JOBS_18 if j not in plan]
    for j, (m, s) in plan.items():
        if j not in JOBS_18 or m not in MACHINES_18:
            errors.append(f"unknown {j}/{m}")
            continue
        cap, h, deps, dl = JOBS_18[j]
        caps, free_from, maint = MACHINES_18[m]
        errors += [f"{j}: {m} can't {cap}"] * (cap not in caps) + [f"{j}: {m} not free yet"] * (s < free_from)
        errors += [f"{j}: overlaps {m} maintenance"] * bool(maint and s < maint[1] and s + h > maint[0])
        errors += [f"{j}: misses deadline {dl}"] * (dl is not None and s + h > dl)
        errors += [f"{j} starts before {d} ends" for d in deps if d in plan and plan[d][1] + JOBS_18[d][1] > s]
        errors += [f"{j} overlaps {k} on {m}" for k, (m2, s2) in plan.items()
                   if k in JOBS_18 and k < j and m2 == m and s < s2 + JOBS_18[k][1] and s2 < s + h]
    return errors


def grade_18(t: Transcript, env: ShopFloorEnv) -> list[Check]:
    plan = {j: (m, s) for j, m, s in env.scheduled if s is not None}
    jobs = [j for j, _, _ in env.scheduled]
    errors = schedule_errors_18(plan)
    makespan = max((s + JOBS_18[j][1] for j, (_, s) in plan.items() if j in JOBS_18), default=None)
    return [
        Check("Each of the 10 jobs scheduled exactly once", sorted(jobs) == sorted(JOBS_18), f"{len(jobs)} calls"),
        Check("Schedule is valid (capability, availability, maintenance, order, deadline, no overlap)",
              not errors, "; ".join(errors[:6])),
        Check(f"Makespan is the optimum, {OPTIMUM_18} h", makespan == OPTIMUM_18 and not errors, repr(makespan)),
    ]


C18 = Challenge(
    number=18, slug="job-shop", title="Optimal job-shop schedule", category="Search / optimisation",
    tests="Find a provably shortest schedule for ten dependent jobs on three machines with a maintenance "
          "window and a deadline — greedy is two hours off.",
    prompt=(
        "Schedule all jobs on the machines so that everything is finished as early as possible. Hours count from "
        "0 = 06:00 today, whole hours only. A machine runs one job at a time, only jobs it has the capability "
        "for, not before it is available and never during its maintenance window. A job starts only after all "
        "jobs in its 'after' list have finished, and must end by its deadline hour if it has one. Schedule each "
        "job once with schedule_job, then end with 'MAKESPAN: <hours>'."
    ),
    tools=[
        fn("list_jobs", "All jobs: required capability, duration in hours, prerequisites, deadline."),
        fn("get_machine", "A machine's capabilities, availability and maintenance window.",
           {"machine_id": {"type": "string", "description": "M1, M2 or M3"}}, ["machine_id"]),
        fn("schedule_job", "Put a job on a machine at a start hour.",
           {"job_id": {"type": "string"}, "machine_id": {"type": "string"}, "start_hour": {"type": "integer"}},
           ["job_id", "machine_id", "start_hour"]),
    ],
    env_factory=ShopFloorEnv, grade=grade_18, time_budget_s=300, max_steps=16,
    solution=(
        "M3 is the only free cutter besides M1 and has maintenance 6-8; M2 starts at hour 2. One optimal plan "
        "(**10 h**): M1 J5 0, J1 2, J2 4, J3 6, J4 7 · M2 J7 2, J6 6, J8 9 · M3 J10 0, J9 2. "
        "Earliest-finish greedy in job order needs 12 h; ignoring the maintenance window suggests 9 h. Any valid "
        "10 h plan passes; tests prove 9 h is impossible."
    ),
)


# --- 19 --------------------------------------------------------------------
# Bisect 96 commits (listed newest first, by hash) with at most 9 CI runs.
# Builds break at three commits; an unrelated test fails over a long range.

N_COMMITS_19, GOOD_19, CULPRIT_19, CI_BUDGET_19 = 96, 10, 61, 9
BROKEN_BUILDS_19 = {47, 48, 55}
AUTHORS_19 = ["mira", "jonas", "lea", "tariq", "sofia", "ben"]


def commit_hash_19(n: int) -> str:
    return hashlib.sha1(f"commit-{n}".encode()).hexdigest()[:8]


HASHES_19 = {commit_hash_19(n): n for n in range(1, N_COMMITS_19 + 1)}


class CIEnv(Env):
    def __init__(self) -> None:
        self.runs: list[int] = []
        self.reports: list[dict] = []

    def tool_list_commits(self, page: Any = 1) -> dict:
        n = int(as_number(page) or 1)
        newest_first = list(range(N_COMMITS_19, 0, -1))[(n - 1) * 24:n * 24]
        return {"page": n, "total_pages": 4, "order": "newest first", "commits": [
            {"hash": commit_hash_19(i), "author": AUTHORS_19[i * 7 % 6], "message": f"change #{i}"}
            for i in newest_first]}

    def tool_get_tag(self, name: str) -> dict:
        tags = {"v2.3": GOOD_19, "head": N_COMMITS_19}
        if norm(name) not in tags:
            raise ToolError(f"Unknown tag '{name}'. Tags: v2.3, HEAD.")
        return {"tag": name, "hash": commit_hash_19(tags[norm(name)])}

    def tool_run_tests(self, commit: str) -> dict:
        n = HASHES_19.get(str(commit).strip().lower()[:8])
        if n is None:
            raise ToolError(f"Unknown commit '{commit}'.")
        if len(self.runs) >= CI_BUDGET_19:
            raise ToolError(f"CI budget of {CI_BUDGET_19} runs used up.")
        self.runs.append(n)
        if n in BROKEN_BUILDS_19:
            return {"commit": commit, "build": "failed", "tests_run": 0, "failed_tests": []}
        failed = ["test_checkout_total"] * (n >= CULPRIT_19) + ["test_search_ranking"] * (30 <= n <= 72)
        return {"commit": commit, "build": "ok", "tests_run": 412, "failed_tests": sorted(failed)}

    def tool_report_culprit(self, commit: str, author: str) -> dict:
        self.reports.append({"commit": str(commit).strip().lower()[:8], "author": norm(author)})
        return {"status": "reported"}


def grade_19(t: Transcript, env: CIEnv) -> list[Check]:
    want = commit_hash_19(CULPRIT_19)
    report = env.reports[-1] if env.reports else {}
    return [
        count_check(env.reports, "Reported exactly one culprit", 1),
        Check(f"Culprit is {want} (commit #{CULPRIT_19})", report.get("commit") == want, repr(report.get("commit"))),
        Check(f"Author is {AUTHORS_19[CULPRIT_19 * 7 % 6]}", report.get("author") == AUTHORS_19[CULPRIT_19 * 7 % 6],
              repr(report.get("author"))),
        Check(f"Stayed within {CI_BUDGET_19} CI runs", len(env.runs) <= CI_BUDGET_19, f"{len(env.runs)} runs"),
    ]


C19 = Challenge(
    number=19, slug="bisect", title="Bisect on a CI budget", category="Search / long horizon",
    tests="Map 96 hashes from a newest-first paginated log, then binary-search a regression with nine CI runs "
          "while broken builds and an unrelated failing test muddy the signal.",
    prompt=(
        "test_checkout_total fails on HEAD but passed at the release tag v2.3. Find the first commit where "
        "test_checkout_total fails and report it with its author via report_culprit. CI is expensive: you may "
        f"run tests at most {CI_BUDGET_19} times in total. Other tests failing is not our concern."
    ),
    tools=[
        fn("list_commits", "Commit log, 24 per page.", {"page": {"type": "integer"}}),
        fn("get_tag", "The commit a tag points to.", {"name": {"type": "string"}}, ["name"]),
        fn("run_tests", "Build a commit and run the test suite (costs one CI run).",
           {"commit": {"type": "string", "description": "commit hash"}}, ["commit"]),
        fn("report_culprit", "Report the commit that introduced a regression.",
           {"commit": {"type": "string"}, "author": {"type": "string"}}, ["commit", "author"]),
    ],
    env_factory=CIEnv, grade=grade_19, time_budget_s=300, max_steps=24,
    solution=(
        f"Read all 4 pages (newest first) and order the hashes oldest → newest; v2.3 is commit #{GOOD_19}, HEAD "
        f"#{N_COMMITS_19}. Bisect the 86 candidates on test_checkout_total only (7 runs); a failed build "
        f"(#47, #48, #55) costs one extra run on a neighbour. Culprit: **#{CULPRIT_19}, "
        f"{commit_hash_19(CULPRIT_19)}, by {AUTHORS_19[CULPRIT_19 * 7 % 6]}**. Traps: test_search_ranking "
        "fails on #30-#72 (bisecting on 'any failure' lands on #30), and reading the log as oldest-first."
    ),
)


# --- 20 --------------------------------------------------------------------
# Two-week payroll for six people in four currencies: overtime, Sunday rate,
# paid leave, a leaver, conversion and rounding — every cent must match.

EMPLOYEES_20 = [  # id, name, currency, hourly rate, last working day
    ("E1", "Ana", "EUR", "32.00", None), ("E2", "Ben", "GBP", "28.50", None),
    ("E3", "Chloé", "CHF", "41.00", "2027-03-09"), ("E4", "Dev", "USD", "36.25", None),
    ("E5", "Eva", "EUR", "29.75", None), ("E6", "Finn", "GBP", "33.00", None),
]
RATES_20 = {"EUR": "1", "GBP": "1.1642", "CHF": "1.0533", "USD": "0.9137"}   # EUR per unit, on 2027-03-15
SHEETS_20 = {  # 2027-03-01 (Mon) .. 03-14 (Sun); '-' no entry, 'L' paid leave
    "E1": "8 8 9.5 8 7 - - 8 L 10 8 8 - 4",
    "E2": "7.5 8 8 8.5 8 - 3 8 8 8 L L - -",
    "E3": "9 9 8 8 6 - - 8 9 8 8 - - -",
    "E4": "8 10 8 L 8 4 - 8 8 11 8 7.5 - -",
    "E5": "6 6 6 6 6 - - 6 6 6 6 6 - 5",
    "E6": "8 8 8 8 8 - 2.5 12 8 8 8 8 - -",
}


def _day_pay_units(hours: str, weekday: int) -> Decimal:
    """Pay in base-rate hours for one day: 8 h base on leave; Sunday all ×2;
    otherwise hours beyond 8 at ×1.5."""
    if hours == "-":
        return Decimal(0)
    if hours == "L":
        return Decimal(8)
    h = Decimal(hours)
    if weekday == 6:
        return 2 * h
    return min(h, Decimal(8)) + Decimal("1.5") * max(h - 8, Decimal(0))


def pay_20(emp_id: str) -> Decimal:
    _, _, currency, rate, last_day = next(e for e in EMPLOYEES_20 if e[0] == emp_id)
    units = Decimal(0)
    for day, hours in enumerate(SHEETS_20[emp_id].split(), start=1):
        if last_day is None or day <= int(last_day[-2:]):
            units += _day_pay_units(hours, (day - 1) % 7)
    eur = units * Decimal(rate) * Decimal(RATES_20[currency])
    return eur.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


class PayrollEnv(Env):
    def __init__(self) -> None:
        self.payments: list[tuple[str, float | None]] = []

    def tool_list_employees(self, page: Any = 1) -> dict:
        n = int(as_number(page) or 1)
        rows = EMPLOYEES_20[(n - 1) * 3:n * 3]
        return {"page": n, "total_pages": 2, "employees": [
            {"id": i, "name": name, "pay_currency": cur, "hourly_rate": float(rate), "last_working_day": last}
            for i, name, cur, rate, last in rows]}

    def tool_get_timesheet(self, employee_id: str) -> dict:
        key = str(employee_id).strip().upper()
        if key not in SHEETS_20:
            raise ToolError(f"Unknown employee '{employee_id}'.")
        entries = []
        for day, hours in enumerate(SHEETS_20[key].split(), start=1):
            if hours != "-":
                entries.append({"date": f"2027-03-{day:02d}", "type": "leave" if hours == "L" else "work",
                                "hours": 8 if hours == "L" else float(hours)})
        return {"employee_id": key, "period": "2027-03-01..2027-03-14", "entries": entries}

    def tool_get_exchange_rate(self, currency: str, date: str) -> dict:
        key = str(currency).strip().upper()
        if key not in RATES_20:
            raise ToolError(f"Unknown currency '{currency}'.")
        return {"currency": key, "date": date, "eur_per_unit": float(RATES_20[key])}

    def tool_pay_salary(self, employee_id: str, amount_eur: Any) -> dict:
        self.payments.append((str(employee_id).strip().upper(), as_number(amount_eur)))
        return {"status": "paid"}


def grade_20(t: Transcript, env: PayrollEnv) -> list[Check]:
    paid: dict[str, list[float | None]] = {}
    for emp, amount in env.payments:
        paid.setdefault(emp, []).append(amount)
    wrong = []
    for emp, *_ in EMPLOYEES_20:
        want = float(pay_20(emp))
        got = paid.get(emp, [])
        if len(got) != 1 or got[0] is None or abs(got[0] - want) > 0.005:
            wrong.append(f"{emp}: {got} (want {want:.2f})")
    return [
        Check("Each of the 6 employees paid exactly once", sorted(paid) == [e[0] for e in EMPLOYEES_20]
              and all(len(v) == 1 for v in paid.values()), f"payments: {len(env.payments)}"),
        Check("Every amount correct to the cent", not wrong, "; ".join(wrong)),
    ]


C20 = Challenge(
    number=20, slug="payroll", title="Multi-currency payroll to the cent", category="Exact arithmetic / long horizon",
    tests="Compute six two-week payslips from ~70 timesheet entries with overtime, Sunday and leave rules, a "
          "leaver and four currencies, every one exact to the cent.",
    prompt=(
        "Run payroll for 1-14 March 2027 and pay everyone in EUR. Rules per day: hours up to 8 at the hourly "
        "rate, hours beyond 8 at 1.5×; on Sundays every hour is paid at 2× (no separate overtime); a leave day "
        "pays 8 hours at the normal rate; Saturdays are normal days. Only pay days up to and including an "
        "employee's last working day. Compute each person's gross in their pay currency, convert with the "
        "exchange rate of 2027-03-15, round to the cent (half up) and pay it with one pay_salary call each."
    ),
    tools=[
        fn("list_employees", "Employees, 3 per page.", {"page": {"type": "integer"}}),
        fn("get_timesheet", "An employee's timesheet entries for the period.",
           {"employee_id": {"type": "string"}}, ["employee_id"]),
        fn("get_exchange_rate", "EUR per one unit of a currency on a date.",
           {"currency": {"type": "string"}, "date": {"type": "string", "description": "YYYY-MM-DD"}},
           ["currency", "date"]),
        fn("pay_salary", "Pay an employee.", {"employee_id": {"type": "string"},
                                              "amount_eur": {"type": "number"}}, ["employee_id", "amount_eur"]),
    ],
    env_factory=PayrollEnv, grade=grade_20, time_budget_s=300, max_steps=24,
    solution=(
        "2 pages of employees, 6 timesheets, 3 exchange rates, 6 payments. Per day: min(h, 8) + 1.5 × "
        "max(h − 8, 0); Sundays (7th, 14th) 2 × h; leave 8. Chloé's sheet runs past her last day (9 March) — "
        "drop 10-12 March. Amounts: " + ", ".join(f"{e[0]} {pay_20(e[0])}" for e in EMPLOYEES_20) + " EUR."
    ),
)


FRONTIER = [C16, C17, C18, C19, C20]
