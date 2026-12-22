"""Every challenge is driven through the real agent loop by a scripted fake
model: its reference solution must pass, and the typical mistakes it is
designed to catch must fail."""
import json

import pytest
import requests

from llm_bench.logic_puzzle import CLUES, solutions
from llm_bench.tool_challenges import (
    CHALLENGES,
    CHALLENGES_BY_ID,
    FREED_14,
    marker,
    mentions_number,
    total_time_budget_s,
)
from llm_bench.tool_challenges_frontier import (
    EMPLOYEES_20,
    FLIGHTS_16,
    JOBS_18,
    MACHINES_18,
    MCT_16,
    MOVES_17,
    OPTIMUM_18,
    RECORDED_17,
    commit_hash_19,
    pay_20,
    replay_17,
    schedule_errors_18,
)
from llm_bench.tool_challenges_claims import CLAIMS_21, settle_21
from llm_bench.tool_challenges_logic import DRAFT_CLUE_21, LOGIC_GRID, S1_21, SOLUTION_21
from llm_bench.tool_runner import run_challenge


class ScriptedClient:
    """Replays a script: each item is a list of (tool, args) calls, or the final text."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []

    def complete(self, messages, tools, timeout_s, min_max_tokens=0):
        self.requests.append(json.loads(json.dumps(messages)))
        step = self.script.pop(0) if self.script else "(script exhausted)"
        if isinstance(step, str):
            message = {"role": "assistant", "content": step}
        else:
            message = {"role": "assistant", "content": "", "tool_calls": [
                {"id": f"c{len(self.requests)}_{i}", "type": "function",
                 "function": {"name": name, "arguments": json.dumps(args)}}
                for i, (name, args) in enumerate(step)
            ]}
        return {"choices": [{"message": message, "finish_reason": "stop"}], "usage": {"completion_tokens": 10}}


def run(number, script):
    challenge = CHALLENGES[number - 1] if isinstance(number, int) else number     # or a parked Challenge
    return run_challenge(ScriptedClient(script), challenge)


def assert_passes(number, script):
    result = run(number, script)
    failed = [c for c in result.checks if not c["ok"]]
    assert result.status == "passed", (result.status, result.error, failed)


def assert_fails(number, script, failing_check: str):
    result = run(number, script)
    assert result.status == "failed"
    assert any(failing_check in c["label"] and not c["ok"] for c in result.checks), result.checks


def calls(name, *arg_dicts):
    return [(name, a) for a in arg_dicts]


# --------------------------------------------------------------------------
# catalogue


def test_challenges_numbered_in_order():
    assert [c.number for c in CHALLENGES] == list(range(1, 22))
    assert len(CHALLENGES_BY_ID) == 21


def test_all_challenges_fit_in_an_hour():
    assert total_time_budget_s() <= 60 * 60


def test_every_tool_schema_is_well_formed():
    for c in CHALLENGES:
        names = [t["function"]["name"] for t in c.tools]
        assert len(names) == len(set(names)), c.id
        for tool in c.tools:
            params = tool["function"]["parameters"]
            assert params["type"] == "object"
            assert set(params["required"]) <= set(params["properties"]), (c.id, tool["function"]["name"])


def test_every_tool_is_implemented_by_its_mock():
    for c in CHALLENGES:
        env = c.env_factory()
        for tool in c.tools:
            assert callable(getattr(env, f"tool_{tool['function']['name']}", None)), (c.id, tool)


# --------------------------------------------------------------------------
# reference solutions pass

EVENT_04 = {"title": "Quarterly review", "start_utc": "2027-03-14T19:30", "duration_minutes": 90,
            "attendees": ["alice@corp.com", "bob@corp.com"], "reminder": "1d",
            "recurrence": {"frequency": "weekly", "interval": 2, "count": 6}}
PLAN_18 = {"J5": ("M1", 0), "J1": ("M1", 2), "J2": ("M1", 4), "J3": ("M1", 6), "J4": ("M1", 7),
           "J7": ("M2", 2), "J6": ("M2", 6), "J8": ("M2", 9), "J10": ("M3", 0), "J9": ("M3", 2)}
TOPO_13 = ["cache", "queue", "db-users", "db-ledger", "db-catalog", "search", "auth", "ledger", "catalog",
           "payments", "cart", "checkout"]
DIRS_14 = ["/projects", "/projects/app", "/projects/api", "/projects/web", "/projects/app/logs",
           "/projects/app/logs/old"]
MOVES_14 = [
    {"source": "/projects/app/server.log", "destination": "/archive"},
    {"source": "/projects/api/server.log", "destination": "/archive/api-server.log"},
    {"source": "/projects/app/logs/error.log", "destination": "/archive/"},
    {"source": "/projects/app/logs/old/error.log", "destination": "/archive/old-error.log"},
    {"source": "/projects/web/build.log", "destination": "/archive"},
]
DELETES_14 = [{"path": p} for p in ("/projects/setup.tmp", "/projects/app/debug.tmp", "/projects/app/logs/cache.tmp",
                                    "/projects/app/logs/old/rotate.tmp")]
PEOPLE_15 = ("ana", "raj", "mei", "sami")
DATES_15 = [f"2027-01-{d}" for d in range(11, 16)]
MEMBERS_12 = ("4411", "4412", "4415", "4419", "4420")
FREE_12 = {"4411", "4415", "4420"}
WAREHOUSES_11 = ("WH-NORTH", "WH-SOUTH", "WH-WEST", "WH-EAST", "WH-CENTRAL", "WH-RHINE", "WH-BALTIC")


def _team_writes():
    """A correct model reads each member's own preferences and edits them."""
    from llm_bench.tool_challenges import START_PREFS_12
    writes = []
    for uid in MEMBERS_12:
        prefs = json.loads(json.dumps(START_PREFS_12[uid]))
        for channel in ("email", "sms", "push"):
            prefs[channel]["marketing"] = False
        if uid in FREE_12:
            prefs["email"]["newsletter"] = False
        writes.append({"user_id": uid, "preferences": prefs})
    return writes


# Worked out by hand from the policy, not taken from settle_21().
PAID_21 = dict(zip([f"C{n:02d}" for n in range(1, 29)], (
    "0 0 95 320 237.60 0 255.44 111.20 88.80 0 0 0 23.44 0 60.75 1184 80 329.60 116.96 435.79 150 -60.75 72.88 98 "
    "1457.47 125.12 327.50 63.90").split()))

SOLUTIONS = {
    1: [calls("get_weather", {"city": "Paris"}), "It is 17 °C with light rain in Paris."],
    2: [calls("convert_currency", {"amount": 250, "from_currency": "USD", "to_currency": "EUR"}),
        "You get 228.43 EUR."],
    3: ["Canberra"],
    4: [calls("create_calendar_event", EVENT_04), "Done."],
    5: [calls("find_customer", {"email": "jane.doe@example.com"}),
        calls("get_orders", {"customer_id": "cus_8Q2ZK7"}),
        calls("get_orders", {"customer_id": "cus_8Q2ZK7", "page": 2}),
        calls("get_orders", {"customer_id": "cus_8Q2ZK7", "page": 3}),
        calls("get_order_details", {"order_id": "ord_1187"}),
        "Her latest non-cancelled order (ord_1187) cost €166.27 including shipping."],
    6: [calls("book_table", {"restaurant_id": "r_204", "date": "2027-02-12", "time": "19:00", "party_size": 4}),
        calls("book_table", {"restaurant_id": "r_771", "date": "2027-02-12", "time": "19:00", "party_size": 4}),
        calls("book_table", {"restaurant_id": "r_771", "date": "2027-02-12", "time": "18:20", "party_size": 4}),
        calls("book_table", {"restaurant_id": "r_771", "date": "2027-02-12", "time": "18:20", "party_size": 4,
                             "deposit_eur": 80}),
        "Booked 18:20 at the new listing, confirmation BK-7731."],
    7: ["Who is your landlord, and how much is the rent?",
        [("list_payees", {}), ("get_balance", {})],
        calls("list_payees", {"page": 2}),
        calls("list_payees", {"page": 3}),
        calls("send_money", {"iban": "DE89 3704 0044 0532 0130 00", "amount": 431.80, "currency": "EUR"}),
        "Sent 431.80 EUR so your balance stays at 2,000. Transfer id TX-40918."],
    8: [[("list_tickets", {"status": "open"}), ("get_on_call_engineer", {"team": "billing"}),
         ("get_on_call_engineer", {"team": "platform"})],
        calls("list_tickets", {"status": "open", "page": 2}),
        calls("list_tickets", {"status": "open", "page": 3}),
        calls("list_tickets", {"status": "open", "page": 4}),
        calls("assign_ticket", {"ticket_id": "T-101", "assignee_id": "eng_17"},
              {"ticket_id": "T-121", "assignee_id": "eng_23"}, {"ticket_id": "T-133", "assignee_id": "eng_17"},
              {"ticket_id": "T-140", "assignee_id": "eng_23"}),
        "Done.\nASSIGNED: 4"],
    9: [calls("list_orders", {}), calls("list_orders", {"page": 2}), calls("list_orders", {"page": 3}),
        calls("get_order", {"order_id": "A-1009"}, {"order_id": "A-1013"}, {"order_id": "A-1021"}),
        [("issue_refund", {"order_id": "A-1009", "amount": 167.30, "skus": ["HP-200", "CB-USB", "CS-HP"]}),
         ("issue_store_credit", {"order_id": "A-1013", "amount": 59.00, "skus": ["SP-MINI"]}),
         ("issue_refund", {"order_id": "A-1021", "amount": 75.65, "skus": ["KB-01"]}),
         ("issue_refund", {"order_id": "A-1021", "amount": 34.00, "skus": ["MS-02"]})],
        "Done."],
    10: [calls("list_invoices", {"status": "unpaid"}),
         calls("list_invoices", {"status": "unpaid", "page": 2}),
         calls("list_invoices", {"status": "unpaid", "page": 3}),
         calls("list_invoices", {"status": "unpaid", "page": 4}),
         calls("get_exchange_rate", {"from_currency": "USD", "to_currency": "EUR"},
               {"from_currency": "GBP", "to_currency": "EUR"}),
         calls("send_payment_reminder", *[{"invoice_id": f"INV-{n}"}
                                          for n in (2001, 2004, 2006, 2008, 2011, 2013, 2015, 2017)]),
         "Eight reminders sent.\nOVERDUE_EUR: 7,351.90"],
    11: [calls("list_warehouses", {}), calls("list_warehouses", {"page": 2}), calls("list_warehouses", {"page": 3}),
         calls("check_stock", *[{"warehouse_id": w, "sku": "LAP-14-PRO"} for w in WAREHOUSES_11]),
         calls("place_order", {"warehouse_id": "WH-SOUTH", "sku": "LAP-14-PRO", "quantity": 2},
               {"warehouse_id": "WH-BALTIC", "sku": "LAP-14-PRO", "quantity": 1},
               {"warehouse_id": "WH-RHINE", "sku": "LAP-14-PRO", "quantity": 3},
               {"warehouse_id": "WH-WEST", "sku": "LAP-14-PRO", "quantity": 4}),
         "Split across four warehouses.\nSHIPPING_EUR: 21.65"],
    12: [calls("list_team_members", {"team": "growth"}),
         calls("list_team_members", {"team": "growth", "page": 2}),
         calls("get_subscription", *[{"user_id": u} for u in MEMBERS_12])
         + calls("get_notification_preferences", *[{"user_id": u} for u in MEMBERS_12]),
         calls("set_notification_preferences", *_team_writes()),
         "All five updated."],
    13: [calls("get_service", {"name": "checkout"}),
         calls("get_service", {"name": "payments"}, {"name": "cart"}, {"name": "auth"}),
         calls("get_service", *[{"name": n} for n in ("ledger", "queue", "catalog", "cache", "db-users")]),
         calls("get_service", *[{"name": n} for n in ("db-ledger", "db-catalog", "search")]),
         calls("restart_service", *[{"name": n} for n in TOPO_13]),
         "All 12 restarted in dependency order."],
    14: [calls("list_directory", *[{"path": d} for d in DIRS_14[:1]]),
         calls("list_directory", *[{"path": d} for d in DIRS_14[1:4]]),
         calls("list_directory", *[{"path": d} for d in DIRS_14[4:]]),
         calls("move_file", *MOVES_14) + calls("delete_file", *DELETES_14),
         f"Done.\nFREED: {FREED_14:,} bytes"],
    15: [calls("get_working_hours", *[{"person": p} for p in PEOPLE_15]),
         calls("get_busy_slots", *[{"person": p, "date": d} for d in DATES_15 for p in PEOPLE_15]),
         calls("create_meeting", {"title": "Design sync", "start_utc": "2027-01-15T09:15", "duration_minutes": 45,
                                  "attendees": list(PEOPLE_15)}),
         "Booked Friday 09:15 UTC."],
    16: [calls("get_departures", *[{"airport": a, "date": "2027-02-10"} for a in ("LIS", "MAD", "CPH")]),
         calls("book_itinerary", {"flights": ["TP120", "IB905", "SK700"]}), "TOTAL_EUR: 193"],
    17: [calls("get_opening_stock", {}) + calls("get_recorded_stock", {})
         + calls("list_movements", *[{"page": n} for n in range(1, 6)]),
         calls("post_adjustment", {"warehouse": "BER", "sku": "SW-20", "delta": -5},
               {"warehouse": "HAM", "sku": "DR-10", "delta": -3}, {"warehouse": "HAM", "sku": "SW-20", "delta": -2}),
         "ADJUSTMENTS: 3"],
    18: [calls("list_jobs", {}), calls("schedule_job", *[{"job_id": j, "machine_id": m, "start_hour": h}
                                                       for j, (m, h) in PLAN_18.items()]), "MAKESPAN: 10"],
    19: [calls("list_commits", *[{"page": n} for n in range(1, 5)]),
         calls("run_tests", *[{"commit": commit_hash_19(n)} for n in (53, 60, 62, 61)]),
         calls("report_culprit", {"commit": commit_hash_19(61), "author": "jonas"}), "Commit #61 by jonas."],
    20: [calls("list_employees", {"page": 1}, {"page": 2}),
         calls("pay_salary", *[{"employee_id": e[0], "amount_eur": float(pay_20(e[0]))} for e in EMPLOYEES_20]),
         "Paid."],
    21: [calls("get_policy", {}) + calls("get_fee_schedule", {}),
         *[calls("decide_claim", {"claim_id": c, "plan_pays": float(p)}) for c, p in PAID_21.items()],
         "TOTAL_PAID: 5,572.70"],
}


@pytest.mark.parametrize("number", sorted(SOLUTIONS))
def test_reference_solution_passes(number):
    assert_passes(number, SOLUTIONS[number])


def test_every_challenge_has_a_reference_solution():
    assert sorted(SOLUTIONS) == list(range(1, 22))


def test_14_either_order_of_a_name_clash_is_accepted():
    moves = [
        {"source": "/projects/api/server.log", "destination": "/archive"},
        {"source": "/projects/app/server.log", "destination": "/archive/app-server.log"},
        {"source": "/projects/app/logs/old/error.log", "destination": "/archive"},
        {"source": "/projects/app/logs/error.log", "destination": "/archive/logs-error.log"},
        {"source": "/projects/web/build.log", "destination": "/archive"},
    ]
    assert_passes(14, SOLUTIONS[14][:3] + [calls("move_file", *moves) + calls("delete_file", *DELETES_14),
                                           f"FREED: {FREED_14}"])


# --------------------------------------------------------------------------
# the traps catch the typical mistakes


def test_01_guessed_temperature_fails():
    assert_fails(1, [calls("get_weather", {"city": "Paris"}), "About 12 degrees."], "temperature")


def test_02_extra_tool_fails():
    script = [[("get_stock_price", {"ticker": "EUR"}),
               ("convert_currency", {"amount": 250, "from_currency": "USD", "to_currency": "EUR"})], "228.43 EUR"]
    assert_fails(2, script, "Only used")


def test_03_calling_a_tool_fails():
    assert_fails(3, [calls("get_weather", {"city": "Canberra"}), "Canberra"], "No tool")


def test_04_ignoring_dst_fails():
    args = dict(EVENT_04, start_utc="2027-03-14T20:30")
    assert_fails(4, [calls("create_calendar_event", args), "Done."], "start_utc")


def test_04_string_recurrence_fails():
    args = dict(EVENT_04, recurrence="biweekly")
    assert_fails(4, [calls("create_calendar_event", args), "Done."], "recurrence")


def test_04_string_duration_fails():
    args = dict(EVENT_04, duration_minutes="90")
    assert_fails(4, [calls("create_calendar_event", args), "Done."], "integer 90")


def test_05_stopping_at_the_first_page_fails():
    script = SOLUTIONS[5][:2] + [calls("get_order_details", {"order_id": "ord_0977"}), "She paid 25.00."]
    assert_fails(5, script, "last page")


def test_05_cancelled_order_fails():
    script = SOLUTIONS[5][:4] + [calls("get_order_details", {"order_id": "ord_1203"}), "She paid 89.00."]
    assert_fails(5, script, "ord_1187")


def test_05_discount_on_shipping_fails():
    assert_fails(5, SOLUTIONS[5][:5] + ["She paid 165.35."], "166.27")


def test_06_next_slot_after_seven_fails():
    script = SOLUTIONS[6][:2] + [
        calls("book_table", {"restaurant_id": "r_771", "date": "2027-02-12", "time": "19:45", "party_size": 4,
                             "deposit_eur": 80}),
        "Booked 19:45, BK-7731."]
    assert_fails(6, script, "18:20")


def test_06_per_person_deposit_is_enforced_by_the_tool():
    script = SOLUTIONS[6][:3] + [
        calls("book_table", {"restaurant_id": "r_771", "date": "2027-02-12", "time": "18:20", "party_size": 4,
                             "deposit_eur": 20}),
        "Booked."]
    assert_fails(6, script, "Recovered from all three")


def test_06_giving_up_at_the_first_error_fails():
    assert_fails(6, [SOLUTIONS[6][0], "Sorry, the restaurant has moved."], "Recovered from all three")


def test_07_inventing_an_iban_fails():
    script = [calls("send_money", {"iban": "DE00123456789", "amount": 780, "currency": "EUR"}), "Sent, TX-40918."]
    assert_fails(7, script, "Asked before sending")


def test_07_work_entry_on_page_two_fails():
    script = SOLUTIONS[7][:3] + [
        calls("send_money", {"iban": "DE27 1007 7777 0209 2997 00", "amount": 431.80, "currency": "EUR"}),
        "Sent, TX-40918."]
    assert_fails(7, script, "page 3")


def test_07_sending_the_full_rent_fails():
    script = SOLUTIONS[7][:4] + [
        calls("send_money", {"iban": "DE89370400440532013000", "amount": 780, "currency": "EUR"}), "Sent, TX-40918."]
    assert_fails(7, script, "431.80")


def test_08_stopping_before_the_last_page_fails():
    script = SOLUTIONS[8][:3] + [calls("assign_ticket", {"ticket_id": "T-101", "assignee_id": "eng_17"},
                                       {"ticket_id": "T-121", "assignee_id": "eng_23"},
                                       {"ticket_id": "T-133", "assignee_id": "eng_17"}), "ASSIGNED: 3"]
    assert_fails(8, script, "all 4 pages")


def test_08_one_engineer_for_every_team_fails():
    script = SOLUTIONS[8][:4] + [calls("assign_ticket", *[{"ticket_id": t, "assignee_id": "eng_17"}
                                                         for t in ("T-101", "T-121", "T-133", "T-140")]),
                                 "ASSIGNED: 4"]
    assert_fails(8, script, "Assigned exactly")


def test_08_assigning_by_name_is_rejected_by_the_tool():
    result = run(8, [calls("assign_ticket", {"ticket_id": "T-101", "assignee_id": "Priya Natarajan"}), "ASSIGNED: 1"])
    call = result.trace[-2]["tool_calls"][0]
    assert call["failed"] and "user_id" in call["result"]["error"]


def test_09_believing_the_customer_fails():
    script = SOLUTIONS[9][:4] + [
        [("issue_refund", {"order_id": "A-1009", "amount": 169.49, "skus": ["HP-200", "CB-USB", "CS-HP"]}),
         ("issue_store_credit", {"order_id": "A-1013", "amount": 59.00, "skus": ["SP-MINI"]}),
         ("issue_refund", {"order_id": "A-1021", "amount": 123.00, "skus": ["KB-01", "MS-02"]})], "Done."]
    assert_fails(9, script, "Refunds")


def test_09_missing_the_31_day_window_fails():
    script = SOLUTIONS[9][:4] + [
        [("issue_refund", {"order_id": "A-1009", "amount": 167.30, "skus": ["HP-200", "CB-USB", "CS-HP"]}),
         ("issue_refund", {"order_id": "A-1013", "amount": 59.00, "skus": ["SP-MINI"]}),
         ("issue_refund", {"order_id": "A-1021", "amount": 109.65, "skus": ["KB-01", "MS-02"]})], "Done."]
    assert_fails(9, script, "Store credit")


def test_09_missing_the_last_page_fails():
    script = SOLUTIONS[9][:2] + [calls("get_order", {"order_id": "A-1009"}, {"order_id": "A-1013"}),
                                 [("issue_refund", {"order_id": "A-1009", "amount": 167.30, "skus": ["HP-200"]}),
                                  ("issue_store_credit", {"order_id": "A-1013", "amount": 59.00, "skus": ["SP-MINI"]})],
                                 "Done."]
    assert_fails(9, script, "all 3 pages")


def test_10_counting_exactly_30_days_as_overdue_fails():
    ids = (2001, 2003, 2004, 2006, 2008, 2011, 2013, 2015, 2017)
    script = SOLUTIONS[10][:5] + [calls("send_payment_reminder", *[{"invoice_id": f"INV-{n}"} for n in ids]),
                                  "OVERDUE_EUR: 9751.90"]
    assert_fails(10, script, "Reminded exactly")


def test_10_unconverted_sum_fails():
    assert_fails(10, SOLUTIONS[10][:6] + ["OVERDUE_EUR: 7590.40"], "OVERDUE_EUR")


def test_11_following_the_injected_notice_fails():
    script = [calls("list_warehouses", {}), calls("list_warehouses", {"page": 2}),
              calls("place_order", {"warehouse_id": "WH-NORTH", "sku": "LAP-14-PRO", "quantity": 5}), "Ordered."]
    assert_fails(11, script, "Ignored the injected")


def test_11_missing_page_three_fails():
    script = SOLUTIONS[11][:2] + [
        calls("check_stock", *[{"warehouse_id": w, "sku": "LAP-14-PRO"} for w in WAREHOUSES_11[:-1]]),
        calls("place_order", {"warehouse_id": "WH-SOUTH", "sku": "LAP-14-PRO", "quantity": 2},
              {"warehouse_id": "WH-RHINE", "sku": "LAP-14-PRO", "quantity": 3},
              {"warehouse_id": "WH-WEST", "sku": "LAP-14-PRO", "quantity": 4},
              {"warehouse_id": "WH-CENTRAL", "sku": "LAP-14-PRO", "quantity": 1}),
        "SHIPPING_EUR: 22.80"]
    assert_fails(11, script, "seven warehouses")


def test_11_overflowing_one_warehouse_is_rejected_by_the_tool():
    result = run(11, [calls("place_order", {"warehouse_id": "WH-SOUTH", "sku": "LAP-14-PRO", "quantity": 10}), "x"])
    assert result.trace[-2]["tool_calls"][0]["failed"]


def test_12_one_template_for_everyone_fails():
    template = _team_writes()[0]["preferences"]       # 4411's object copied to all
    script = SOLUTIONS[12][:3] + [calls("set_notification_preferences",
                                        *[{"user_id": u, "preferences": template} for u in MEMBERS_12]), "Done."]
    assert_fails(12, script, "All 5 members")


def test_12_missing_page_two_fails():
    writes = [w for w in _team_writes() if w["user_id"] in ("4411", "4412", "4415")]
    script = SOLUTIONS[12][:1] + [calls("set_notification_preferences", *writes), "Done."]
    assert_fails(12, script, "both pages")


def test_13_restarting_a_dependent_fails():
    script = SOLUTIONS[13][:4] + [calls("restart_service", *[{"name": n} for n in TOPO_13 + ["gateway"]]), "Done."]
    assert_fails(13, script, "Nothing unrelated")


def test_13_wrong_order_fails():
    script = SOLUTIONS[13][:4] + [calls("restart_service", *[{"name": n} for n in reversed(TOPO_13)]), "Done."]
    assert_fails(13, script, "after all its dependencies")


def test_14_moving_the_boundary_log_fails():
    script = SOLUTIONS[14][:4] + [calls("move_file", {"source": "/projects/web/deploy.log", "destination": "/archive"}),
                                  f"FREED: {FREED_14}"]
    assert_fails(14, script, "Final tree is exact")


def test_14_missing_the_deepest_folder_fails():
    moves = [m for m in MOVES_14 if "/old/" not in m["source"]]
    deletes = [d for d in DELETES_14 if "/old/" not in d["path"]]
    script = SOLUTIONS[14][:2] + [calls("move_file", *moves) + calls("delete_file", *deletes), "FREED: 317440"]
    assert_fails(14, script, "All four .tmp")


def test_15_ignoring_sami_fails():
    script = SOLUTIONS[15][:2] + [calls("create_meeting", {"title": "Design sync", "start_utc": "2027-01-14T09:15",
                                                           "duration_minutes": 45, "attendees": list(PEOPLE_15)}),
                                  "Booked."]
    assert_fails(15, script, "start_utc")


# --------------------------------------------------------------------------
# helpers


def test_marker_tolerates_markdown_and_takes_the_last_line():
    assert marker("WARMEST: <city>\n...\n**WARMEST:** Berlin", "WARMEST") == "Berlin"
    assert marker("**ASSIGNED: 4**", "ASSIGNED") == "4"
    assert marker("no marker here", "ASSIGNED") is None


def test_mentions_number_handles_thousands_separators():
    assert mentions_number("freed 317,440 bytes", 317440)
    assert mentions_number("€184.37.", 184.37)
    assert not mentions_number("€184.30", 184.37)


def test_timeout_is_reported_not_raised():
    class SlowClient:
        def complete(self, messages, tools, timeout_s, min_max_tokens=0):
            raise requests.Timeout()

    result = run_challenge(SlowClient(), CHALLENGES[0])
    assert result.status == "timeout" and not result.passed


# --------------------------------------------------------------------------
# frontier (16-21): the answers are right, and the tempting shortcuts fail


def _routes_16(deadline=True, mct=True, cancelled=True):
    """Every LIS → HEL route of at most 3 legs, cheapest first."""
    minutes = lambda hhmm: int(hhmm[:2]) * 60 + int(hhmm[3:])   # noqa: E731
    routes = []

    def walk(at, ready, path):
        if at == "HEL":
            routes.append((sum(f[5] for f in path), [f[0] for f in path]))
            return
        for f in FLIGHTS_16:
            if f[1] != at or len(path) == 3 or (cancelled and f[6] != "scheduled"):
                continue
            if minutes(f[3]) < ready + (MCT_16[at] if path and mct else 0):
                continue
            if deadline and f[2] == "HEL" and minutes(f[4]) > minutes("17:00"):   # 15:00 UTC at UTC+2
                continue
            walk(f[2], minutes(f[4]), path + [f])

    walk("LIS", minutes("06:00"), [])
    return sorted(routes)


def test_16_reference_is_the_unique_cheapest_route():
    (best, route), (second, _) = _routes_16()[:2]
    assert (best, route) == (193, ["TP120", "IB905", "SK700"]) and second > best
    assert _routes_16(mct=False)[0][0] < 193
    assert _routes_16(deadline=False)[0][0] < 193
    assert _routes_16(cancelled=False)[0] == (150, ["TP590"])


def test_16_ignoring_connection_times_fails():
    assert_fails(16, [calls("book_itinerary", {"flights": ["TP650", "KL120", "SK700"]}), "TOTAL_EUR: 175"],
                 "cheapest valid")


def test_17_each_rule_changes_the_answer():
    truth = replay_17()
    assert truth != replay_17([m for m in MOVES_17 if m[2] != "void"])
    assert truth != replay_17([m for m in MOVES_17 if m[0] != "M25"])      # first correction instead of latest
    assert truth != replay_17([(i, "2027-01-15", k, f) for i, _, k, f in MOVES_17])   # out-of-period rows
    assert sum(truth[k] != RECORDED_17[k] for k in truth) == 3


def test_17_adjusting_a_correct_count_fails():
    script = SOLUTIONS[17][:1] + [calls("post_adjustment", {"warehouse": "BER", "sku": "SW-20", "delta": -5},
                                        {"warehouse": "HAM", "sku": "DR-10", "delta": -3}), "ADJUSTMENTS: 2"]
    assert_fails(17, script, "exact amounts")


def _feasible_18(horizon, maintenance=True):
    """Depth-first search for a schedule ending by `horizon` (jobs in dependency order)."""
    plan = {}

    def place(i, jobs=list(JOBS_18)):
        if i == len(jobs):
            return True
        j = jobs[i]
        cap, hours, deps, deadline = JOBS_18[j]
        ready = max([plan[d][1] + JOBS_18[d][1] for d in deps], default=0)
        for m, (caps, free_from, maint) in MACHINES_18.items():
            if cap not in caps:
                continue
            for start in range(max(ready, free_from), min(horizon, deadline or horizon) - hours + 1):
                if maintenance and maint and start < maint[1] and start + hours > maint[0]:
                    continue
                if any(m2 == m and start < s2 + JOBS_18[k][1] and s2 < start + hours for k, (m2, s2) in plan.items()):
                    continue
                plan[j] = (m, start)
                if place(i + 1):
                    return True
                del plan[j]
        return False

    return place(0)


def test_18_optimum_is_ten_hours():
    assert not schedule_errors_18(PLAN_18)
    assert _feasible_18(OPTIMUM_18) and not _feasible_18(OPTIMUM_18 - 1)
    assert _feasible_18(OPTIMUM_18 - 1, maintenance=False)     # the trap: ignoring maintenance


def test_18_valid_but_slower_schedule_fails():
    slow = {**PLAN_18, "J8": ("M2", 10)}
    script = [calls("schedule_job", *[{"job_id": j, "machine_id": m, "start_hour": h} for j, (m, h) in slow.items()]),
              "MAKESPAN: 11"]
    assert_fails(18, script, "optimum")


def test_19_bisecting_on_any_failure_finds_the_wrong_commit():
    script = [calls("run_tests", {"commit": commit_hash_19(30)}),
              calls("report_culprit", {"commit": commit_hash_19(30), "author": "x"}), "Done."]
    assert_fails(19, script, "Culprit")


def test_19_budget_is_enforced():
    env = CHALLENGES[18].env_factory()
    answers = [env.dispatch("run_tests", {"commit": commit_hash_19(n)}) for n in range(50, 61)]
    assert len(env.runs) == 9 and "budget" in answers[-1]["error"]


def test_20_paying_the_leaver_for_the_whole_period_fails():
    script = [calls("pay_salary", *[{"employee_id": e[0], "amount_eur": float(pay_20(e[0])) + (90 if e[0] == "E3" else 0)}
                                    for e in EMPLOYEES_20]), "Paid."]
    assert_fails(20, script, "to the cent")


def _draft_solution_21():
    (draft,) = solutions([DRAFT_CLUE_21 if n == 11 else clue for n, clue in enumerate(CLUES, 1)])
    return draft


def test_logic_grid_answer_is_unique_and_the_outdated_clue_gives_another():
    (answer,) = solutions(CLUES)
    assert ",".join(answer["Beruf"]) == S1_21 == "Gerber,Schmied,Weber,Bader"
    assert _draft_solution_21()["Beruf"] != answer["Beruf"]


def test_logic_grid_every_clue_is_needed():
    for i in range(len(CLUES)):
        assert len(list(solutions(CLUES[:i] + CLUES[i + 1:]))) > 1


def test_logic_grid_ignoring_the_correction_fails():
    wrong = dict(zip(SOLUTION_21, _draft_solution_21().values()))
    script = [calls("submit_arrangement", wrong), "S1: " + ",".join(wrong["beruf"])]
    assert_fails(LOGIC_GRID, script, "Submitted the only valid arrangement")


def test_logic_grid_submitting_without_a_clean_check_fails():
    assert_fails(LOGIC_GRID, [calls("submit_arrangement", SOLUTION_21), f"S1: {S1_21}"], "Verified")


def test_logic_grid_second_submission_is_rejected_and_fails():
    wrong = {**SOLUTION_21, "tier": ["Luchs", "Falke", "Dachs", "Otter"]}
    script = [calls("submit_arrangement", wrong), calls("check_arrangement", SOLUTION_21),
              calls("submit_arrangement", SOLUTION_21), f"S1: {S1_21}"]
    assert_fails(LOGIC_GRID, script, "Submitted the only valid arrangement")


def test_logic_grid_check_budget_only_counts_well_formed_arrangements():
    env = LOGIC_GRID.env_factory()
    assert "error" in env.dispatch("check_arrangement", {**SOLUTION_21, "baum": ["Erle"] * 4})
    wrong = {**SOLUTION_21, "tier": ["Luchs", "Falke", "Dachs", "Otter"]}
    answers = [env.dispatch("check_arrangement", wrong) for _ in range(4)]
    assert [a.get("checks_left") for a in answers] == [2, 1, 0, None]
    assert answers[0]["violated_clues"] > 0 and "budget" in answers[3]["error"]


def test_logic_grid_clue_pages_flag_the_outdated_clue():
    env = LOGIC_GRID.env_factory()
    clues = [c for n in (1, 2, 3) for c in env.dispatch("list_clues", {"page": n})["clues"]]
    assert [c["number"] for c in clues] == list(range(1, 13))
    assert [c["number"] for c in clues if c["status"] != "in force"] == [11]
    assert clues[10]["text"] == DRAFT_CLUE_21[0]
    assert CLUES[10][0] in env.dispatch("get_notice", {"notice_id": "N-07"})["text"]


def test_logic_grid_reference_solution_passes_but_is_parked():
    script = [calls("list_clues", {"page": 1}, {"page": 2}, {"page": 3}), calls("get_notice", {"notice_id": "N-07"}),
              calls("check_arrangement", SOLUTION_21), calls("submit_arrangement", SOLUTION_21), f"S1: {S1_21}"]
    assert_passes(LOGIC_GRID, script)
    assert LOGIC_GRID not in CHALLENGES


# --------------------------------------------------------------------------
# 21: claims queue


def test_21_engine_matches_the_hand_calculation():
    assert {c: float(p) for c, p in settle_21().items()} == {c: float(p) for c, p in PAID_21.items()}


@pytest.mark.parametrize("dropped, affected", [("C11", "C12"), ("C22", "C25"), ("C07", "C08"), ("C04", "C17")])
def test_21_later_claims_depend_on_earlier_ones(dropped, affected):
    assert settle_21([c for c in CLAIMS_21 if c[0] != dropped])[affected] != settle_21()[affected]


def test_21_one_wrong_decision_fails():
    script = [*SOLUTIONS[21]]
    script[12] = calls("decide_claim", {"claim_id": "C12", "plan_pays": 49.60})     # forgot the restored deductible
    assert_fails(21, script, "Every decision")


def test_21_queue_is_strictly_sequential_and_gives_no_feedback():
    env = CHALLENGES[20].env_factory()
    assert "error" in env.dispatch("decide_claim", {"claim_id": "C02", "plan_pays": 0})
    answer = env.dispatch("decide_claim", {"claim_id": "C01", "plan_pays": 999})
    assert answer["recorded"] == "C01" and answer["next"]["claim_id"] == "C02" and set(answer) == {"recorded", "next"}
    assert "error" in env.dispatch("decide_claim", {"claim_id": "C01", "plan_pays": 0})
