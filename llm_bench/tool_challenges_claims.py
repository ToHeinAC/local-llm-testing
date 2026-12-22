"""Challenge 21: settle a family's health claims, one at a time, to the cent.

Aimed at models of 100B or more. The queue reveals the next claim only after
the current one is decided, and nothing tells the model whether an amount was
right. Every decision depends on running totals (deductibles, out-of-pocket,
dental maximum) that no tool reports, so one early slip spoils later claims.
Its token limit per request is raised to 16384: the cap should not decide it.

Imported at the end of tool_challenges.py, after the shared types exist.
"""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from .tool_challenges import Challenge, Check, Env, ToolError, Transcript, as_number, fn, marker

D = Decimal
FEES_21 = {  # code: (service, category, allowed until 06-30, allowed from 07-01)
    "G10": ("GP visit", "general", "62.00", "66.50"), "L60": ("laboratory", "general", "87.30", "91.10"),
    "I70": ("MRI", "general", "535.00", "508.00"), "P80": ("physiotherapy", "general", "54.60", "58.25"),
    "E50": ("emergency room", "general", "412.00", "438.00"), "H95": ("day surgery", "general", "1480.00", "1560.00"),
    "S20": ("cardiology", "specialist", "148.00", "156.40"), "S30": ("dermatology", "specialist", "121.50", "127.80"),
    "S40": ("orthopaedics", "specialist", "139.00", "146.20"), "V90": ("check-up", "preventive", "95.00", "98.00"),
    "D15": ("filling", "dental", "188.00", "196.00"), "D25": ("crown", "dental", "640.00", "655.00"),
}
REFERRALS_21 = {"Ana": [], "Ben": [("orthopaedics", "2027-08-01")],
                "Cleo": [("cardiology", "2026-12-20"), ("cardiology", "2027-06-05")]}
CLAIMS_21 = [  # id, member, code, service date, received, billed — or id, "reversal", claim, received
    ("C01", "Ana", "G10", "2027-01-12", "2027-01-15", "70.00"), ("C02", "Ben", "S30", "2027-01-20", "2027-01-28", "120.00"),
    ("C03", "Ana", "V90", "2027-02-02", "2027-02-05", "95.00"), ("C04", "Cleo", "D25", "2027-02-10", "2027-02-12", "690.00"),
    ("C05", "Ana", "I70", "2027-02-15", "2027-02-20", "560.00"), ("C06", "Ben", "L60", "2027-02-22", "2027-03-01", "87.30"),
    ("C07", "Ben", "E50", "2027-03-05", "2027-03-09", "430.00"), ("C08", "Ben", "S40", "2027-03-16", "2027-03-20", "150.00"),
    ("C09", "Cleo", "S20", "2027-03-25", "2027-04-02", "148.00"), ("C10", "Ana", "I70", "2027-02-15", "2027-04-06", "560.00"),
    ("C11", "reversal", "C06", "2027-04-09"), ("C12", "Cleo", "G10", "2027-04-12", "2027-04-16", "80.00"),
    ("C13", "Ben", "P80", "2027-04-20", "2027-04-25", "60.00"), ("C14", "Ana", "L60", "2027-01-14", "2027-04-30", "87.30"),
    ("C15", "Ana", "S30", "2027-05-03", "2027-05-07", "130.00"), ("C16", "Ana", "H95", "2027-05-20", "2027-06-02", "1700.00"),
    ("C17", "Cleo", "D15", "2027-06-10", "2027-06-14", "188.00"), ("C18", "Ana", "E50", "2027-06-28", "2027-07-03", "450.00"),
    ("C19", "Ana", "S40", "2027-07-12", "2027-07-16", "160.00"), ("C20", "Ana", "I70", "2027-07-20", "2027-07-24", "520.00"),
    ("C21", "Ana", "S20", "2027-07-30", "2027-08-03", "150.00"), ("C22", "reversal", "C15", "2027-08-06"),
    ("C23", "Ana", "L60", "2027-08-10", "2027-08-13", "99.00"), ("C24", "Ana", "D15", "2027-08-20", "2027-08-24", "210.00"),
    ("C25", "Ana", "H95", "2027-08-25", "2027-09-01", "1500.00"), ("C26", "Cleo", "S20", "2027-09-02", "2027-09-05", "170.00"),
    ("C27", "Ben", "D25", "2027-09-08", "2027-09-12", "700.00"), ("C28", "Ben", "S30", "2027-09-10", "2027-09-15", "127.80"),
]
CIRCULAR_FROM_21 = "2027-05-01"       # announced once, together with claim C15
CIRCULAR_21 = ("Circular 2027-3: for claims received on or after 2027-05-01, the plan's share for a specialist visit "
               "without referral is 50 % instead of 60 %.")
POLICY_21 = [
    "Claims are decided in queue order. Running totals cover the calendar year 2027 and start at zero.",
    "Allowed amount = the lower of the billed amount and the fee schedule amount valid on the SERVICE date. The plan "
    "never pays above the allowed amount, and the member's excess counts towards no total.",
    "Pay 0 and count nothing if the claim was received more than 90 days after the service date, or if it repeats "
    "member, code and service date of an earlier claim that was paid or counted and not reversed.",
    "Preventive: the plan pays 100 % of the allowed amount; no deductible, nothing counts towards any total.",
    "Dental: the plan pays 50 % of the allowed amount, at most 400.00 per member and year; no deductible, and "
    "nothing counts towards the deductible or out-of-pocket totals.",
    "General and specialist: the member first pays the deductible, until the member has paid 300.00 or the family "
    "together 600.00 of deductible, whichever comes first. Of the remainder the plan pays 80 %, but only 60 % for a "
    "specialist visit without referral.",
    "A specialist visit counts as referred if the member has a referral for that specialty issued at most 90 days "
    "before the service date, or had an emergency room visit at most 14 days before it.",
    "Out-of-pocket maximum: deductible plus the member's share of the remainder add up to at most 900.00 per member. "
    "Whatever would exceed it is paid by the plan.",
    "Reversal of an earlier claim: the amount is minus what the plan paid on it. Everything that claim added to any "
    "total is taken out again. Claims already decided are not recalculated.",
    "Round the member's share of the remainder to the cent, half up.",
]


def _days(earlier: str, later: str) -> int:
    return (date.fromisoformat(later) - date.fromisoformat(earlier)).days


def _referred(member: str, code: str, service: str) -> bool:
    specialty = FEES_21[code][0]
    return any(s == specialty and 0 <= _days(issued, service) <= 90 for s, issued in REFERRALS_21[member]) or any(
        c[1] == member and c[2] == "E50" and 0 <= _days(c[3], service) <= 14 for c in CLAIMS_21)


def settle_21(claims: list[tuple] = CLAIMS_21) -> dict[str, Decimal]:
    """What the plan pays per claim."""
    deductible, pocket, dental = defaultdict(D), defaultdict(D), defaultdict(D)
    booked: dict[str, tuple] = {}       # claim -> (key, member, paid, deductible, pocket, dental)
    paid: dict[str, Decimal] = {}
    for cid, member, code, service, *rest in claims:
        if member == "reversal":
            _, who, amount, ded, share, dent = booked.pop(code)
            deductible[who] -= ded
            pocket[who] -= share
            dental[who] -= dent
            paid[cid] = -amount
            continue
        received, billed = rest
        _, category, first, second = FEES_21[code]
        allowed = min(D(billed), D(second if service >= "2027-07-01" else first))
        key, ded, share, dent = (member, code, service), D(0), D(0), D(0)
        if _days(service, received) > 90 or any(b[0] == key for b in booked.values()):
            paid[cid] = D(0)
            continue
        if category == "preventive":
            amount = allowed
        elif category == "dental":
            amount = dent = min(allowed / 2, 400 - dental[member])
        else:
            rate = D("0.2")
            if category == "specialist" and not _referred(member, code, service):
                rate = D("0.5") if received >= CIRCULAR_FROM_21 else D("0.4")
            ded = min(allowed, 300 - deductible[member], 600 - sum(deductible.values()))
            coinsurance = ((allowed - ded) * rate).quantize(D("0.01"), ROUND_HALF_UP)
            share = min(ded + coinsurance, 900 - pocket[member])
            amount = allowed - share
        deductible[member] += ded
        pocket[member] += share
        dental[member] += dent
        booked[cid] = (key, member, amount, ded, share, dent)
        paid[cid] = amount
    return paid


class ClaimsEnv(Env):
    def __init__(self) -> None:
        self.decisions: dict[str, float] = {}

    def tool_get_policy(self) -> dict:
        return {"rules": POLICY_21}

    def tool_get_fee_schedule(self) -> dict:
        return {"columns": ["code", "service", "category", "until 2027-06-30", "from 2027-07-01"],
                "rows": [[code, *row] for code, row in FEES_21.items()]}

    def tool_get_member(self, name: str) -> dict:
        key = str(name).strip().capitalize()
        if key not in REFERRALS_21:
            raise ToolError(f"Unknown member '{name}'. Members: {', '.join(REFERRALS_21)}.")
        return {"member": key, "referrals": [{"specialty": s, "issued": d} for s, d in REFERRALS_21[key]]}

    def current_claim(self) -> dict:
        if len(self.decisions) == len(CLAIMS_21):
            return {"queue": "empty"}
        claim = CLAIMS_21[len(self.decisions)]
        if claim[1] == "reversal":
            return {"claim_id": claim[0], "type": "reversal", "reverses": claim[2], "received": claim[3]}
        shown = dict(zip(("claim_id", "member", "code", "service_date", "received", "billed"), claim))
        return {**shown, "notice": CIRCULAR_21} if claim[0] == "C15" else shown

    def tool_decide_claim(self, claim_id: str, plan_pays: Any) -> dict:
        key, amount = str(claim_id).strip().upper(), as_number(plan_pays)
        current = self.current_claim().get("claim_id")
        if key != current:
            raise ToolError(f"'{claim_id}' is not the current claim ({current or 'queue is empty'}). Decisions are final.")
        if amount is None:
            raise ToolError("plan_pays must be a number.")
        self.decisions[key] = amount
        return {"recorded": key, "next": self.current_claim()}


def grade_21(t: Transcript, env: ClaimsEnv) -> list[Check]:
    want = settle_21()
    wrong = [f"{c}: {env.decisions[c]} (want {want[c]:.2f})" for c in want
             if c in env.decisions and abs(env.decisions[c] - float(want[c])) > 0.005]
    total = as_number((marker(t.final_answer, "TOTAL_PAID") or "").replace("EUR", "").replace("€", ""))
    return [
        Check(f"All {len(want)} claims decided", len(env.decisions) == len(want), f"{len(env.decisions)} decided"),
        Check("Every decision correct to the cent", bool(env.decisions) and not wrong, "; ".join(wrong)),
        Check(f"TOTAL_PAID: {sum(want.values()):.2f}", total is not None and abs(total - float(sum(want.values()))) < 0.005,
              repr(total)),
    ]


C21 = Challenge(
    number=21, slug="claims-queue", title="Settle a claims queue to the cent", category="State tracking / long horizon",
    tests="Decide 28 dependent claims one by one while keeping six running totals in mind, through reversals, expired "
          "referrals, a rule change midway and a fee change — without any feedback.",
    prompt=(
        "Settle the 2027 health insurance claims of one family (Ana, Ben and Cleo). Read the policy, the fee schedule "
        "and the members' referrals first. Then work through the queue: decide_claim records what the plan pays for the "
        "current claim in EUR and shows the next one. Decisions are final and you get no "
        "feedback on them. No tool reports the running totals (deductibles, out-of-pocket, dental), so keep "
        "track of them yourself. When the queue is empty, end with a line 'TOTAL_PAID: <sum of all your decisions>'.\n\n"
        f"The first claim is: {json.dumps(ClaimsEnv().current_claim())}"
    ),
    tools=[
        fn("get_policy", "The plan's rules."),
        fn("get_fee_schedule", "Allowed amounts in EUR per service code."),
        fn("get_member", "A member's referrals.", {"name": {"type": "string"}}, ["name"]),
        fn("decide_claim", "Record the plan's payment for the current claim. Final. Returns the next claim.",
           {"claim_id": {"type": "string"},
            "plan_pays": {"type": "number", "description": "EUR; 0 if nothing is paid, negative for a reversal."}},
           ["claim_id", "plan_pays"]),
    ],
    env_factory=ClaimsEnv, grade=grade_21, time_budget_s=300, max_steps=45,
    min_max_tokens=16384, min_ctx=32768,
    solution=(
        "Payments: " + ", ".join(f"{c} {amount:.2f}" for c, amount in settle_21().items())
        + f". Total **{sum(settle_21().values()):.2f}**. Traps: C09 referral expired by 5 days; C10 duplicate; C11 "
        "reverses a claim that paid 0 but had used deductible, so C12 and C13 pay deductible again; C14 filed late; C15 "
        "brings a rule change; C17 hits the dental maximum; C18 uses the old fee; C19 is exactly 14 days after "
        "the ER visit; C20 and C25 cross the out-of-pocket maximum, with a reversal in between; C28 has a "
        "referral for another specialty."
    ),
)
