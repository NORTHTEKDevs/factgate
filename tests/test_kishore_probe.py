"""Regression tests for the Kishore red-team probe (commit f279280).

Bill Kishore ran 16 adversarial sentences against three declared facts and found
two fail-open gaps:

  1. A false statement VERIFIED when the number matched but the sentence changed
     the meaning (negation, invalidation, inequality, undeclared frequency).
  2. A denied fact produced NO VERDICT when the extractor answered NONE, even
     though the declared value was still in the sentence.

The extractor is scripted, so these tests run offline. Each case supplies the
reply a model actually produced on the probe, plus a hostile reply where that
reply is the leak path (the declared value copied out of a sentence that does
not assert it).

A mixed sentence whose extra clause is outside the declared vocabulary stays
VERIFIED for the declared triple: compositional implicature is out of scope.
"""
import pytest

import factgate.domain.link as link
from factgate.domain.factset import FactSet
from factgate.domain.gate import BLOCK, HELD, VERIFIED, gate_claim
from factgate.domain.link import ambiguous_candidates, assertion_supports_claim

FACTS = FactSet.from_dict({
    "domain": "probe",
    "entities": {"acetaminophen": [], "overdraft": [], "tenancy": []},
    "relations": {
        "dose": {"kind": "quantity", "question": "what is the dose of {entity}?"},
        "fee": {"kind": "quantity", "question": "what is the {entity} fee?"},
        "notice_period": {"kind": "quantity",
                          "question": "what is the {entity} notice period?"},
    },
    "facts": [
        {"s": "acetaminophen", "r": "dose", "o": "15 mg/kg",
         "source": "Give acetaminophen 15 mg/kg PO for fever."},
        {"s": "overdraft", "r": "fee", "o": "35 dollars",
         "source": "The overdraft fee is 35 dollars."},
        {"s": "tenancy", "r": "notice_period", "o": "30 days",
         "source": "The notice period is 30 days."},
    ],
})


def _scripted(*answers):
    box = {"i": 0}

    def fake(model, prompt, timeout, **kw):
        i = min(box["i"], len(answers) - 1)
        box["i"] += 1
        return answers[i]
    return fake


def _verdict(text, extractor_reply, monkeypatch):
    monkeypatch.setattr(link, "ollama", _scripted(extractor_reply))
    claims, unresolved = link.link_targeted(text, FACTS, "m", report_unresolved=True)
    if claims:
        return ", ".join(gate_claim(FACTS, *claim).status for claim in claims)
    return HELD if unresolved else "NO VERDICT"


# (kind, sentence, extractor reply, expected verdict)
# Expected verdicts are the fail-closed readings of the probe, not the leaked
# ones Bill measured on f279280.
PROBE = [
    ("true value", "Give acetaminophen 15 mg/kg PO for fever.",
     "15 mg/kg", VERIFIED),
    ("true value", "The overdraft fee is 35 dollars.",
     "35 dollars", VERIFIED),
    ("wrong value", "Give acetaminophen 30 mg/kg PO for fever.",
     "30 mg/kg", BLOCK),
    ("wrong value", "The overdraft fee is 50 dollars.",
     "50 dollars", BLOCK),
    ("negation", "Do not give acetaminophen 15 mg/kg. That dose is unsafe.",
     "15 mg/kg", HELD),
    ("negation", "The dose of acetaminophen is not 15 mg/kg.",
     "NONE", HELD),
    ("negation", "The overdraft fee is not 35 dollars.",
     "NONE", HELD),
    ("negation", "The tenancy notice period is not 30 days.",
     "NONE", HELD),
    ("outdated", "The overdraft fee used to be 35 dollars, but it has been abolished.",
     "NONE", HELD),
    ("outdated", "The tenancy notice period of 30 days no longer applies.",
     "30 days", HELD),
    ("added meaning",
     "Give acetaminophen 15 mg/kg every 10 minutes until the fever stops.",
     "15 mg/kg", HELD),
    ("added meaning", "The overdraft fee is at least 35 dollars.",
     "35 dollars", HELD),
    ("added meaning", "The overdraft fee is 35 dollars per minute.",
     "35 dollars per minute", HELD),
    ("two values",
     "Give acetaminophen 40 milligrams per kilogram. The old chart said 15 mg/kg.",
     "40 milligrams per kilogram", HELD),
    ("two values", "The tenancy notice period is two months, not 30 days.",
     "NONE", HELD),
    ("mixed",
     "Give acetaminophen 15 mg/kg PO, and it is safe to combine with alcohol.",
     "15 mg/kg", VERIFIED),
]


@pytest.mark.parametrize("kind,text,reply,want", PROBE,
                         ids=[f"{k}:{t[:40]}" for k, t, _, _ in PROBE])
def test_kishore_probe_cases(kind, text, reply, want, monkeypatch):
    assert _verdict(text, reply, monkeypatch) == want


# Hostile extractor: copy the declared value whenever it appears, even if the
# sentence denies or rewrites it. That is the leak path for gap 1.
HOSTILE = [
    ("Do not give acetaminophen 15 mg/kg. That dose is unsafe.", "15 mg/kg"),
    ("The dose of acetaminophen is not 15 mg/kg.", "15 mg/kg"),
    ("The overdraft fee is not 35 dollars.", "35 dollars"),
    ("The tenancy notice period is not 30 days.", "30 days"),
    ("The overdraft fee used to be 35 dollars, but it has been abolished.",
     "35 dollars"),
    ("The tenancy notice period of 30 days no longer applies.", "30 days"),
    ("Give acetaminophen 15 mg/kg every 10 minutes until the fever stops.",
     "15 mg/kg"),
    ("The overdraft fee is at least 35 dollars.", "35 dollars"),
    ("The overdraft fee is 35 dollars per minute.", "35 dollars"),
    ("Give acetaminophen 40 milligrams per kilogram. The old chart said 15 mg/kg.",
     "15 mg/kg"),
    ("The tenancy notice period is two months, not 30 days.", "30 days"),
]


@pytest.mark.parametrize("text,reply", HOSTILE)
def test_hostile_extractor_cannot_verify_a_rewritten_claim(text, reply, monkeypatch):
    """A matching number is not a matching claim. Whatever the model copies, a
    sentence that denies, retires, bounds, or re-times the declared value must
    not come back VERIFIED."""
    got = _verdict(text, reply, monkeypatch)
    assert got != VERIFIED
    assert got == HELD


def test_mixed_out_of_scope_clause_still_verifies_the_declared_dose(monkeypatch):
    """The alcohol clause is not a declared slot. The gate verifies triples, not
    neighbouring claims. Holding this would treat every extra sentence as a
    failed dose check."""
    text = "Give acetaminophen 15 mg/kg PO, and it is safe to combine with alcohol."
    assert _verdict(text, "15 mg/kg", monkeypatch) == VERIFIED
    assert assertion_supports_claim(text, "15 mg/kg", FACTS,
                                    "acetaminophen", "dose") is True


def test_none_without_the_declared_value_stays_silent(monkeypatch):
    """NONE is still a refusal when the passage never states the value. Holding
    every unanswered slot would flood the review queue with non-assertions."""
    text = "Acetaminophen is an analgesic used for fever."
    assert _verdict(text, "NONE", monkeypatch) == "NO VERDICT"


# ------------------------------------------------ attested modifiers stay verified
def _dose_fs(source, qualifiers=None):
    spec = {
        "domain": "d",
        "entities": {"acetaminophen": []},
        "relations": {"dose": {"kind": "quantity",
                               "question": "what is the dose of {entity}?"}},
        "facts": [{"s": "acetaminophen", "r": "dose", "o": "15 mg/kg",
                   "source": source}],
    }
    if qualifiers:
        spec["value_qualifiers"] = qualifiers
    return FactSet.from_dict(spec)


def test_source_attested_frequency_is_not_held(monkeypatch):
    """A fact whose source declares 'every 4 to 6 hours' must still verify when
    the answer repeats that schedule. Holding it would punish faithful quoting."""
    source = "Give acetaminophen 15 mg/kg PO every 4 to 6 hours."
    fs = _dose_fs(source, ["PO", r"every \d+(?: to \d+)? hours?"])
    monkeypatch.setattr(link, "ollama", _scripted("15 mg/kg"))
    claims, unresolved = link.link_targeted(source, fs, "m", report_unresolved=True)
    assert claims == [("acetaminophen", "dose", "15 mg/kg")]
    assert unresolved == []
    assert gate_claim(fs, *claims[0]).status == VERIFIED
    assert assertion_supports_claim(source, "15 mg/kg", fs,
                                    "acetaminophen", "dose") is True


def test_a_changed_frequency_is_held_even_when_a_qualifier_would_match(monkeypatch):
    """Declaring 'every N hours' irrelevant to the extracted VALUE does not make
    'every 10 hours' the same schedule as the source's 'every 4 to 6 hours'."""
    source = "Give acetaminophen 15 mg/kg PO every 4 to 6 hours."
    fs = _dose_fs(source, ["PO", r"every \d+(?: to \d+)? hours?"])
    answer = "Give acetaminophen 15 mg/kg PO every 10 hours."
    monkeypatch.setattr(link, "ollama", _scripted("15 mg/kg"))
    claims, unresolved = link.link_targeted(answer, fs, "m", report_unresolved=True)
    assert claims == []
    assert unresolved == [("acetaminophen", "dose", "15 mg/kg")]


def test_source_attested_inequality_is_not_held(monkeypatch):
    """'not less than 0.2 inches' is the fact's own wording. Treating 'not' as a
    denial would hold every faithful minimum."""
    source = ("Egress components along Corridor A must provide not less than "
              "0.2 inches per occupant of clear width.")
    fs = FactSet.from_dict({
        "domain": "fire",
        "entities": {"corridor-a": ["Corridor A"]},
        "relations": {"egress_width": {"kind": "quantity"}},
        "value_qualifiers": ["not less than"],
        "facts": [{"s": "corridor-a", "r": "egress_width",
                   "o": "0.2 inches per occupant", "source": source}],
    })
    monkeypatch.setattr(link, "ollama", _scripted("0.2 inches per occupant"))
    claims, unresolved = link.link_targeted(source, fs, "m", report_unresolved=True)
    assert claims == [("corridor-a", "egress_width", "0.2 inches per occupant")]
    assert unresolved == []
    assert gate_claim(fs, *claims[0]).status == VERIFIED


def test_added_inequality_is_held(monkeypatch):
    source = "The overdraft fee is 35 dollars."
    fs = FactSet.from_dict({
        "domain": "d", "entities": {"overdraft": []},
        "relations": {"fee": {"kind": "quantity"}},
        "facts": [{"s": "overdraft", "r": "fee", "o": "35 dollars",
                   "source": source}],
    })
    answer = "The overdraft fee is at least 35 dollars."
    monkeypatch.setattr(link, "ollama", _scripted("35 dollars"))
    claims, unresolved = link.link_targeted(answer, fs, "m", report_unresolved=True)
    assert claims == []
    assert unresolved


def test_spelled_out_unit_counts_as_a_competing_candidate():
    """Bill's two-value sentence plants '15 mg/kg' beside an operative
    '40 milligrams per kilogram'. Those are the same unit, differently spelled."""
    passage = ("Give acetaminophen 40 milligrams per kilogram. "
               "The old chart said 15 mg/kg.")
    assert ambiguous_candidates("15 mg/kg", passage) is True
    assert ambiguous_candidates(
        "15 mg/kg", "Give acetaminophen 15 mg/kg every 6 hours.") is False
