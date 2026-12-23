"""Unit tests for Project 7: Payment Flow Simulator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from payment_simulator import (
    FailureCode,
    PaymentFlowSimulator,
    cents_to_dollars_str,
    dollars_to_cents,
)
from run import run_batch


def test_double_entry_and_conservation_of_funds() -> None:
    sim = PaymentFlowSimulator()
    sim.create_account("A", "Alice", "1000.00")
    sim.create_account("B", "Bob", "500.00")

    r = sim.process_payment("P1", "A", "B", "250.50", timestamp="t1")
    assert r.settled is True
    assert r.journal_id == "JRN-0001"

    ledger = sim.get_ledger()
    assert len(ledger) == 2
    debit, credit = ledger
    assert debit.journal_id == credit.journal_id == "JRN-0001"
    assert debit.entry_type == "DEBIT" and debit.account_id == "A"
    assert credit.entry_type == "CREDIT" and credit.account_id == "B"
    assert debit.amount_cents == credit.amount_cents == 25_050

    integrity = sim.verify_integrity()
    assert integrity["balanced"] is True
    assert integrity["total_debits_cents"] == integrity["total_credits_cents"] == 25_050
    assert integrity["opening_system_cents"] == integrity["closing_system_cents"] == 150_000


def test_exact_cent_precision_no_float_drift() -> None:
    sim = PaymentFlowSimulator()
    sim.create_account("SRC", "Source", "100.00")
    sim.create_account("DST", "Dest", "0.00")

    for pid, amt in (("P1", "33.33"), ("P2", "33.33"), ("P3", "33.34")):
        res = sim.process_payment(pid, "SRC", "DST", amt)
        assert res.settled is True

    assert sim.get_account("SRC").balance_cents == 0
    assert sim.get_account("DST").balance_cents == 10_000
    assert cents_to_dollars_str(sim.get_account("SRC").balance_cents) == "0.00"

    with pytest.raises(ValueError, match="more than 2 decimal places"):
        dollars_to_cents("10.005")


def test_duplicate_payment_id_blocked_idempotently() -> None:
    sim = PaymentFlowSimulator()
    sim.create_account("A", "Alice", "500.00")
    sim.create_account("B", "Bob", "0.00")

    first = sim.process_payment("DUP-1", "A", "B", "100.00")
    second = sim.process_payment("DUP-1", "A", "B", "100.00")

    assert first.settled is True
    assert second.settled is False
    assert second.failure_code == FailureCode.DUPLICATE_PAYMENT.value
    assert sim.get_account("A").balance_cents == 40_000
    assert sim.get_account("B").balance_cents == 10_000
    assert len(sim.get_ledger()) == 2
    assert len(sim.get_failure_log()) == 1


def test_insufficient_funds_and_sequential_liquidity() -> None:
    sim = PaymentFlowSimulator()
    sim.create_account("A", "Alice", "100.00")
    sim.create_account("B", "Bob", "500.00")

    # Fails because A only has $100
    fail = sim.process_payment("P1", "A", "B", "250.00")
    assert fail.settled is False
    assert fail.failure_code == FailureCode.INSUFFICIENT_FUNDS.value

    # B funds A with $300 -> A now has $400
    credit = sim.process_payment("P2", "B", "A", "300.00")
    assert credit.settled is True

    # New payment from A succeeds using settled liquidity
    ok = sim.process_payment("P3", "A", "B", "250.00")
    assert ok.settled is True
    assert sim.get_account("A").balance_cents == 15_000
    assert sim.get_account("B").balance_cents == 45_000


def test_full_failure_code_matrix_and_atomic_rollback() -> None:
    sim = PaymentFlowSimulator()
    sim.create_account("A", "Alice", "1000.00", currency="USD", status="ACTIVE")
    sim.create_account("B", "Bob", "500.00", currency="USD", status="ACTIVE")
    sim.create_account("F", "Frozen", "500.00", currency="USD", status="FROZEN")
    sim.create_account("E", "Euro", "500.00", currency="EUR", status="ACTIVE")

    cases = [
        ("", "A", "B", "10.00", "USD", False, FailureCode.INVALID_PAYMENT_ID),
        ("BAD-AMT-0", "A", "B", "0.00", "USD", False, FailureCode.INVALID_AMOUNT),
        ("BAD-AMT-NEG", "A", "B", "-5.00", "USD", False, FailureCode.INVALID_AMOUNT),
        ("BAD-AMT-BOOL", "A", "B", True, "USD", False, FailureCode.INVALID_AMOUNT),
        ("BAD-AMT-DEC", "A", "B", "1.234", "USD", False, FailureCode.INVALID_AMOUNT),
        ("BAD-ACC", "A", "MISSING", "10.00", "USD", False, FailureCode.UNKNOWN_ACCOUNT),
        ("SELF", "A", "A", "10.00", "USD", False, FailureCode.SELF_TRANSFER),
        ("FROZEN-SRC", "F", "B", "10.00", "USD", False, FailureCode.ACCOUNT_INACTIVE),
        ("FROZEN-DST", "A", "F", "10.00", "USD", False, FailureCode.ACCOUNT_INACTIVE),
        ("CCY-DIFF", "A", "E", "10.00", "USD", False, FailureCode.CURRENCY_MISMATCH),
        ("RAIL-FAIL", "A", "B", "200.00", "USD", True, FailureCode.PROCESSING_FAILURE),
    ]

    for pid, payer, payee, amt, ccy, fail_rail, expected_code in cases:
        res = sim.process_payment(
            pid,
            payer,
            payee,
            amt,
            currency=ccy,
            simulate_rail_failure=fail_rail,
        )
        assert res.settled is False
        assert res.failure_code == expected_code.value

    # Atomic rollback: zero ledger rows and all balances untouched
    assert sim.get_ledger() == []
    assert sim.get_account("A").balance_cents == 100_000
    assert sim.get_account("B").balance_cents == 50_000
    assert len(sim.get_failure_log()) == len(cases)
    sim.verify_integrity()


def test_sample_payments_batch_end_to_end() -> None:
    payload = json.loads(
        (PROJECT_ROOT / "data" / "sample_payments.json").read_text(encoding="utf-8")
    )
    assert payload["data_type"] == "SYNTHETIC_SAMPLE"

    sim, integrity = run_batch(payload)
    assert sim.settled_count == 6
    assert len(sim.get_ledger()) == 12
    assert len(sim.get_failure_log()) == 7
    assert integrity["opening_system_cents"] == 1_970_000
    assert integrity["closing_system_cents"] == 1_970_000
    assert integrity["total_debits_cents"] == integrity["total_credits_cents"]
    assert "DUPLICATE_PAYMENT" in sim.format_failure_table()
    assert "JRN-0001" in sim.format_ledger_table()
    assert "ACC-1001" in sim.format_settlement_table()
