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


def funded():
    sim = PaymentFlowSimulator()
    sim.create_account("A", "Alpha", "100.00")
    sim.create_account("B", "Beta", "20.00")
    return sim


def test_hand_reconciled_balances_and_journals_per_currency():
    sim = funded()
    sim.create_account("C", "Gamma", "7.25", currency="EUR")
    sim.create_account("D", "Delta", 0, currency="EUR")
    sim.process_payment("1", "A", "B", "12.34")
    sim.process_payment("2", "B", "A", "3.01")
    sim.process_payment("3", "C", "D", "7.25", currency="EUR")
    # A = 100 - 12.34 + 3.01, B = 20 + 12.34 - 3.01.
    entries = sim.get_ledger()
    assert [e.balance_after_cents for e in entries] == [8766, 3234, 2933, 9067, 0, 725]
    assert [sim.get_account(k).balance_cents for k in "ABCD"] == [9067, 2933, 0, 725]
    for i in range(0, 6, 2):
        debit, credit = entries[i : i + 2]
        assert debit.journal_id == credit.journal_id
        assert (debit.entry_type, credit.entry_type) == ("DEBIT", "CREDIT")
        assert -debit.amount_cents + credit.amount_cents == 0
    audit = sim.verify_integrity()
    assert audit["opening_offsets_cents"] == {"USD": -12000, "EUR": -725}
    assert audit["net_by_currency_cents"] == {"USD": 0, "EUR": 0}
    assert sim.get_settlement_report()[0]["net_change"] == "-9.33"


def test_large_amounts_exact_even_with_low_decimal_precision():
    from decimal import Decimal, localcontext

    with localcontext() as ctx:
        ctx.prec = 4
        assert dollars_to_cents("1234567890123456789012345678.91") == 123456789012345678901234567891
        sim = PaymentFlowSimulator()
        sim.create_account("A", "Alpha", "9007199254740993.01")
        sim.create_account("B", "Beta", 0)
        sim.process_payment("1", "A", "B", Decimal(".01"))
        debit, credit = sim.get_ledger()
        assert debit.balance_after == Decimal("9007199254740993.00")
        assert debit.to_csv_row()["balance_after"] == "9007199254740993.00"
        assert credit.amount == Decimal(".01")
        assert isinstance(credit.amount, Decimal)


def test_precommit_error_leaves_no_partial_state_or_consumed_id(monkeypatch):
    sim = funded()
    sim.process_payment("first", "B", "A", 1)
    before = sim.get_ledger(), sim.get_settlement_report()

    def interrupt(accounts, ledger):
        assert len(ledger) == 4 and accounts["A"].balance_cents == 10000
        raise AssertionError("injected audit failure")

    with monkeypatch.context() as patch:
        patch.setattr(sim, "_verify", interrupt)
        with pytest.raises(AssertionError, match="injected audit"):
            sim.process_payment("second", "A", "B", 1)
    assert (sim.get_ledger(), sim.get_settlement_report()) == before
    assert sim.settled_count == 1
    assert sim.process_payment("second", "A", "B", 1).journal_id == "JRN-0002"
    assert [e.entry_id for e in sim.get_ledger()] == [1, 2, 3, 4]


def test_append_only_snapshots_and_no_external_balance_edits():
    from dataclasses import FrozenInstanceError

    sim = funded()
    sim.process_payment("1", "A", "B", 1)
    snapshot = sim.get_ledger()
    with pytest.raises(FrozenInstanceError):
        snapshot[0].amount_cents = 0
    with pytest.raises(FrozenInstanceError):
        sim.get_account("A").balance_cents = 0
    snapshot.clear()
    sim.process_payment("2", "B", "A", 2)
    assert [e.balance_after_cents for e in sim.get_ledger()] == [9900, 2100, 1900, 10100]


def test_replay_deterministic_and_failed_ids_stay_blocked():
    def replay():
        sim = funded()
        sim.process_payment("a", "A", "B", 1, simulate_rail_failure=True)
        sim.process_payment("a", "A", "B", 2)
        sim.process_payment("b", "A", "missing", 1)
        sim.process_payment("c", "A", "B", 1, currency="EUR")
        sim.process_payment("d", "A", "B", "100.01")
        sim.process_payment("e", "A", "B", 100)
        return sim.get_ledger(), sim.get_failure_log()

    ledger, failures = replay()
    assert replay() == (ledger, failures)
    assert [r.failure_code for r in failures] == [
        "PROCESSING_FAILURE",
        "DUPLICATE_PAYMENT",
        "UNKNOWN_ACCOUNT",
        "CURRENCY_MISMATCH",
        "INSUFFICIENT_FUNDS",
    ]
    assert len(set(r.reason for r in failures)) == 5
    assert [e.timestamp for e in ledger] == ["SEQ-0006", "SEQ-0006"]
    assert ledger[0].balance_after_cents == 0


def test_detect_corrupted_journal_even_when_aggregate_totals_match():
    from dataclasses import replace

    sim = funded()
    sim.process_payment("1", "A", "B", 1)
    sim.process_payment("2", "A", "B", 2)
    a, b, c, d = sim.get_ledger()
    with pytest.raises(AssertionError, match="journal pair"):
        sim._verify(
            sim._accounts, (a, replace(b, amount_cents=200), c, replace(d, amount_cents=100))
        )


@pytest.mark.parametrize("bad", [1.01, None, "NaN", "Infinity", "1e1000000", [], True, "", "0.001"])
def test_invalid_money_never_posts(bad):
    sim = funded()
    assert sim.process_payment("p", "A", "B", bad).failure_code == "INVALID_AMOUNT"
    assert sim.get_ledger() == [] and sim.get_account("A").balance_cents == 10000


@pytest.mark.parametrize(
    "bad",
    [
        [],
        {},
        {"accounts": []},
        {"accounts": [None]},
        {"accounts": [{}]},
        {
            "accounts": [{"account_id": "A", "owner_name": "A", "opening_balance": 0}],
            "payments": [],
        },
    ],
)
def test_malformed_batch(bad):
    with pytest.raises(ValueError):
        run_batch(bad)


def test_single_zero_balance_and_strict_rail_flag():
    sim = PaymentFlowSimulator()
    sim.create_account("A", "Alpha", 0)
    assert sim.verify_integrity()["net_by_currency_cents"] == {"USD": 0}
    assert sim.process_payment("p", "A", "A", 1).failure_code == "SELF_TRANSFER"
    with pytest.raises(ValueError, match="boolean"):
        sim.process_payment("q", "A", "A", 1, simulate_rail_failure="false")
    with pytest.raises(ValueError, match="non-negative"):
        sim.create_account("B", "Beta", -1)


def test_cli_decimal_json_and_validation(tmp_path, monkeypatch, caplog):
    import run

    path = tmp_path / "input.json"
    monkeypatch.setattr(sys, "argv", ["run", "--input", str(path), "--output-dir", str(tmp_path)])
    path.write_text(
        """{"accounts":[{"account_id":"A","owner_name":"a","opening_balance":9007199254740993.01},
        {"account_id":"B","owner_name":"b","opening_balance":0}],
        "payments":[{"payment_id":"X","payer_account":"A","payee_account":"B","amount":0.01}]}"""
    )
    run.main()
    assert "9007199254740993.00" in (tmp_path / "ledger.csv").read_text()
    path.write_text('{"accounts":[{}]}')
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 1 and "accounts[0]" in caplog.text
