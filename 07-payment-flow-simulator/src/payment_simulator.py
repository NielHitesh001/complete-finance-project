"""Project 7: Payment Flow Simulator.

Simulates account-to-account payments using an atomic double-entry clearing
ledger with exact integer minor-unit (cent) arithmetic, balance validation,
duplicate payment (idempotency) checks, account/currency checks, and simulated
rail failure rollback.

Uses Python standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
from decimal import Decimal, InvalidOperation
from enum import Enum


class AccountStatus(str, Enum):
    """Operational status of a settlement account."""

    ACTIVE = "ACTIVE"
    FROZEN = "FROZEN"
    CLOSED = "CLOSED"

    @classmethod
    def parse(cls, value: str | AccountStatus) -> AccountStatus:
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise ValueError(f"Invalid account status: {value!r}.")
        try:
            return cls(value.strip().upper())
        except ValueError as exc:
            valid = ", ".join(s.value for s in cls)
            raise ValueError(f"Invalid account status {value!r}. Expected: {valid}.") from exc


class EntryType(str, Enum):
    """Double-entry ledger leg direction."""

    DEBIT = "DEBIT"
    CREDIT = "CREDIT"


class FailureCode(str, Enum):
    """Standardized rejection / failure reasons for payment instructions."""

    INVALID_PAYMENT_ID = "INVALID_PAYMENT_ID"
    DUPLICATE_PAYMENT = "DUPLICATE_PAYMENT"
    INVALID_AMOUNT = "INVALID_AMOUNT"
    UNKNOWN_ACCOUNT = "UNKNOWN_ACCOUNT"
    SELF_TRANSFER = "SELF_TRANSFER"
    ACCOUNT_INACTIVE = "ACCOUNT_INACTIVE"
    CURRENCY_MISMATCH = "CURRENCY_MISMATCH"
    INSUFFICIENT_FUNDS = "INSUFFICIENT_FUNDS"
    PROCESSING_FAILURE = "PROCESSING_FAILURE"


def _normalize_currency(currency: str) -> str:
    if (
        not isinstance(currency, str)
        or len(currency.strip()) != 3
        or not currency.strip().isascii()
        or not currency.strip().isalpha()
    ):
        raise ValueError(f"currency must be a 3-letter ISO code; got {currency!r}.")
    return currency.strip().upper()


def dollars_to_cents(amount: int | str | Decimal) -> int:
    """Parse a monetary value into exact integer cents (rejecting >2 decimal places)."""
    if isinstance(amount, bool) or not isinstance(amount, (int, str, Decimal)):
        raise ValueError(f"Invalid monetary amount: {amount!r}.")
    try:
        dec = Decimal(amount)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid monetary amount: {amount!r}.") from exc
    if not dec.is_finite():
        raise ValueError(f"Monetary amount must be finite; got {amount!r}.")
    exponent = dec.as_tuple().exponent
    if isinstance(exponent, int) and exponent < -2:
        raise ValueError(f"Monetary amount {amount!r} has more than 2 decimal places.")
    if dec.adjusted() > 1000:
        raise ValueError("Monetary amount exceeds 1,001 whole digits.")
    # No Decimal multiplication: the caller's precision could round off cents.
    numerator, denominator = dec.as_integer_ratio()
    return numerator * 100 // denominator


def cents_to_dollars_str(cents: int) -> str:
    """Format integer cents exactly as a 2-decimal currency string."""
    if type(cents) is not int:
        raise ValueError("cents must be an integer.")
    sign = "-" if cents < 0 else ""
    abs_cents = abs(cents)
    return f"{sign}{abs_cents // 100}.{abs_cents % 100:02d}"


@dataclass(frozen=True, slots=True)
class Account:
    """Represents a cash account participating in the payment ledger."""

    account_id: str
    owner_name: str
    currency: str
    status: AccountStatus
    opening_balance_cents: int
    balance_cents: int
    total_debits_cents: int = 0
    total_credits_cents: int = 0
    settled_out_count: int = 0
    settled_in_count: int = 0


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    """Immutable single leg (DEBIT or CREDIT) in the double-entry ledger."""

    entry_id: int
    journal_id: str
    timestamp: str
    payment_id: str
    account_id: str
    entry_type: str
    amount_cents: int
    currency: str
    balance_after_cents: int
    counterparty_account: str
    description: str

    @property
    def amount(self) -> Decimal:
        return Decimal(cents_to_dollars_str(self.amount_cents))

    @property
    def balance_after(self) -> Decimal:
        return Decimal(cents_to_dollars_str(self.balance_after_cents))

    def to_csv_row(self) -> dict[str, object]:
        return {
            "entry_id": self.entry_id,
            "journal_id": self.journal_id,
            "timestamp": self.timestamp,
            "payment_id": self.payment_id,
            "account_id": self.account_id,
            "entry_type": self.entry_type,
            "amount": cents_to_dollars_str(self.amount_cents),
            "currency": self.currency,
            "balance_after": cents_to_dollars_str(self.balance_after_cents),
            "counterparty_account": self.counterparty_account,
            "description": self.description,
        }


@dataclass(frozen=True, slots=True)
class FailureRecord:
    """Immutable record of a rejected or failed payment instruction."""

    failure_seq: int
    timestamp: str
    payment_id: str
    payer_account: str
    payee_account: str
    attempted_amount: str
    currency: str
    failure_code: str
    reason: str

    def to_csv_row(self) -> dict[str, object]:
        return {
            "failure_seq": self.failure_seq,
            "timestamp": self.timestamp,
            "payment_id": self.payment_id,
            "payer_account": self.payer_account,
            "payee_account": self.payee_account,
            "attempted_amount": self.attempted_amount,
            "currency": self.currency,
            "failure_code": self.failure_code,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class PaymentResult:
    """Outcome returned for each submitted payment instruction."""

    payment_id: str
    settled: bool
    journal_id: str | None
    failure_code: str | None
    reason: str


class PaymentFlowSimulator:
    """Double-entry payment clearing engine with atomic integrity checks."""

    def __init__(self) -> None:
        self._accounts: dict[str, Account] = {}
        self._ledger: tuple[LedgerEntry, ...] = ()
        self._opening_offsets: dict[str, int] = {}
        self._failure_log: list[FailureRecord] = []
        self._seen_payment_ids: set[str] = set()

    @property
    def settled_count(self) -> int:
        return len(self._ledger) // 2

    def create_account(
        self,
        account_id: str,
        owner_name: str,
        opening_balance: int | str | Decimal,
        *,
        currency: str = "USD",
        status: str | AccountStatus = AccountStatus.ACTIVE,
    ) -> Account:
        if not isinstance(account_id, str) or not account_id.strip():
            raise ValueError(f"account_id must be non-empty; got {account_id!r}.")
        acc_id = account_id.strip()
        if acc_id in self._accounts:
            raise ValueError(f"Account already exists: {acc_id!r}.")
        if not isinstance(owner_name, str) or not owner_name.strip():
            raise ValueError(f"owner_name must be non-empty; got {owner_name!r}.")
        norm_currency = _normalize_currency(currency)
        parsed_status = AccountStatus.parse(status)
        opening_cents = dollars_to_cents(opening_balance)
        if opening_cents < 0:
            raise ValueError(f"opening_balance must be non-negative; got {opening_balance!r}.")

        account = Account(
            account_id=acc_id,
            owner_name=owner_name.strip(),
            currency=norm_currency,
            status=parsed_status,
            opening_balance_cents=opening_cents,
            balance_cents=opening_cents,
        )
        self._opening_offsets[norm_currency] = (
            self._opening_offsets.get(norm_currency, 0) - opening_cents
        )
        self._accounts[acc_id] = account
        return account

    def get_account(self, account_id: str) -> Account:
        if not isinstance(account_id, str) or not account_id.strip():
            raise ValueError("account_id must be a nonempty string.")
        account_id = account_id.strip()
        if account_id not in self._accounts:
            raise KeyError(f"Unknown account_id: {account_id!r}.")
        return self._accounts[account_id]

    def _record_failure(
        self,
        *,
        timestamp: str,
        payment_id: str,
        payer_account: str,
        payee_account: str,
        attempted_amount: object,
        currency: str,
        code: FailureCode,
        reason: str,
    ) -> PaymentResult:
        record = FailureRecord(
            failure_seq=len(self._failure_log) + 1,
            timestamp=timestamp,
            payment_id=payment_id,
            payer_account=payer_account,
            payee_account=payee_account,
            attempted_amount=str(attempted_amount),
            currency=currency,
            failure_code=code.value,
            reason=reason,
        )
        self._failure_log.append(record)
        if payment_id:
            self._seen_payment_ids.add(payment_id)
        logging.warning("Payment %r failed (%s): %s", payment_id, code.value, reason)
        return PaymentResult(
            payment_id=payment_id,
            settled=False,
            journal_id=None,
            failure_code=code.value,
            reason=reason,
        )

    def process_payment(
        self,
        payment_id: str,
        payer_account: str,
        payee_account: str,
        amount: object,
        *,
        currency: str = "USD",
        description: str = "",
        timestamp: str | None = None,
        simulate_rail_failure: bool = False,
    ) -> PaymentResult:
        """Validate and atomically settle a payment instruction."""
        if timestamp is not None and (not isinstance(timestamp, str) or not timestamp.strip()):
            raise ValueError("timestamp must be a nonempty string.")
        if not isinstance(description, str):
            raise ValueError("description must be a string.")
        if type(simulate_rail_failure) is not bool:
            raise ValueError("simulate_rail_failure must be a boolean.")
        ts = timestamp or f"SEQ-{self.settled_count + len(self._failure_log) + 1:04d}"
        raw_pid = payment_id.strip() if isinstance(payment_id, str) else ""
        norm_payer = payer_account.strip() if isinstance(payer_account, str) else ""
        norm_payee = payee_account.strip() if isinstance(payee_account, str) else ""
        norm_currency = (
            currency.strip().upper() if isinstance(currency, str) and currency.isascii() else ""
        )

        # 1. Payment ID validity
        if not raw_pid:
            return self._record_failure(
                timestamp=ts,
                payment_id="",
                payer_account=norm_payer,
                payee_account=norm_payee,
                attempted_amount=amount,
                currency=norm_currency,
                code=FailureCode.INVALID_PAYMENT_ID,
                reason="payment_id must be a non-empty string.",
            )

        # 2. Duplicate / idempotency check
        if raw_pid in self._seen_payment_ids:
            return self._record_failure(
                timestamp=ts,
                payment_id=raw_pid,
                payer_account=norm_payer,
                payee_account=norm_payee,
                attempted_amount=amount,
                currency=norm_currency,
                code=FailureCode.DUPLICATE_PAYMENT,
                reason=f"Duplicate payment_id {raw_pid!r} already processed.",
            )

        # 3. Positive exact-cent amount check
        try:
            amount_cents = dollars_to_cents(amount)  # type: ignore[arg-type]
        except ValueError as exc:
            return self._record_failure(
                timestamp=ts,
                payment_id=raw_pid,
                payer_account=norm_payer,
                payee_account=norm_payee,
                attempted_amount=amount,
                currency=norm_currency,
                code=FailureCode.INVALID_AMOUNT,
                reason=str(exc),
            )
        if amount_cents <= 0:
            return self._record_failure(
                timestamp=ts,
                payment_id=raw_pid,
                payer_account=norm_payer,
                payee_account=norm_payee,
                attempted_amount=amount,
                currency=norm_currency,
                code=FailureCode.INVALID_AMOUNT,
                reason=f"Payment amount must be strictly positive; got {amount!r}.",
            )

        # 4. Known account check
        payer = self._accounts.get(norm_payer)
        payee = self._accounts.get(norm_payee)
        if payer is None or payee is None:
            missing = []
            if payer is None:
                missing.append(f"payer {norm_payer!r}")
            if payee is None:
                missing.append(f"payee {norm_payee!r}")
            return self._record_failure(
                timestamp=ts,
                payment_id=raw_pid,
                payer_account=norm_payer,
                payee_account=norm_payee,
                attempted_amount=cents_to_dollars_str(amount_cents),
                currency=norm_currency,
                code=FailureCode.UNKNOWN_ACCOUNT,
                reason=f"Unknown account(s): {', '.join(missing)}.",
            )

        # 5. Self-transfer check
        if norm_payer == norm_payee:
            return self._record_failure(
                timestamp=ts,
                payment_id=raw_pid,
                payer_account=norm_payer,
                payee_account=norm_payee,
                attempted_amount=cents_to_dollars_str(amount_cents),
                currency=norm_currency,
                code=FailureCode.SELF_TRANSFER,
                reason="Payer and payee accounts cannot be identical.",
            )

        # 6. Account active check
        if payer.status is not AccountStatus.ACTIVE or payee.status is not AccountStatus.ACTIVE:
            inactive = []
            if payer.status is not AccountStatus.ACTIVE:
                inactive.append(f"payer {payer.account_id} ({payer.status.value})")
            if payee.status is not AccountStatus.ACTIVE:
                inactive.append(f"payee {payee.account_id} ({payee.status.value})")
            return self._record_failure(
                timestamp=ts,
                payment_id=raw_pid,
                payer_account=norm_payer,
                payee_account=norm_payee,
                attempted_amount=cents_to_dollars_str(amount_cents),
                currency=norm_currency,
                code=FailureCode.ACCOUNT_INACTIVE,
                reason=f"Account not active: {', '.join(inactive)}.",
            )

        # 7. Currency match check
        if norm_currency != payer.currency or norm_currency != payee.currency:
            return self._record_failure(
                timestamp=ts,
                payment_id=raw_pid,
                payer_account=norm_payer,
                payee_account=norm_payee,
                attempted_amount=cents_to_dollars_str(amount_cents),
                currency=norm_currency,
                code=FailureCode.CURRENCY_MISMATCH,
                reason=(
                    f"Currency mismatch: payment={norm_currency}, "
                    f"payer={payer.currency}, payee={payee.currency}."
                ),
            )

        # 8. Balance / funds sufficiency check
        prefix = "$" if norm_currency == "USD" else f"{norm_currency} "
        if payer.balance_cents < amount_cents:
            return self._record_failure(
                timestamp=ts,
                payment_id=raw_pid,
                payer_account=norm_payer,
                payee_account=norm_payee,
                attempted_amount=cents_to_dollars_str(amount_cents),
                currency=norm_currency,
                code=FailureCode.INSUFFICIENT_FUNDS,
                reason=(
                    f"Insufficient funds in {payer.account_id}: "
                    f"available {prefix}{cents_to_dollars_str(payer.balance_cents)} "
                    f"< requested {prefix}{cents_to_dollars_str(amount_cents)}."
                ),
            )

        # 9. Stage postings and check simulated rail failure BEFORE committing
        new_payer_balance = payer.balance_cents - amount_cents
        new_payee_balance = payee.balance_cents + amount_cents
        if simulate_rail_failure:
            return self._record_failure(
                timestamp=ts,
                payment_id=raw_pid,
                payer_account=norm_payer,
                payee_account=norm_payee,
                attempted_amount=cents_to_dollars_str(amount_cents),
                currency=norm_currency,
                code=FailureCode.PROCESSING_FAILURE,
                reason="Simulated payment rail timeout; staged debit/credit rolled back atomically.",
            )

        # Stage immutable snapshots. Nothing becomes visible until both legs reconcile.
        journal_id = f"JRN-{self.settled_count + 1:04d}"
        accounts = self._accounts.copy()
        accounts[norm_payer] = replace(
            payer,
            balance_cents=new_payer_balance,
            total_debits_cents=payer.total_debits_cents + amount_cents,
            settled_out_count=payer.settled_out_count + 1,
        )
        accounts[norm_payee] = replace(
            payee,
            balance_cents=new_payee_balance,
            total_credits_cents=payee.total_credits_cents + amount_cents,
            settled_in_count=payee.settled_in_count + 1,
        )
        note = description or f"Transfer {norm_payer} -> {norm_payee}"
        debit = LedgerEntry(
            entry_id=len(self._ledger) + 1,
            journal_id=journal_id,
            timestamp=ts,
            payment_id=raw_pid,
            account_id=norm_payer,
            entry_type=EntryType.DEBIT.value,
            amount_cents=amount_cents,
            currency=norm_currency,
            balance_after_cents=new_payer_balance,
            counterparty_account=norm_payee,
            description=note,
        )
        credit = replace(
            debit,
            entry_id=debit.entry_id + 1,
            account_id=norm_payee,
            entry_type=EntryType.CREDIT.value,
            balance_after_cents=new_payee_balance,
            counterparty_account=norm_payer,
        )
        ledger = self._ledger + (debit, credit)
        self._verify(accounts, ledger)
        self._seen_payment_ids.add(raw_pid)
        self._accounts, self._ledger = accounts, ledger
        return PaymentResult(
            payment_id=raw_pid,
            settled=True,
            journal_id=journal_id,
            failure_code=None,
            reason=f"Settled {cents_to_dollars_str(amount_cents)} {norm_currency} ({journal_id}).",
        )

    def verify_integrity(self) -> dict[str, object]:
        """Verify double-entry trial balance, account math, and funds conservation."""
        return self._verify(self._accounts, self._ledger)

    def _verify(
        self, accounts: dict[str, Account], ledger: tuple[LedgerEntry, ...]
    ) -> dict[str, object]:
        """Replay every journal independently from opening balances."""
        if len(ledger) % 2:
            raise AssertionError("Unpaired ledger entry.")
        balances = {key: acc.opening_balance_cents for key, acc in accounts.items()}
        debits = dict.fromkeys(accounts, 0)
        credits = dict.fromkeys(accounts, 0)
        outgoing = dict.fromkeys(accounts, 0)
        incoming = dict.fromkeys(accounts, 0)
        payments = set()
        for i in range(0, len(ledger), 2):
            d, c = ledger[i : i + 2]
            payer, payee = d.account_id, c.account_id
            if (
                d.entry_id != i + 1
                or c.entry_id != i + 2
                or d.journal_id != f"JRN-{i // 2 + 1:04d}"
                or d.journal_id != c.journal_id
                or d.entry_type != "DEBIT"
                or c.entry_type != "CREDIT"
                or d.payment_id != c.payment_id
                or d.payment_id in payments
                or d.timestamp != c.timestamp
                or d.description != c.description
                or payer == payee
                or payer not in accounts
                or payee not in accounts
                or d.counterparty_account != payee
                or c.counterparty_account != payer
                or not (
                    accounts[payer].currency == d.currency == c.currency == accounts[payee].currency
                )
                or type(d.amount_cents) is not int
                or type(c.amount_cents) is not int
                or d.amount_cents <= 0
                or d.amount_cents != c.amount_cents
            ):
                raise AssertionError(f"Invalid journal pair at entry {i+1}.")
            payments.add(d.payment_id)
            balances[payer] -= d.amount_cents
            balances[payee] += c.amount_cents
            if (
                balances[payer] < 0
                or balances[payer] != d.balance_after_cents
                or balances[payee] != c.balance_after_cents
            ):
                raise AssertionError(f"Invalid running balance in {d.journal_id}.")
            debits[payer] += d.amount_cents
            credits[payee] += c.amount_cents
            outgoing[payer] += 1
            incoming[payee] += 1

        net = self._opening_offsets.copy()
        for key, acc in accounts.items():
            if (
                acc.balance_cents != balances[key]
                or acc.balance_cents < 0
                or acc.total_debits_cents != debits[key]
                or acc.total_credits_cents != credits[key]
                or acc.settled_in_count != incoming[key]
                or acc.settled_out_count != outgoing[key]
            ):
                raise AssertionError(f"Account {key} does not reconcile to journals.")
            net[acc.currency] += acc.balance_cents
        if any(net.values()):
            raise AssertionError(f"Unbalanced currency accounts: {net}.")
        return {
            "total_debits_cents": sum(debits.values()),
            "total_credits_cents": sum(credits.values()),
            "opening_system_cents": sum(a.opening_balance_cents for a in accounts.values()),
            "closing_system_cents": sum(balances.values()),
            "opening_offsets_cents": self._opening_offsets.copy(),
            "net_by_currency_cents": net,
            "balanced": True,
        }

    def get_ledger(self) -> list[LedgerEntry]:
        return list(self._ledger)

    def get_failure_log(self) -> list[FailureRecord]:
        return list(self._failure_log)

    def get_settlement_report(self) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for acc in self._accounts.values():
            net_cents = acc.total_credits_cents - acc.total_debits_cents
            rows.append(
                {
                    "account_id": acc.account_id,
                    "owner_name": acc.owner_name,
                    "status": acc.status.value,
                    "currency": acc.currency,
                    "opening_balance": cents_to_dollars_str(acc.opening_balance_cents),
                    "total_debits": cents_to_dollars_str(acc.total_debits_cents),
                    "total_credits": cents_to_dollars_str(acc.total_credits_cents),
                    "net_change": cents_to_dollars_str(net_cents),
                    "closing_balance": cents_to_dollars_str(acc.balance_cents),
                    "settled_out_count": acc.settled_out_count,
                    "settled_in_count": acc.settled_in_count,
                }
            )
        return rows

    def format_ledger_table(self) -> str:
        if not self._ledger:
            return "(ledger is empty)"
        header = (
            f"{'ID':>3} {'JOURNAL':<9} {'PAY ID':<9} {'ACCOUNT':<9} "
            f"{'TYPE':<7} {'AMOUNT':>10} {'BAL AFTER':>11} {'CPTY':<9} {'DESCRIPTION'}"
        )
        divider = "-" * len(header)
        lines = [header, divider]
        for e in self._ledger:
            prefix = "$" if e.currency == "USD" else f"{e.currency} "
            lines.append(
                f"{e.entry_id:>3d} {e.journal_id:<9} {e.payment_id:<9} {e.account_id:<9} "
                f"{e.entry_type:<7} {prefix}{cents_to_dollars_str(e.amount_cents):>9} "
                f"{prefix}{e.balance_after:>10.2f} {e.counterparty_account:<9} {e.description}"
            )
        return "\n".join(lines)

    def format_settlement_table(self) -> str:
        rows = self.get_settlement_report()
        if not rows:
            return "(no accounts)"
        header = (
            f"{'ACCOUNT':<9} {'OWNER':<17} {'STATUS':<7} {'OPENING':>10} "
            f"{'DEBITS':>10} {'CREDITS':>10} {'NET CHG':>10} {'CLOSING':>10} {'OUT/IN':>6}"
        )
        divider = "-" * len(header)
        lines = [header, divider]
        for r in rows:
            prefix = "$" if r["currency"] == "USD" else f"{r['currency']} "
            out_in = f"{r['settled_out_count']}/{r['settled_in_count']}"
            lines.append(
                f"{r['account_id']:<9} {str(r['owner_name']):<17} {r['status']:<7} "
                f"{prefix}{str(r['opening_balance']):>9} {prefix}{str(r['total_debits']):>9} "
                f"{prefix}{str(r['total_credits']):>9} {prefix}{str(r['net_change']):>9} "
                f"{prefix}{str(r['closing_balance']):>9} {out_in:>6}"
            )
        return "\n".join(lines)

    def format_failure_table(self) -> str:
        if not self._failure_log:
            return "(no failures)"
        header = (
            f"{'SEQ':>3} {'PAY ID':<9} {'PAYER':<9} {'PAYEE':<9} "
            f"{'AMOUNT':>9} {'CODE':<19} {'REASON'}"
        )
        divider = "-" * len(header)
        lines = [header, divider]
        for f in self._failure_log:
            lines.append(
                f"{f.failure_seq:>3d} {f.payment_id:<9} {f.payer_account:<9} "
                f"{f.payee_account:<9} {f.attempted_amount:>9} "
                f"{f.failure_code:<19} {f.reason}"
            )
        return "\n".join(lines)
