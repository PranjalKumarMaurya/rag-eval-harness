"""Pre-call spend check against the per-run and total caps; the ledger is the source of truth."""

from rag_eval.llm.ledger import Ledger


class BudgetExceeded(Exception):
    """Raised before a call whose estimated cost would push spend past a cap."""


class BudgetGuard:
    """Checks a call's estimate against the per-run cap and the project-wide total cap."""

    def __init__(self, ledger: Ledger, per_run_cap_usd: float, total_cap_usd: float) -> None:
        self.ledger = ledger
        self.per_run_cap_usd = per_run_cap_usd
        self.total_cap_usd = total_cap_usd

    def check(self, run_id: str, estimate_usd: float) -> None:
        """(run_id, estimate) -> None if the call fits under both caps, else BudgetExceeded."""
        run_spent = self.ledger.run_spend(run_id)
        if run_spent + estimate_usd > self.per_run_cap_usd:
            raise BudgetExceeded(
                f"Run {run_id!r}: spent ${run_spent:.6f} + estimate ${estimate_usd:.6f} "
                f"exceeds per-run cap ${self.per_run_cap_usd:.6f}"
            )
        total_spent = self.ledger.total_spend()
        if total_spent + estimate_usd > self.total_cap_usd:
            raise BudgetExceeded(
                f"All runs: spent ${total_spent:.6f} + estimate ${estimate_usd:.6f} "
                f"exceeds total cap ${self.total_cap_usd:.6f}"
            )
