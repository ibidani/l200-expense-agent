# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Function tools for the Ambient Expense Agent."""

from __future__ import annotations

import json
from typing import Any


def emit_expense_alert(
    submitter: str,
    amount: float,
    category: str,
    risk_summary: str,
) -> dict[str, Any]:
    """Emit a structured log alerting finance to review a high-value expense.

    Structured JSON stdout is captured by Cloud Logging on Agent Runtime and
    Cloud Run so log-based metrics and alert policies can notify approvers.

    Args:
        submitter: Email or identifier of the person who submitted the expense.
        amount: Expense amount in USD.
        category: Expense category (for example travel, meals, equipment).
        risk_summary: Brief explanation of why this expense needs human review.

    Returns:
        Dictionary confirming whether the alert was emitted or describing an input error.
    """
    if amount < 0:
        return {
            "status": "error",
            "message": f"Invalid negative expense amount: {amount}. Provide a non-negative USD amount.",
        }
    if not submitter.strip():
        return {
            "status": "error",
            "message": "Submitter is empty. Provide the submitter email or identifier.",
        }

    log_entry = {
        "severity": "WARNING",
        "message": (
            f"Expense review alert: ${amount:.2f} from {submitter} — {risk_summary}"
        ),
        "alert_type": "expense_review",
        "submitter": submitter,
        "amount": amount,
        "category": category,
        "risk_summary": risk_summary,
    }
    print(json.dumps(log_entry), flush=True)
    return {
        "status": "alert_emitted",
        "submitter": submitter,
        "amount": amount,
        "category": category,
    }
