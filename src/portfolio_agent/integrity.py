from __future__ import annotations

import pandas as pd

from .database import PortfolioDatabase


INTEGRITY_SQL = """
WITH ordered AS (
    SELECT h.*,
           LAG(amount_due) OVER (
               PARTITION BY loan_id ORDER BY record_date, month_on_book
           ) AS prior_amount_due,
           LAG(amount_paid) OVER (
               PARTITION BY loan_id ORDER BY record_date, month_on_book
           ) AS prior_amount_paid
    FROM history h
), checks AS (
    SELECT 'duplicate_loan_date' AS check_name,
           (SELECT COUNT(*) FROM (
               SELECT loan_id, record_date
               FROM history
               GROUP BY loan_id, record_date
               HAVING COUNT(*) > 1
           )) AS failing_rows,
           'One snapshot per loan and reporting date' AS expectation
    UNION ALL
    SELECT 'negative_financial_values',
           (SELECT COUNT(*) FROM history WHERE amount_due < 0 OR amount_paid < 0)
           + (SELECT COUNT(*) FROM loans
              WHERE principal < 0 OR total_principal_interest < 0 OR monthly_rate < 0),
           'Principal, due, paid, interest total and rate are non-negative'
    UNION ALL
    SELECT 'cumulative_due_decrease',
           (SELECT COUNT(*) FROM ordered WHERE amount_due < prior_amount_due),
           'Cumulative amount_due never decreases within a loan'
    UNION ALL
    SELECT 'cumulative_paid_decrease',
           (SELECT COUNT(*) FROM ordered WHERE amount_paid < prior_amount_paid),
           'Cumulative amount_paid never decreases within a loan'
    UNION ALL
    SELECT 'reschedule_flag_end_date',
           (SELECT COUNT(*) FROM loans
            WHERE (reschedule_flag = 1 AND (
                       rescheduled_end_date IS NULL OR rescheduled_end_date <= original_end_date
                   ))
               OR (COALESCE(reschedule_flag, 0) = 0 AND rescheduled_end_date IS NOT NULL)),
           'Rescheduled loans have a later revised end date and other loans do not'
    UNION ALL
    SELECT 'status_lateness_consistency',
           (SELECT COUNT(*) FROM history
            WHERE (status = 'Current' AND days_late > 0)
               OR (status IN ('PAR', 'PAR30', 'PAR60') AND days_late <= 0)
               OR (status = 'Paid-off' AND days_late > 0)
               OR (status = 'Write-off' AND days_late <= 0)),
           'Current/Paid-off rows are not late and PAR/Write-off rows are late'
)
SELECT check_name, expectation, failing_rows,
       CASE WHEN failing_rows = 0 THEN 'pass' ELSE 'fail' END AS status
FROM checks
ORDER BY check_name
"""


def run_integrity_checks(db: PortfolioDatabase) -> pd.DataFrame:
    """Run deterministic dataset checks without sending any data to the LLM."""

    return db.query(INTEGRITY_SQL, max_rows=100).data
