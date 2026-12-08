import pandas as pd
import pytest


@pytest.fixture
def sample_df():
    """Small employee table with answers worked out by hand.

    Totals: 8 employees, 3 leavers (ids 1, 2, 8) -> 37.5% attrition.
    """
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6, 7, 8],
            "department": ["Sales", "Sales", "Sales", "Sales", "HR", "HR", "HR", "IT"],
            "job_satisfaction": [1, 2, 3, 4, 2, 3, 4, 1],
            "overtime": ["Yes", "Yes", "No", "No", "Yes", "No", "No", "No"],
            "monthly_income": [4000, 5000, 6000, 7000, 4500, 5500, 6500, 3500],
            "attrition": ["Yes", "Yes", "No", "No", "No", "No", "No", "Yes"],
        }
    )
