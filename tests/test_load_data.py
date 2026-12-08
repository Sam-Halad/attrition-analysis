import pandas as pd
import pytest

from src.load_data import REQUIRED_COLUMNS, load_employee_data, clean_employee_data
from src.metrics import (
    attrition_rate,
    attrition_by_department,
    attrition_by_overtime,
    average_income_by_attrition,
    satisfaction_summary,
)

CSV_PATH = "data/employees.csv"


def make_raw_row(**overrides):
    row = {
        "employee_id": 1,
        "department": "Sales",
        "age": 30,
        "monthly_income": 5000,
        "job_satisfaction": 3,
        "overtime": "No",
        "travel_frequency": "Rarely",
        "years_at_company": 4,
        "attrition": "No",
    }
    row.update(overrides)
    return row


# ---------- clean_employee_data ----------

def test_clean_raises_when_columns_are_missing():
    df = pd.DataFrame([make_raw_row()]).drop(columns=["overtime", "attrition"])
    with pytest.raises(ValueError, match="overtime"):
        clean_employee_data(df)


def test_clean_strips_spaces_and_standardizes_attrition():
    df = pd.DataFrame(
        [
            make_raw_row(employee_id=1, department=" Sales ", attrition=" yes "),
            make_raw_row(employee_id=2, attrition="NO"),
        ]
    )
    cleaned = clean_employee_data(df)
    assert cleaned["department"].tolist() == ["Sales", "Sales"]
    assert cleaned["attrition"].tolist() == ["Yes", "No"]


def test_clean_fills_missing_values_with_documented_defaults():
    df = pd.DataFrame(
        [
            make_raw_row(employee_id=1, monthly_income=4000),
            make_raw_row(employee_id=2, monthly_income=6000),
            make_raw_row(
                employee_id=3,
                department=None,
                overtime=None,
                travel_frequency=None,
                job_satisfaction=None,
                monthly_income=None,
            ),
        ]
    )
    filled = clean_employee_data(df).iloc[2]
    assert filled["department"] == "Unknown"
    assert filled["overtime"] == "No"
    assert filled["travel_frequency"] == "Rarely"
    assert filled["job_satisfaction"] == 3
    assert filled["monthly_income"] == 5000  # median of 4000 and 6000


def test_clean_does_not_modify_original():
    df = pd.DataFrame([make_raw_row(department=" Sales ", attrition="yes")])
    before = df.copy()
    clean_employee_data(df)
    pd.testing.assert_frame_equal(df, before)


# ---------- real data file ----------

def test_real_csv_has_expected_shape_and_valid_values():
    df = load_employee_data(CSV_PATH)
    assert len(df) == 30
    assert set(REQUIRED_COLUMNS) <= set(df.columns)
    assert df["employee_id"].is_unique
    assert df[REQUIRED_COLUMNS].notna().all().all()
    assert set(df["attrition"]) == {"Yes", "No"}
    assert set(df["overtime"]) == {"Yes", "No"}
    assert df["job_satisfaction"].between(1, 4).all()


def test_real_csv_metrics_match_hand_counts():
    # Expected numbers were counted independently from data/employees.csv.
    df = clean_employee_data(load_employee_data(CSV_PATH))

    assert attrition_rate(df) == 43.33  # 13 of 30

    dept = attrition_by_department(df).set_index("department")
    assert dept["leavers"].to_dict() == {
        "Sales": 3, "Support": 3, "Operations": 2, "HR": 2, "IT": 2, "Finance": 1,
    }
    assert (dept["employees"] == 5).all()

    overtime = attrition_by_overtime(df).set_index("overtime")
    assert overtime.loc["Yes", "employees"] == 13
    assert overtime.loc["Yes", "leavers"] == 13
    assert overtime.loc["No", "employees"] == 17
    assert overtime.loc["No", "leavers"] == 0

    income = average_income_by_attrition(df).set_index("attrition")["avg_monthly_income"]
    assert income["No"] == 6311.76
    assert income["Yes"] == 4415.38

    sat = satisfaction_summary(df).set_index("job_satisfaction")
    assert sat["total_employees"].to_dict() == {1: 2, 2: 11, 3: 9, 4: 8}
    assert sat["attrition_rate"].to_dict() == {1: 100.0, 2: 100.0, 3: 0.0, 4: 0.0}
