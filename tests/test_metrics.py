import pandas as pd
import pytest

from src.metrics import (
    attrition_rate,
    attrition_by_department,
    attrition_by_overtime,
    average_income_by_attrition,
    satisfaction_summary,
)


# ---------- attrition_rate ----------

def test_attrition_rate_returns_expected_percent(sample_df):
    assert attrition_rate(sample_df) == 37.5  # 3 of 8 left


def test_attrition_rate_when_nobody_leaves(sample_df):
    sample_df["attrition"] = "No"
    assert attrition_rate(sample_df) == 0.0


def test_attrition_rate_when_everybody_leaves(sample_df):
    sample_df["attrition"] = "Yes"
    assert attrition_rate(sample_df) == 100.0


def test_attrition_rate_rounds_to_two_decimals():
    df = pd.DataFrame({"employee_id": [1, 2, 3], "attrition": ["Yes", "No", "No"]})
    assert attrition_rate(df) == 33.33  # 1 of 3


# ---------- attrition_by_department ----------

def test_attrition_by_department_returns_expected_columns(sample_df):
    result = attrition_by_department(sample_df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_values_and_order(sample_df):
    result = attrition_by_department(sample_df)
    # Highest attrition rate first: IT 1/1, Sales 2/4, HR 0/3
    assert result["department"].tolist() == ["IT", "Sales", "HR"]
    assert result["employees"].tolist() == [1, 4, 3]
    assert result["leavers"].tolist() == [1, 2, 0]
    assert result["attrition_rate"].tolist() == [100.0, 50.0, 0.0]


# ---------- attrition_by_overtime ----------

def test_attrition_by_overtime_values(sample_df):
    result = attrition_by_overtime(sample_df).set_index("overtime")
    assert list(result.columns) == ["employees", "leavers", "attrition_rate"]
    assert result.loc["No", "employees"] == 5
    assert result.loc["No", "leavers"] == 1
    assert result.loc["No", "attrition_rate"] == 20.0
    assert result.loc["Yes", "employees"] == 3
    assert result.loc["Yes", "leavers"] == 2
    assert result.loc["Yes", "attrition_rate"] == 66.67


# ---------- average_income_by_attrition ----------

def test_average_income_by_attrition_values(sample_df):
    result = average_income_by_attrition(sample_df)
    assert list(result.columns) == ["attrition", "avg_monthly_income"]
    incomes = result.set_index("attrition")["avg_monthly_income"]
    assert incomes["No"] == 5900.0     # (6000+7000+4500+5500+6500) / 5
    assert incomes["Yes"] == 4166.67   # (4000+5000+3500) / 3


# ---------- satisfaction_summary ----------

def test_satisfaction_summary_returns_expected_columns(sample_df):
    result = satisfaction_summary(sample_df)
    assert list(result.columns) == ["job_satisfaction", "total_employees", "leavers", "attrition_rate"]


def test_satisfaction_summary_values_and_order(sample_df):
    result = satisfaction_summary(sample_df)
    assert result["job_satisfaction"].tolist() == [1, 2, 3, 4]  # lowest score first
    assert result["total_employees"].tolist() == [2, 2, 2, 2]
    assert result["leavers"].tolist() == [2, 1, 0, 0]
    assert result["attrition_rate"].tolist() == [100.0, 50.0, 0.0, 0.0]


def test_satisfaction_summary_rate_uses_group_size():
    # Satisfaction 1: 2 of 2 left (100%). Satisfaction 4: 1 of 4 left (25%).
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "job_satisfaction": [1, 1, 4, 4, 4, 4],
            "attrition": ["Yes", "Yes", "Yes", "No", "No", "No"],
        }
    )
    result = satisfaction_summary(df).set_index("job_satisfaction")
    assert result.loc[1, "attrition_rate"] == 100.0
    assert result.loc[4, "attrition_rate"] == 25.0


# ---------- rules that must hold for every grouped table ----------

GROUPED_METRICS = [
    (attrition_by_department, "employees"),
    (attrition_by_overtime, "employees"),
    (satisfaction_summary, "total_employees"),
]


@pytest.mark.parametrize("metric, count_col", GROUPED_METRICS)
def test_groups_add_up_to_whole_company(sample_df, metric, count_col):
    result = metric(sample_df)
    assert result[count_col].sum() == len(sample_df)
    assert result["leavers"].sum() == (sample_df["attrition"] == "Yes").sum()


@pytest.mark.parametrize("metric, count_col", GROUPED_METRICS)
def test_rates_are_valid_percentages_and_match_counts(sample_df, metric, count_col):
    result = metric(sample_df)
    assert result["attrition_rate"].between(0, 100).all()
    expected = (result["leavers"] / result[count_col] * 100).round(2)
    assert result["attrition_rate"].tolist() == expected.tolist()


@pytest.mark.parametrize(
    "metric",
    [
        attrition_rate,
        attrition_by_department,
        attrition_by_overtime,
        average_income_by_attrition,
        satisfaction_summary,
    ],
)
def test_metrics_do_not_modify_input(sample_df, metric):
    before = sample_df.copy()
    metric(sample_df)
    pd.testing.assert_frame_equal(sample_df, before)
