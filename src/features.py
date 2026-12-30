"""Create the derived features."""
import numpy as np


def add_features(df):
    df = df.copy()
    # log1p because very small salaries make the raw ratio huge
    df["BalanceSalaryRatio"] = np.log1p(df["Balance"] / df["EstimatedSalary"])
    df["ProductDensity"] = df["NumOfProducts"] / (df["Tenure"] + 1)
    df["EngagementProduct"] = df["IsActiveMember"] * df["NumOfProducts"]
    df["AgeTenure"] = df["Age"] * df["Tenure"]
    return df