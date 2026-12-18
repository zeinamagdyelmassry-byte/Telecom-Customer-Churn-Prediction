
"""
Exploratory data analysis for the Telecom Customer
Churn Prediction project.
"""

import argparse

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    MASTER_DATASET_PATH,
    RESULTS_DIR,
    BINARY_TARGET,
    MULTICLASS_TARGET,
)


# =====================================================
# CONFIGURATION
# =====================================================

EDA_RESULTS_DIR = RESULTS_DIR / "eda"
EDA_FIGURES_DIR = EDA_RESULTS_DIR / "figures"

REQUIRED_COLUMNS = [
    BINARY_TARGET,
    MULTICLASS_TARGET,
    "Customer Status",
    "Contract",
    "Internet Type",
    "Payment Method",
    "Tenure in Months",
    "Monthly Charge",
    "Age",
    "Senior Citizen",
]

CORRELATION_EXCLUDED_COLUMNS = [
    "Churn Value",
    "Churn Score",
    "Satisfaction Score",
    "CLTV",
    "Zip Code",
    "Latitude",
    "Longitude",
    "Population",
]


# =====================================================
# 1. DATASET LOADING
# =====================================================

def load_master_dataset():
    """Load and validate the master dataset."""

    if not MASTER_DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Master dataset not found: {MASTER_DATASET_PATH}"
        )

    df = pd.read_csv(MASTER_DATASET_PATH)

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("The master dataset is empty.")

    if not df[BINARY_TARGET].isin(["No", "Yes"]).all():
        raise ValueError("Invalid binary churn labels.")

    print("Dataset loaded successfully.")
    print("Dataset shape:", df.shape)

    return df


# =====================================================
# 2. DATASET OVERVIEW
# =====================================================

def analyze_dataset_overview(df):
    """Return basic dataset characteristics."""

    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "data_types": df.dtypes,
        "missing_values": df.isna().sum(),
    }


# =====================================================
# 3. DISTRIBUTION ANALYSIS
# =====================================================

def analyze_distribution(df, column):
    """Calculate counts and percentages."""

    counts = df[column].value_counts()

    percentages = (
        df[column].value_counts(normalize=True) * 100
    )

    return pd.DataFrame({
        "Count": counts,
        "Percentage": percentages.round(2),
    })


# =====================================================
# 4. CATEGORICAL FEATURE ANALYSIS
# =====================================================

def analyze_churn_rate(df, column):
    """Calculate churn rates by categorical feature."""

    analysis = df.assign(
        ChurnFlag=(df[BINARY_TARGET] == "Yes").astype(int)
    ).groupby(column)["ChurnFlag"].agg(
        Total_Customers="count",
        Churned_Customers="sum",
        Churn_Rate="mean",
    )

    analysis["Churn_Rate"] *= 100

    return analysis


def analyze_internet_type(df):
    """Analyze internet types, including missing values."""

    analysis_df = df.copy()

    analysis_df["Internet Type Analysis"] = (
        analysis_df["Internet Type"]
        .fillna("No Internet Service")
    )

    return analyze_churn_rate(
        analysis_df,
        "Internet Type Analysis",
    )


# =====================================================
# 5. NUMERICAL FEATURE ANALYSIS
# =====================================================

def analyze_numerical_feature(
    df,
    column,
    include_range=True,
):
    """Calculate numerical statistics by churn status."""

    aggregations = {
        "Count": "count",
        "Mean": "mean",
        "Median": "median",
    }

    if include_range:
        aggregations.update({
            "Minimum": "min",
            "Maximum": "max",
        })

    return df.groupby(BINARY_TARGET)[column].agg(
        **aggregations
    )


# =====================================================
# 6. CHURN CATEGORY ANALYSIS
# =====================================================

def analyze_churn_categories(df):
    """Analyze churn categories among churned customers."""

    churned_df = df.loc[
        df[BINARY_TARGET] == "Yes"
    ].copy()

    return analyze_distribution(
        churned_df,
        MULTICLASS_TARGET,
    )


# =====================================================
# 7. CORRELATION ANALYSIS
# =====================================================

def analyze_correlations(df):
    """Calculate Pearson correlations."""

    numeric_df = df.select_dtypes(
        include="number"
    ).copy()

    numeric_df = numeric_df.drop(
        columns=CORRELATION_EXCLUDED_COLUMNS,
        errors="ignore",
    )

    return numeric_df.corr(method="pearson")


# =====================================================
# 8. FIGURE MANAGEMENT
# =====================================================

def finalize_figure(
    fig,
    filename,
    save=False,
    show=False,
):
    """Optionally save or display a figure."""

    try:
        fig.tight_layout()

        if save:

            EDA_FIGURES_DIR.mkdir(
                parents=True,
                exist_ok=True,
            )

            output_path = EDA_FIGURES_DIR / filename

            fig.savefig(
                output_path,
                dpi=300,
                bbox_inches="tight",
            )

            print(f"Figure saved: {output_path}")

        if show:
            plt.show()

    finally:
        plt.close(fig)


# =====================================================
# 9. VISUALIZATION FUNCTIONS
# =====================================================

def plot_distribution(
    df,
    column,
    title,
    filename,
    xlabel,
    ylabel,
    save=False,
    show=False,
    horizontal=False,
    order=None,
    figsize=(7, 5),
):
    """Generate a categorical count plot."""

    fig, ax = plt.subplots(figsize=figsize)

    if horizontal:
        sns.countplot(
            data=df,
            y=column,
            order=order,
            ax=ax,
        )
    else:
        sns.countplot(
            data=df,
            x=column,
            order=order,
            ax=ax,
        )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    finalize_figure(
        fig, filename, save, show
    )


def plot_churn_rate(
    analysis,
    column,
    title,
    filename,
    xlabel,
    rotation=0,
    figsize=(9, 5),
    save=False,
    show=False,
):
    """Generate a categorical churn-rate bar chart."""

    fig, ax = plt.subplots(figsize=figsize)

    sns.barplot(
        data=analysis.reset_index(),
        x=column,
        y="Churn_Rate",
        ax=ax,
    )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Churn Rate (%)")
    ax.set_ylim(0, 100)

    if rotation:
        plt.setp(
            ax.get_xticklabels(),
            rotation=rotation,
            ha="right",
        )

    finalize_figure(
        fig, filename, save, show
    )


def plot_numerical_feature(
    df,
    column,
    title,
    filename,
    ylabel,
    save=False,
    show=False,
):
    """Generate a box plot by churn status."""

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.boxplot(
        data=df,
        x=BINARY_TARGET,
        y=column,
        ax=ax,
    )

    ax.set_title(title)
    ax.set_xlabel("Churn Status")
    ax.set_ylabel(ylabel)

    finalize_figure(
        fig, filename, save, show
    )


def plot_correlations(
    correlation_matrix,
    save=False,
    show=False,
):
    """Generate a Pearson correlation heatmap."""

    fig, ax = plt.subplots(figsize=(13, 9))

    sns.heatmap(
        correlation_matrix,
        cmap="coolwarm",
        center=0,
        annot=True,
        fmt=".2f",
        ax=ax,
    )

    ax.set_title(
        "Correlation Matrix of Numerical Features"
    )

    finalize_figure(
        fig,
        "numerical_correlation_matrix.png",
        save,
        show,
    )


# =====================================================
# 10. GENERATE ALL VISUALIZATIONS
# =====================================================

def generate_visualizations(
    df,
    results,
    save=False,
    show=False,
):
    """Generate the ten original EDA visualizations."""

    plot_distribution(
        df,
        BINARY_TARGET,
        "Customer Churn Distribution",
        "churn_distribution.png",
        "Churn Status",
        "Number of Customers",
        save=save,
        show=show,
    )

    plot_churn_rate(
        results["contract_analysis"],
        "Contract",
        "Churn Rate by Contract Type",
        "churn_by_contract.png",
        "Contract Type",
        save=save,
        show=show,
    )

    plot_churn_rate(
        results["internet_analysis"],
        "Internet Type Analysis",
        "Churn Rate by Internet Type",
        "churn_by_internet_type.png",
        "Internet Type",
        rotation=20,
        save=save,
        show=show,
    )

    plot_churn_rate(
        results["payment_analysis"],
        "Payment Method",
        "Churn Rate by Payment Method",
        "churn_by_payment_method.png",
        "Payment Method",
        rotation=25,
        figsize=(10, 5),
        save=save,
        show=show,
    )

    plot_numerical_feature(
        df,
        "Tenure in Months",
        "Customer Tenure by Churn Status",
        "tenure_by_churn.png",
        "Tenure (Months)",
        save,
        show,
    )

    plot_numerical_feature(
        df,
        "Monthly Charge",
        "Monthly Charges by Churn Status",
        "monthly_charge_by_churn.png",
        "Monthly Charges",
        save,
        show,
    )

    plot_numerical_feature(
        df,
        "Age",
        "Customer Age by Churn Status",
        "age_by_churn.png",
        "Age",
        save,
        show,
    )

    churned_df = df.loc[
        df[BINARY_TARGET] == "Yes"
    ]

    plot_distribution(
        churned_df,
        MULTICLASS_TARGET,
        "Distribution of Churn Categories",
        "churn_category_distribution.png",
        "Number of Customers",
        "Churn Category",
        save=save,
        show=show,
        horizontal=True,
        order=results["category_analysis"].index,
        figsize=(9, 5),
    )

    plot_distribution(
        df,
        "Customer Status",
        "Customer Status Distribution",
        "customer_status_distribution.png",
        "Customer Status",
        "Number of Customers",
        save=save,
        show=show,
    )

    plot_correlations(
        results["correlation_matrix"],
        save,
        show,
    )


# =====================================================
# 11. MAIN EDA PIPELINE
# =====================================================

def main(save_figures=False, show_figures=False):
    """Execute the complete exploratory analysis."""

    print("=" * 60)
    print("TELECOM CUSTOMER CHURN - EDA")
    print("=" * 60)

    df = load_master_dataset()

    overview = analyze_dataset_overview(df)

    print("\nDATASET OVERVIEW")
    print("Rows:", overview["rows"])
    print("Columns:", overview["columns"])

    results = {
        "churn_distribution":
            analyze_distribution(df, BINARY_TARGET),

        "contract_analysis":
            analyze_churn_rate(df, "Contract"),

        "internet_analysis":
            analyze_internet_type(df),

        "payment_analysis":
            analyze_churn_rate(df, "Payment Method"),

        "tenure_analysis":
            analyze_numerical_feature(
                df, "Tenure in Months"
            ),

        "charges_analysis":
            analyze_numerical_feature(
                df, "Monthly Charge"
            ),

        "age_analysis":
            analyze_numerical_feature(
                df, "Age", include_range=False
            ),

        "senior_analysis":
            analyze_churn_rate(df, "Senior Citizen"),

        "category_analysis":
            analyze_churn_categories(df),

        "status_analysis":
            df["Customer Status"].value_counts(),

        "correlation_matrix":
            analyze_correlations(df),
    }

    for name, result in results.items():

        print("\n" + "=" * 60)
        print(name.replace("_", " ").upper())
        print("=" * 60)

        if name == "correlation_matrix":
            print("Matrix shape:", result.shape)
        else:
            print(result.round(2).to_string())

    if save_figures or show_figures:

        generate_visualizations(
            df,
            results,
            save=save_figures,
            show=show_figures,
        )

    else:
        print(
            "\nAnalysis-only mode: "
            "no figures generated or saved."
        )

    print("\nEDA completed successfully.")

    return results


# =====================================================
# COMMAND-LINE ENTRY POINT
# =====================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Telecom customer churn EDA"
    )

    parser.add_argument(
        "--save-figures",
        action="store_true",
        help="Save EDA visualizations as PNG files",
    )

    parser.add_argument(
        "--show-figures",
        action="store_true",
        help="Display EDA visualizations interactively",
    )

    args = parser.parse_args()

    main(
        save_figures=args.save_figures,
        show_figures=args.show_figures,
    )
