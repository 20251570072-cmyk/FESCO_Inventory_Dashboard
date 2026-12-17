from unittest import result

from statsmodels.tsa.statespace.sarimax import SARIMAX
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import numpy as np
from typing import Any, cast

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="FESCO | Data Analytics Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# DATASET CONFIGURATION
# ==========================================

DATA_PATH = Path("data/FESCO_Retail_Dataset.xlsx")


@st.cache_data
def load_data():
    return pd.read_excel(DATA_PATH, sheet_name="Daily_Operations")


df = load_data()


# Load UAE retail calendar
@st.cache_data
def load_calendar():
    calendar = pd.read_excel(DATA_PATH, sheet_name="Calendar")

    calendar["Date"] = pd.to_datetime(calendar["Date"])

    return calendar


calendar_df = load_calendar()

# Connect historical calendar features to daily operations
EVENT_COLUMNS = [
    "Is_Weekend_Shopping_Day",
    "Is_Pre_Ramadan",
    "Is_Ramadan",
    "Is_Eid_Al_Fitr",
    "Is_Eid_Al_Adha",
    "Is_UAE_National_Day",
    "Is_Back_to_School",
    "Is_Summer",
]

df = df.merge(
    calendar_df[["Date"] + EVENT_COLUMNS], on="Date", how="left", validate="many_to_one"
)

# Check that every historical record has calendar information
if df[EVENT_COLUMNS].isna().any().any():
    st.error("Some historical records are missing calendar features.")
else:
    st.success("Historical calendar features connected successfully.")


# Generate future UAE retail calendar for forecasting
def build_future_calendar(start_date, end_date):

    future = pd.DataFrame({"Date": pd.date_range(start_date, end_date, freq="D")})

    # Initialise event flags
    event_flags = [
        "Is_Pre_Ramadan",
        "Is_Ramadan",
        "Is_Eid_Al_Fitr",
        "Is_Eid_Al_Adha",
        "Is_UAE_National_Day",
        "Is_Back_to_School",
        "Is_Summer",
    ]

    for flag in event_flags:
        future[flag] = False

    # Expected Islamic dates (subject to moon sighting)
    islamic_events = {
        2027: {
            "ramadan": ("2027-02-08", "2027-03-08"),
            "eid_fitr": ("2027-03-09", "2027-03-11"),
            "eid_adha": ("2027-05-16", "2027-05-18"),
        },
        2028: {
            "ramadan": ("2028-01-28", "2028-02-25"),
            "eid_fitr": ("2028-02-26", "2028-02-28"),
            "eid_adha": ("2028-05-05", "2028-05-07"),
        },
        2029: {
            "ramadan": ("2029-01-16", "2029-02-13"),
            "eid_fitr": ("2029-02-14", "2029-02-16"),
            "eid_adha": ("2029-04-24", "2029-04-26"),
        },
    }

    for year, events in islamic_events.items():

        ramadan_start = pd.Timestamp(events["ramadan"][0])
        ramadan_end = pd.Timestamp(events["ramadan"][1])

        future.loc[
            future["Date"].between(
                ramadan_start - pd.Timedelta(days=14),
                ramadan_start - pd.Timedelta(days=1),
            ),
            "Is_Pre_Ramadan",
        ] = True

        future.loc[future["Date"].between(ramadan_start, ramadan_end), "Is_Ramadan"] = (
            True
        )

        future.loc[
            future["Date"].between(
                pd.Timestamp(events["eid_fitr"][0]), pd.Timestamp(events["eid_fitr"][1])
            ),
            "Is_Eid_Al_Fitr",
        ] = True

        future.loc[
            future["Date"].between(
                pd.Timestamp(events["eid_adha"][0]), pd.Timestamp(events["eid_adha"][1])
            ),
            "Is_Eid_Al_Adha",
        ] = True

    # Summer: June to September
    future["Is_Summer"] = future["Date"].dt.month.isin([6, 7, 8, 9])

    # UAE National Day / Eid Al-Etihad period
    future["Is_UAE_National_Day"] = (future["Date"].dt.month == 12) & (
        future["Date"].dt.day.between(1, 3)
    )

    # Published UAE student start dates
    school_starts = {
        2027: "2027-08-30",
        2028: "2028-08-28",
        # 2029 is a modelling estimate, not an official date
        2029: "2029-08-27",
    }

    for year, start in school_starts.items():
        school_start = pd.Timestamp(start)

        future.loc[
            future["Date"].between(
                school_start - pd.Timedelta(days=14),
                school_start + pd.Timedelta(days=14),
            ),
            "Is_Back_to_School",
        ] = True

    # UAE weekend-shopping assumption: Friday to Sunday
    future["Weekday"] = future["Date"].dt.day_name()

    future["Is_Weekend_Shopping_Day"] = future["Date"].dt.dayofweek.isin([4, 5, 6])

    # Assign one primary event to each date
    conditions = [
        future["Is_Pre_Ramadan"],
        future["Is_Ramadan"],
        future["Is_Eid_Al_Fitr"],
        future["Is_Eid_Al_Adha"],
        future["Is_UAE_National_Day"],
        future["Is_Back_to_School"],
        future["Is_Summer"],
    ]

    event_names = [
        "Pre-Ramadan",
        "Ramadan",
        "Eid Al-Fitr",
        "Eid Al-Adha",
        "UAE National Day",
        "Back-to-School",
        "Summer",
    ]

    future["Primary_Event"] = np.select(
        conditions, event_names, default="Regular Trading"
    )

    return future


# Forecast calendar: December 2026 to November 2029
future_calendar = build_future_calendar(
    df["Date"].max() + pd.Timedelta(days=1), "2029-11-30"
)

future_features = future_calendar.set_index("Date")[EVENT_COLUMNS].astype(int)


def prepare_demand_series(data, branch, product):
    series = data[(data["Branch_Name"] == branch) & (data["Product"] == product)].copy()

    series = series.sort_values("Date")

    series = series.set_index("Date")["Demand_Units"].asfreq("D").fillna(0)

    return series


def prepare_forecast_features(data):
    features = data[
        [
            "Date",
            "Is_Weekend_Shopping_Day",
            "Is_Pre_Ramadan",
            "Is_Ramadan",
            "Is_Eid_Al_Fitr",
            "Is_Eid_Al_Adha",
            "Is_UAE_National_Day",
            "Is_Back_to_School",
            "Is_Summer",
        ]
    ].drop_duplicates(subset=["Date"])

    features = features.sort_values("Date").set_index("Date")

    return features.astype(int)


def train_demand_model(series, features, forecast_features):
    model = SARIMAX(
        series,
        exog=features,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )

    fitted_model = cast(Any, model.fit(disp=False, maxiter=50))

    forecast_result = fitted_model.get_forecast(
        steps=len(forecast_features), exog=forecast_features
    )

    forecast_values = forecast_result.predicted_mean.clip(lower=0)
    confidence = forecast_result.conf_int()

    return fitted_model, forecast_values, confidence


def evaluate_demand_model(series, features):
    split_point = int(len(series) * 0.85)

    train_series = series.iloc[:split_point]
    test_series = series.iloc[split_point:]

    train_features = features.iloc[:split_point]
    test_features = features.iloc[split_point:]

    model = SARIMAX(
        train_series,
        exog=train_features,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )

    fitted_model = cast(Any, model.fit(disp=False, maxiter=50))

    predictions = fitted_model.get_forecast(
        steps=len(test_series), exog=test_features
    ).predicted_mean.clip(lower=0)

    actual = test_series.to_numpy()
    predicted = predictions.to_numpy()

    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))

    total_actual = np.sum(np.abs(actual))

    wape = (
        np.sum(np.abs(actual - predicted)) / total_actual * 100
        if total_actual != 0
        else np.nan
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "WAPE": wape,
        "Training Records": len(train_series),
        "Testing Records": len(test_series),
        "Test Predictions": predictions,
    }


PO_PATH = Path("data/Purchase_Orders.csv")


@st.cache_data
def load_purchase_orders():
    po = pd.read_csv(PO_PATH)

    po["Order_Date"] = pd.to_datetime(po["Order_Date"])
    po["Expected_Delivery_Date"] = pd.to_datetime(po["Expected_Delivery_Date"])
    po["Actual_Delivery_Date"] = pd.to_datetime(po["Actual_Delivery_Date"])

    return po


po_df = load_purchase_orders()


# Load replenishment planning data
@st.cache_data
def load_replenishment():
    replenishment = pd.read_excel(DATA_PATH, sheet_name="Replenishment")
    return replenishment


replenishment_df = load_replenishment()


# Ensure dates are interpreted correctly
df["Date"] = pd.to_datetime(df["Date"])

# ==========================================
# FESCO DATA ANALYTICS DASHBOARD
# ==========================================

st.set_page_config(
    page_title="FESCO | Data Analytics Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# CUSTOM STYLING
# ==========================================


st.markdown(
    """
<style>
    /* Main application */
    .stApp {
        background: #F3F6FA;
        color: #172B45;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1600px;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #14243A;
        border-right: 1px solid #263B54;
    }

    [data-testid="stSidebar"] * {
        color: #E8EFF7;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        font-size: 14px;
        font-weight: 500;
    }

    /* Headings */
    h1, h2, h3 {
        color: #172B45 !important;
        letter-spacing: -0.5px;
    }

    h1 {
        font-size: 30px !important;
        font-weight: 750 !important;
    }

    h2 {
        font-size: 22px !important;
        font-weight: 700 !important;
    }

    h3 {
        font-size: 17px !important;
        font-weight: 650 !important;
    }

    /* KPI cards */
    .metric-card {
        background: #FFFFFF;
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #E3EAF2;
        box-shadow: 0 2px 8px rgba(20, 36, 58, 0.035);
        min-height: 120px;
    }

    .metric-title {
        color: #718096;
        font-size: 12px;
        font-weight: 650;
        letter-spacing: 0.5px;
    }

    .metric-value {
        color: #172B45;
        font-size: 29px;
        font-weight: 750;
        margin-top: 8px;
    }

    /* Project label */
    .project-label {
        background: #E7F3F3;
        color: #147D7A;
        padding: 7px 11px;
        border-radius: 5px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.4px;
    }

    .dashboard-subtitle {
        color: #718096;
        font-size: 14px;
    }

    /* Dividers */
    hr {
        border-color: #E1E8F0;
    }

    /* Tables */
    [data-testid="stDataFrame"] {
        border: 1px solid #E3EAF2;
        border-radius: 9px;
    }

    /* Buttons */
    .stButton button {
        border-radius: 7px;
        font-weight: 600;
    }

</style>
""",
    unsafe_allow_html=True,
)

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.image("assets/fesco_logo.webp", width=135)

    st.markdown(
        """
        <div style="
            color: #A8B8CC;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 1.5px;
            margin-top: 8px;
            margin-bottom: 30px;
        ">
            DATA ANALYTICS
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Inventory",
            "Branches",
            "Suppliers",
            "Forecasting",
            "Replenishment",
        ],
    )

    st.divider()

    st.caption("SYSTEM STATUS")
    st.success("Dashboard interface active")

    st.caption("Academic project · Simulated data")

# ==========================================
# HEADER
# ==========================================

header_col1, header_col2 = st.columns([5, 2])

with header_col1:

    st.title("Data Analytics Dashboard")

    st.markdown(
        '<p class="dashboard-subtitle">'
        "Retail operations, stock performance and demand planning"
        "</p>",
        unsafe_allow_html=True,
    )

with header_col2:

    st.markdown(
        '<div style="text-align:right; padding-top:15px;">'
        '<span class="project-label">'
        "ACADEMIC PROJECT · SIMULATED DATA"
        "</span></div>",
        unsafe_allow_html=True,
    )

st.divider()


# ==========================================
# OVERVIEW
# ==========================================

if page == "Overview":

    st.subheader("Operational Overview")
    st.caption("Explore retail performance using the filters below.")

    # ==========================================
    # INTERACTIVE FILTERS
    # ==========================================

    filter1, filter2, filter3, filter4 = st.columns(4)

    with filter1:
        date_range = st.date_input(
            "Date Range",
            value=(df["Date"].min().date(), df["Date"].max().date()),
            min_value=df["Date"].min().date(),
            max_value=df["Date"].max().date(),
        )

    with filter2:
        emirates = ["All Emirates"] + sorted(df["Emirate"].dropna().unique().tolist())

        selected_emirate = st.selectbox("Emirate", emirates)

    # Filter branches according to emirate
    branch_source = df.copy()

    if selected_emirate != "All Emirates":
        branch_source = branch_source[branch_source["Emirate"] == selected_emirate]

    with filter3:
        branches = ["All Branches"] + sorted(
            branch_source["Branch_Name"].dropna().unique().tolist()
        )

        selected_branch = st.selectbox("Branch", branches)

    with filter4:
        categories = ["All Categories"] + sorted(
            df["Category"].dropna().unique().tolist()
        )

        selected_category = st.selectbox("Product Category", categories)

    # ==========================================
    # APPLY FILTERS
    # ==========================================

    filtered_df = df.copy()

    if len(date_range) == 2:
        start_date, end_date = date_range

        filtered_df = filtered_df[
            (filtered_df["Date"].dt.date >= start_date)
            & (filtered_df["Date"].dt.date <= end_date)
        ]

    if selected_emirate != "All Emirates":
        filtered_df = filtered_df[filtered_df["Emirate"] == selected_emirate]

    if selected_branch != "All Branches":
        filtered_df = filtered_df[filtered_df["Branch_Name"] == selected_branch]

    if selected_category != "All Categories":
        filtered_df = filtered_df[filtered_df["Category"] == selected_category]

    st.divider()

    st.caption("Live analysis of the simulated retail operations dataset.")

    # Calculate key performance indicators
    total_sales = filtered_df["Quantity_Sold_Units"].sum()
    total_waste = filtered_df["Wasted_Quantity_Units"].sum()
    total_revenue = filtered_df["Revenue_AED"].sum()
    total_waste_cost = filtered_df["Waste_Cost_AED"].sum()

    # Display KPI cards
    col1, col2, col3, col4 = st.columns(4)

    metrics = [
        (col1, "TOTAL UNITS SOLD", f"{total_sales:,.0f}", "Units sold"),
        (
            col2,
            "TOTAL REVENUE",
            f"AED {total_revenue / 1_000_000:.2f}M",
            "Sales revenue",
        ),
        (col3, "INVENTORY WASTE", f"{total_waste:,.0f}", "Units wasted"),
        (
            col4,
            "WASTE COST",
            f"AED {total_waste_cost / 1_000:.1f}K",
            "Estimated waste value",
        ),
    ]

    for col, title, value, description in metrics:
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">{title}</div>
                    <div class="metric-value">{value}</div>
                    <div class="metric-title">{description}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")

    # Monthly sales performance
    monthly_sales = filtered_df.groupby(["Year", "Month"], as_index=False).agg(
        Revenue=("Revenue_AED", "sum"), Units_Sold=("Quantity_Sold_Units", "sum")
    )

    monthly_sales["Period"] = (
        monthly_sales["Year"].astype(str)
        + "-"
        + monthly_sales["Month"].astype(str).str.zfill(2)
    )

    # Monthly waste performance
    monthly_waste = filtered_df.groupby(["Year", "Month"], as_index=False).agg(
        Waste=("Wasted_Quantity_Units", "sum"), Waste_Cost=("Waste_Cost_AED", "sum")
    )

    monthly_waste["Period"] = (
        monthly_waste["Year"].astype(str)
        + "-"
        + monthly_waste["Month"].astype(str).str.zfill(2)
    )

    left, right = st.columns(2)

    with left:
        st.subheader("Sales Performance")

        sales_chart = px.line(
            monthly_sales,
            x="Period",
            y="Revenue",
            markers=True,
            title="Monthly Revenue",
            labels={"Period": "Month", "Revenue": "Revenue (AED)"},
        )

        sales_chart.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            font_color="#172B45",
            margin=dict(l=15, r=15, t=55, b=15),
        )

        st.plotly_chart(sales_chart, use_container_width=True)

    with right:
        st.subheader("Inventory Performance")

        waste_chart = px.bar(
            monthly_waste,
            x="Period",
            y="Waste",
            title="Monthly Inventory Waste",
            labels={"Period": "Month", "Waste": "Wasted Units"},
        )

        waste_chart.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            font_color="#172B45",
            margin=dict(l=15, r=15, t=55, b=15),
        )

        st.plotly_chart(waste_chart, use_container_width=True)

    # Operational alerts
    st.subheader("Operational Alerts")

    stockouts = (filtered_df["Stockout_Flag"] == True).sum()
    lost_sales = filtered_df["Lost_Sales_Units"].sum()

    alert_col1, alert_col2 = st.columns(2)

    with alert_col1:
        st.metric("Stockout Records", f"{stockouts:,}")

    with alert_col2:
        st.metric("Lost Sales (Units)", f"{lost_sales:,.0f}")


# ==========================================
# OTHER DASHBOARD PAGES
# ==========================================


elif page == "Inventory":

    st.title("Inventory Management")
    st.caption("Monitor stock availability, inventory discrepancies and product waste.")

    # ==========================================
    # INVENTORY KPIs
    # ==========================================

    average_stock = df["Closing_Stock_Units"].mean()

    stockout_records = (df["Stockout_Flag"] == True).sum()

    lost_sales = df["Lost_Sales_Units"].sum()

    audit_records = df[df["Stock_Audit_Performed"] == True]

    if len(audit_records) > 0:
        accurate_audits = (audit_records["Stock_Discrepancy_Units"] == 0).sum()

        stock_accuracy = (accurate_audits / len(audit_records)) * 100
    else:
        stock_accuracy = 0

    # ==========================================
    # KPI DISPLAY
    # ==========================================

    col1, col2, col3, col4 = st.columns(4)

    inventory_metrics = [
        (
            col1,
            "AVERAGE CLOSING STOCK",
            f"{average_stock:,.0f}",
            "Units per daily record",
        ),
        (col2, "STOCKOUT RECORDS", f"{stockout_records:,}", "Records with stockouts"),
        (col3, "LOST SALES", f"{lost_sales:,}", "Unfulfilled demand units"),
        (
            col4,
            "EXACT-MATCH AUDITS",
            f"{stock_accuracy:.1f}%",
            "Audits with zero discrepancy",
        ),
    ]

    for col, title, value, description in inventory_metrics:

        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">{title}</div>
                    <div class="metric-value">{value}</div>
                    <div class="metric-title">{description}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")

    # ==========================================
    # PRODUCT STOCK ANALYSIS
    # ==========================================

    stock_by_product = (
        df.groupby("Product", as_index=False)
        .agg(
            Average_Stock=("Closing_Stock_Units", "mean"),
            Total_Sold=("Quantity_Sold_Units", "sum"),
        )
        .sort_values("Average_Stock", ascending=False)
    )

    waste_by_product = (
        df.groupby("Product", as_index=False)
        .agg(Total_Waste=("Wasted_Quantity_Units", "sum"))
        .sort_values("Total_Waste", ascending=False)
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Average Stock by Product")

        stock_chart = px.bar(
            stock_by_product,
            x="Product",
            y="Average_Stock",
            title="Average Daily Closing Stock",
            labels={"Product": "Product", "Average_Stock": "Average Stock (Units)"},
        )

        stock_chart.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            font_color="#172B45",
            xaxis_tickangle=-35,
            margin=dict(l=15, r=15, t=55, b=15),
        )

        st.plotly_chart(stock_chart, use_container_width=True)

    with right:

        st.subheader("Waste by Product")

        waste_chart = px.bar(
            waste_by_product,
            x="Product",
            y="Total_Waste",
            title="Total Wasted Units",
            labels={"Product": "Product", "Total_Waste": "Wasted Units"},
        )

        waste_chart.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            font_color="#172B45",
            xaxis_tickangle=-35,
            margin=dict(l=15, r=15, t=55, b=15),
        )

        st.plotly_chart(waste_chart, use_container_width=True)

    # ==========================================
    # INVENTORY RECORDS
    # ==========================================

    st.subheader("Product Inventory Summary")

    inventory_summary = (
        df.groupby(["Category", "Product"], as_index=False)
        .agg(
            Average_Closing_Stock=("Closing_Stock_Units", "mean"),
            Units_Sold=("Quantity_Sold_Units", "sum"),
            Units_Wasted=("Wasted_Quantity_Units", "sum"),
            Lost_Sales=("Lost_Sales_Units", "sum"),
        )
        .round(2)
    )

    st.dataframe(inventory_summary, use_container_width=True, hide_index=True)


elif page == "Branches":

    st.title("Branch Performance")
    st.caption(
        "Compare sales, revenue, inventory waste and stock availability "
        "across the five simulated supermarket branches."
    )

    # ==========================================
    # BRANCH PERFORMANCE DATA
    # ==========================================

    branch_summary = df.groupby(
        ["Branch_ID", "Branch_Name", "Emirate"], as_index=False
    ).agg(
        Revenue=("Revenue_AED", "sum"),
        Units_Sold=("Quantity_Sold_Units", "sum"),
        Units_Wasted=("Wasted_Quantity_Units", "sum"),
        Waste_Cost=("Waste_Cost_AED", "sum"),
        Lost_Sales=("Lost_Sales_Units", "sum"),
        Stockout_Records=("Stockout_Flag", "sum"),
        Average_Stock=("Closing_Stock_Units", "mean"),
    )

    branch_summary["Waste_Rate"] = (
        branch_summary["Units_Wasted"]
        / (branch_summary["Units_Sold"] + branch_summary["Units_Wasted"]).replace(0, 1)
    ) * 100

    branch_summary = branch_summary.sort_values("Revenue", ascending=False)

    # ==========================================
    # BRANCH FILTER
    # ==========================================

    selected_emirate_branch = st.selectbox(
        "Filter by Emirate",
        ["All Emirates"] + sorted(branch_summary["Emirate"].unique().tolist()),
        key="branch_emirate_filter",
    )

    if selected_emirate_branch != "All Emirates":
        branch_view = branch_summary[
            branch_summary["Emirate"] == selected_emirate_branch
        ].copy()
    else:
        branch_view = branch_summary.copy()

    st.divider()

    # ==========================================
    # BRANCH KPIs
    # ==========================================

    total_branch_revenue = branch_view["Revenue"].sum()
    total_branch_sales = branch_view["Units_Sold"].sum()
    total_branch_waste = branch_view["Units_Wasted"].sum()
    average_branch_waste_rate = branch_view["Waste_Rate"].mean()

    col1, col2, col3, col4 = st.columns(4)

    branch_metrics = [
        (
            col1,
            "TOTAL REVENUE",
            f"AED {total_branch_revenue / 1_000_000:.2f}M",
            "Selected branches",
        ),
        (col2, "UNITS SOLD", f"{total_branch_sales:,.0f}", "Total sales volume"),
        (col3, "UNITS WASTED", f"{total_branch_waste:,.0f}", "Total inventory waste"),
        (
            col4,
            "AVERAGE WASTE RATE",
            f"{average_branch_waste_rate:.1f}%",
            "Average across selected branches",
        ),
    ]

    for col, title, value, description in branch_metrics:
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">{title}</div>
                    <div class="metric-value">{value}</div>
                    <div class="metric-title">{description}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")

    # ==========================================
    # REVENUE COMPARISON
    # ==========================================

    left, right = st.columns(2)

    with left:

        st.subheader("Revenue by Branch")

        revenue_chart = px.bar(
            branch_view.sort_values("Revenue", ascending=False),
            x="Branch_Name",
            y="Revenue",
            color="Emirate",
            title="Total Revenue by Location",
            labels={"Branch_Name": "Branch", "Revenue": "Revenue (AED)"},
        )
        revenue_chart.update_traces(texttemplate="%{y:.2s}", textposition="outside")

        revenue_chart.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            font_color="#172B45",
            showlegend=False,
            xaxis_tickangle=-30,
            margin=dict(l=15, r=15, t=55, b=15),
        )

        st.plotly_chart(revenue_chart, use_container_width=True)

    with right:

        st.subheader("Waste by Branch")

        branch_waste_chart = px.bar(
            branch_view.sort_values("Units_Wasted", ascending=False),
            x="Branch_Name",
            y="Units_Wasted",
            color="Emirate",
            title="Total Wasted Units by Location",
            labels={"Branch_Name": "Branch", "Units_Wasted": "Wasted Units"},
        )

        branch_waste_chart.update_traces(
            texttemplate="%{y:,.0f}", textposition="outside"
        )

        branch_waste_chart.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            font_color="#172B45",
            showlegend=False,
            xaxis_tickangle=-30,
            margin=dict(l=15, r=15, t=55, b=15),
        )

        st.plotly_chart(branch_waste_chart, use_container_width=True)

    # ==========================================
    # BRANCH OPERATIONAL COMPARISON
    # ==========================================

    st.subheader("Operational Performance")

    operational_chart = px.bar(
        branch_view,
        x="Branch_Name",
        y="Lost_Sales",
        title="Unfulfilled Demand by Branch",
        labels={"Branch_Name": "Branch", "Lost_Sales": "Lost Sales (Units)"},
    )

    operational_chart.update_traces(texttemplate="%{y:,.0f}", textposition="outside")

    operational_chart.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        font_color="#172B45",
        xaxis_tickangle=-30,
        margin=dict(l=15, r=15, t=55, b=15),
    )

    st.plotly_chart(operational_chart, use_container_width=True)

    # ==========================================
    # BRANCH PERFORMANCE TABLE
    # ==========================================

    st.subheader("Branch Performance Summary")

    display_branch = branch_view[
        [
            "Branch_ID",
            "Branch_Name",
            "Emirate",
            "Revenue",
            "Units_Sold",
            "Units_Wasted",
            "Waste_Rate",
            "Waste_Cost",
            "Stockout_Records",
            "Lost_Sales",
        ]
    ].copy()

    display_branch = display_branch.rename(
        columns={
            "Branch_ID": "Branch ID",
            "Branch_Name": "Branch",
            "Emirate": "Emirate",
            "Revenue": "Revenue (AED)",
            "Units_Sold": "Units Sold",
            "Units_Wasted": "Units Wasted",
            "Waste_Rate": "Waste Rate (%)",
            "Waste_Cost": "Waste Cost (AED)",
            "Stockout_Records": "Stockout Records",
            "Lost_Sales": "Lost Sales",
        }
    )

    display_branch["Revenue (AED)"] = display_branch["Revenue (AED)"].round(2)
    display_branch["Waste Rate (%)"] = display_branch["Waste Rate (%)"].round(2)
    display_branch["Waste Cost (AED)"] = display_branch["Waste Cost (AED)"].round(2)

    st.dataframe(display_branch, use_container_width=True, hide_index=True)


elif page == "Suppliers":

    st.title("Supplier Performance")
    st.caption("Monitor supplier reliability, delivery delays and purchasing activity.")

    # ==========================================
    # PREPARE PURCHASE ORDER DATA
    # ==========================================

    supplier_data = po_df.copy()

    supplier_data["Delivery_Delay_Days"] = pd.to_numeric(
        supplier_data["Delivery_Delay_Days"], errors="coerce"
    )

    supplier_data["Is_Late"] = (
        supplier_data["Is_Late_Delivery"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )

    # ==========================================
    # SUPPLIER PERFORMANCE SUMMARY
    # ==========================================

    supplier_summary = supplier_data.groupby("Supplier_ID", as_index=False).agg(
        Total_Orders=("PO_ID", "count"),
        Late_Deliveries=("Is_Late", "sum"),
        Average_Delay=("Delivery_Delay_Days", "mean"),
        Average_Late_Delay=(
            "Delivery_Delay_Days",
            lambda values: values[supplier_data.loc[values.index, "Is_Late"]].mean(),
        ),
        Order_Value=("Order_Value_AED", "sum"),
        Order_Quantity=("Order_Quantity", "sum"),
    )

    supplier_summary["On_Time_Deliveries"] = (
        supplier_summary["Total_Orders"] - supplier_summary["Late_Deliveries"]
    )

    supplier_summary["On_Time_Rate"] = (
        supplier_summary["On_Time_Deliveries"]
        / supplier_summary["Total_Orders"].replace(0, 1)
    ) * 100

    supplier_summary = supplier_summary.sort_values("On_Time_Rate", ascending=False)

    # ==========================================
    # SUPPLIER KPIs
    # ==========================================

    total_orders = len(supplier_data)

    late_deliveries = int(supplier_data["Is_Late"].sum())

    on_time_rate = (
        (total_orders - late_deliveries) / total_orders * 100 if total_orders > 0 else 0
    )

    average_delay = supplier_data["Delivery_Delay_Days"].mean()

    col1, col2, col3, col4 = st.columns(4)

    supplier_metrics = [
        (col1, "PURCHASE ORDERS", f"{total_orders:,}", "Total recorded orders"),
        (col2, "ON-TIME DELIVERY", f"{on_time_rate:.1f}%", "Orders delivered on time"),
        (col3, "LATE DELIVERIES", f"{late_deliveries:,}", "Orders delivered late"),
        (
            col4,
            "AVERAGE DELAY",
            f"{average_delay:.2f} days",
            "Across all purchase orders",
        ),
    ]

    for col, title, value, description in supplier_metrics:
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">{title}</div>
                    <div class="metric-value">{value}</div>
                    <div class="metric-title">{description}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")

    # ==========================================
    # SUPPLIER COMPARISON CHARTS
    # ==========================================

    left, right = st.columns(2)

    with left:

        st.subheader("On-Time Delivery by Supplier")

        delivery_chart = px.bar(
            supplier_summary,
            x="Supplier_ID",
            y="On_Time_Rate",
            title="Supplier Delivery Reliability",
            labels={"Supplier_ID": "Supplier", "On_Time_Rate": "On-Time Delivery (%)"},
        )

        delivery_chart.update_traces(texttemplate="%{y:.1f}%", textposition="outside")

        delivery_chart.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            font_color="#172B45",
            yaxis_range=[0, 110],
            margin=dict(l=15, r=15, t=55, b=15),
        )

        st.plotly_chart(delivery_chart, use_container_width=True)

    with right:

        st.subheader("Late Deliveries by Supplier")

        delay_chart = px.bar(
            supplier_summary.sort_values("Late_Deliveries", ascending=False),
            x="Supplier_ID",
            y="Late_Deliveries",
            title="Late Delivery Comparison",
            labels={"Supplier_ID": "Supplier", "Late_Deliveries": "Late Orders"},
        )

        delay_chart.update_traces(texttemplate="%{y:,.0f}", textposition="outside")

        delay_chart.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            font_color="#172B45",
            margin=dict(l=15, r=15, t=55, b=15),
        )

        st.plotly_chart(delay_chart, use_container_width=True)

    # ==========================================
    # SUPPLIER PERFORMANCE TABLE
    # ==========================================

    st.subheader("Supplier Performance Summary")

    supplier_display = supplier_summary[
        [
            "Supplier_ID",
            "Total_Orders",
            "On_Time_Deliveries",
            "Late_Deliveries",
            "On_Time_Rate",
            "Average_Delay",
            "Average_Late_Delay",
            "Order_Quantity",
            "Order_Value",
        ]
    ].copy()

    supplier_display = supplier_display.rename(
        columns={
            "Supplier_ID": "Supplier ID",
            "Total_Orders": "Total Orders",
            "On_Time_Deliveries": "On-Time Deliveries",
            "Late_Deliveries": "Late Deliveries",
            "On_Time_Rate": "On-Time Rate (%)",
            "Average_Delay": "Average Delay (Days)",
            "Average_Late_Delay": "Average Late Delay (Days)",
            "Order_Quantity": "Ordered Units",
            "Order_Value": "Order Value (AED)",
        }
    )

    supplier_display = supplier_display.round(2)

    st.dataframe(supplier_display, use_container_width=True, hide_index=True)

    # ==========================================
    # DELIVERY ALERTS
    # ==========================================

    st.subheader("Supplier Delivery Alerts")

    least_reliable = supplier_summary.iloc[-1]

    st.warning(
        f"Supplier requiring attention: {least_reliable['Supplier_ID']} "
        f"— on-time delivery rate of "
        f"{least_reliable['On_Time_Rate']:.1f}%."
    )


elif page == "Forecasting":
    st.title("Demand Forecasting")
    st.caption("Historical demand analysis and future demand projections.")

    # --------------------------------------------------
    # 1. BRANCH AND PRODUCT FILTERS
    # --------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:
        selected_branch = st.selectbox(
            "Select Branch", sorted(df["Branch_Name"].unique())
        )

    with col2:
        selected_product = st.selectbox(
            "Select Product", sorted(df["Product"].unique())
        )

    selected_series = prepare_demand_series(df, selected_branch, selected_product)

    selected_features = prepare_forecast_features(df)

    st.divider()

    # --------------------------------------------------
    # 2. MODEL PERFORMANCE
    # --------------------------------------------------

    with st.spinner("Evaluating forecasting model..."):
        backtest_results = evaluate_demand_model(selected_series, selected_features)

    st.subheader("Forecast Model Performance")

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric("Mean Absolute Error (MAE)", f"{backtest_results['MAE']:.2f}")

    metric2.metric("Root Mean Squared Error (RMSE)", f"{backtest_results['RMSE']:.2f}")

    metric3.metric(
        "Weighted Absolute Percentage Error (WAPE)", f"{backtest_results['WAPE']:.2f}%"
    )

    st.caption(
        f"Chronological backtest: "
        f"{backtest_results['Training Records']:,} training records "
        f"and {backtest_results['Testing Records']:,} testing records."
    )

    st.divider()

    # --------------------------------------------------
    # 3. GENERATE FULL FUTURE FORECAST
    # --------------------------------------------------

    st.subheader("Future Demand Forecast")

    forecast_period = st.radio(
        "Forecasting Period",
        ["Daily", "Monthly", "Quarterly", "Yearly"],
        horizontal=True,
        index=1,
    )

    with st.spinner("Training model and generating forecasts through November 2029..."):
        forecast_model, forecast_values, forecast_confidence = train_demand_model(
            selected_series, selected_features, future_features
        )

    forecast_df = pd.DataFrame(
        {
            "Date": pd.to_datetime(forecast_values.index),
            "Forecast_Demand": forecast_values.values,
            "Lower_Bound": forecast_confidence.iloc[:, 0].values,
            "Upper_Bound": forecast_confidence.iloc[:, 1].values,
        }
    )

    forecast_df["Lower_Bound"] = forecast_df["Lower_Bound"].clip(lower=0)
    forecast_df["Upper_Bound"] = forecast_df["Upper_Bound"].clip(lower=0)

    # --------------------------------------------------
    # 4. HISTORICAL ACTUAL DEMAND
    # --------------------------------------------------

    historical_df = pd.DataFrame(
        {
            "Date": pd.to_datetime(selected_series.index),
            "Actual_Demand": selected_series.values,
        }
    )

    # --------------------------------------------------
    # 5. CALENDAR-ALIGNED AGGREGATION
    # --------------------------------------------------

    def aggregate_period(data, value_columns, period_type):
        result = data.copy()

        if period_type == "Monthly":
            result["Period_Start"] = result["Date"].dt.to_period("M").dt.to_timestamp()

        elif period_type == "Quarterly":
            result["Period_Start"] = result["Date"].dt.to_period("Q").dt.start_time

        elif period_type == "Yearly":
            result["Period_Start"] = result["Date"].dt.to_period("Y").dt.start_time

        return (
            result.groupby("Period_Start")[value_columns]
            .sum()
            .reset_index()
            .sort_values("Period_Start")
        )

    # --------------------------------------------------
    # 6. PREPARE CHART DATA
    # --------------------------------------------------

    if forecast_period == "Daily":

        chart_historical = historical_df.copy()

        chart_forecast = forecast_df.copy()

        historical_x = chart_historical["Date"]
        forecast_x = chart_forecast["Date"]

        actual_column = "Actual_Demand"
        forecast_column = "Forecast_Demand"

    else:

        chart_historical = aggregate_period(
            historical_df, ["Actual_Demand"], forecast_period
        )

        chart_forecast = aggregate_period(
            forecast_df,
            ["Forecast_Demand", "Lower_Bound", "Upper_Bound"],
            forecast_period,
        )

        historical_x = chart_historical["Period_Start"]
        forecast_x = chart_forecast["Period_Start"]

        actual_column = "Actual_Demand"
        forecast_column = "Forecast_Demand"

    # --------------------------------------------------
    # 7. COMBINE HISTORICAL AND FORECAST SERIES
    # --------------------------------------------------

    chart_df = pd.DataFrame(
        {
            "Date": pd.concat([historical_x, forecast_x], ignore_index=True),
            "Actual Demand": pd.concat(
                [
                    chart_historical[actual_column],
                    pd.Series([np.nan] * len(chart_forecast)),
                ],
                ignore_index=True,
            ),
            "Forecast Demand": pd.concat(
                [
                    pd.Series([np.nan] * len(chart_historical)),
                    chart_forecast[forecast_column],
                ],
                ignore_index=True,
            ),
        }
    )

    # --------------------------------------------------
    # 8. BUILD FORECAST CHART
    # --------------------------------------------------

    fig = go.Figure()

    # Historical actual demand
    fig.add_trace(
        go.Scatter(
            x=historical_x,
            y=chart_historical[actual_column],
            mode="lines",
            name="Actual Demand",
            connectgaps=False,
            line=dict(width=2.5),
        )
    )

    # Forecast confidence interval
    fig.add_trace(
        go.Scatter(
            x=forecast_x,
            y=chart_forecast["Upper_Bound"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=forecast_x,
            y=chart_forecast["Lower_Bound"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(22, 166, 161, 0.15)",
            name="Forecast Confidence Range",
            hoverinfo="skip",
        )
    )

    # Forecast line
    # Forecast line
    if forecast_period == "Monthly":
        # Connect the final actual month to the first forecast month
        last_actual_date = historical_x.iloc[-1]
        last_actual_value = chart_historical[actual_column].iloc[-1]

        connected_forecast_x = pd.concat(
            [pd.Series([last_actual_date]), forecast_x.reset_index(drop=True)],
            ignore_index=True,
        )

        connected_forecast_y = pd.concat(
            [
                pd.Series([last_actual_value]),
                chart_forecast[forecast_column].reset_index(drop=True),
            ],
            ignore_index=True,
        )

    else:
        connected_forecast_x = forecast_x
        connected_forecast_y = chart_forecast[forecast_column]

    fig.add_trace(
        go.Scatter(
            x=connected_forecast_x,
            y=connected_forecast_y,
            mode="lines",
            name="Forecast Demand",
            line=dict(width=2.5, dash="dash"),
        )
    )

    # --------------------------------------------------
    # 9. CHART APPEARANCE
    # --------------------------------------------------

    event_display = {
        "Is_Pre_Ramadan": ("Pre-Ramadan", "rgba(245, 158, 11, 0.13)"),
        "Is_Ramadan": ("Ramadan", "rgba(22, 166, 161, 0.13)"),
        "Is_Eid_Al_Fitr": ("Eid Al-Fitr", "rgba(99, 102, 241, 0.13)"),
        "Is_Eid_Al_Adha": ("Eid Al-Adha", "rgba(139, 92, 246, 0.13)"),
        "Is_Summer": ("Summer", "rgba(249, 115, 22, 0.11)"),
        "Is_Back_to_School": ("Back-to-School", "rgba(59, 130, 246, 0.11)"),
        "Is_UAE_National_Day": ("UAE National Day", "rgba(16, 185, 129, 0.13)"),
    }

    # Combine historical and future calendar dates
    event_calendar = pd.concat(
        [
            calendar_df[["Date"] + list(event_display.keys())],
            future_calendar[["Date"] + list(event_display.keys())],
        ],
        ignore_index=True,
    )

    event_calendar["Date"] = pd.to_datetime(event_calendar["Date"])

    event_calendar = event_calendar.drop_duplicates(subset=["Date"]).sort_values("Date")

    # Create shaded bands for each continuous event period
    for flag, (event_name, event_color) in event_display.items():

        event_dates = (
            event_calendar.loc[event_calendar[flag].fillna(False).astype(bool), "Date"]
            .sort_values()
            .tolist()
        )

        if not event_dates:
            continue

        period_start = event_dates[0]
        previous_date = event_dates[0]

        event_periods = []

        for current_date in event_dates[1:]:

            if current_date - previous_date > pd.Timedelta(days=1):

                event_periods.append((period_start, previous_date))

                period_start = current_date

            previous_date = current_date

        event_periods.append((period_start, previous_date))

        for start_date, end_date in event_periods:

            fig.add_vrect(
                x0=start_date,
                x1=end_date + pd.Timedelta(days=1),
                fillcolor=event_color,
                opacity=1,
                line_width=0,
                layer="below",
                annotation_text=event_name,
                annotation_position="top left",
                annotation_font_size=9,
            )

    period_titles = {
        "Daily": "Daily Demand",
        "Monthly": "Monthly Demand",
        "Quarterly": "Quarterly Demand",
        "Yearly": "Yearly Demand",
    }

    fig.update_layout(
        title=period_titles[forecast_period],
        xaxis_title="Date",
        yaxis_title="Demand (Units)",
        hovermode="x unified",
        template="plotly_white",
        height=500,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=80, b=20),
    )

    fig.update_xaxes(
        showgrid=False, range=[historical_df["Date"].min(), forecast_df["Date"].max()]
    )

    fig.update_yaxes(rangemode="tozero", gridcolor="rgba(128,128,128,0.15)")

    st.plotly_chart(fig, use_container_width=True)

    # --------------------------------------------------
    # 10. FORECAST COVERAGE
    # --------------------------------------------------

    st.divider()

    coverage1, coverage2, coverage3 = st.columns(3)

    coverage1.metric("Forecast Start", forecast_df["Date"].min().strftime("%d %b %Y"))

    coverage2.metric("Forecast End", forecast_df["Date"].max().strftime("%d %b %Y"))

    coverage3.metric("Daily Forecast Records", f"{len(forecast_df):,}")

    st.caption(
        "The forecast uses daily demand projections and aggregates them "
        "into calendar months, quarters or years. The first and final "
        "quarterly/yearly periods may be partial periods."
    )

    st.caption(
        "Confidence intervals represent statistical uncertainty. "
        "Aggregated interval bounds are approximate."
    )


elif page == "Replenishment":
    from io import BytesIO

    st.title("Replenishment Planning")
    st.caption("Stock replenishment recommendations across all branches.")

    # --------------------------------------------------
    # 1. PREPARE REPLENISHMENT DATA
    # --------------------------------------------------

    replenishment_df = replenishment_df.copy()

    numeric_columns = [
        "Average_Daily_Sales",
        "Latest_Closing_Stock",
        "Recent_Lost_Sales",
        "Recent_Waste",
        "Lead_Time_Days",
        "Minimum_Order_Qty",
        "Unit_Cost_AED",
    ]

    for column in numeric_columns:
        replenishment_df[column] = pd.to_numeric(
            replenishment_df[column], errors="coerce"
        ).fillna(0)

    replenishment_df["Latest_Closing_Stock"] = replenishment_df[
        "Latest_Closing_Stock"
    ].clip(lower=0)

    replenishment_df["Lead_Time_Days"] = replenishment_df["Lead_Time_Days"].clip(
        lower=1
    )

    replenishment_df["Minimum_Order_Qty"] = replenishment_df["Minimum_Order_Qty"].clip(
        lower=1
    )

    # --------------------------------------------------
    # 2. REPLENISHMENT CALCULATIONS
    # --------------------------------------------------

    # Include recent lost sales in estimated daily demand.
    replenishment_df["Adjusted_Daily_Demand"] = (
        replenishment_df["Average_Daily_Sales"]
        + replenishment_df["Recent_Lost_Sales"] / 28
    )

    # Estimate demand during supplier lead time.
    replenishment_df["Lead_Time_Demand"] = (
        replenishment_df["Adjusted_Daily_Demand"] * replenishment_df["Lead_Time_Days"]
    )

    # Estimate the recent waste rate.
    estimated_28_day_demand = replenishment_df["Adjusted_Daily_Demand"] * 28

    replenishment_df["Waste_Rate"] = replenishment_df["Recent_Waste"] / (
        estimated_28_day_demand + replenishment_df["Recent_Waste"]
    ).clip(lower=1)

    # Start with a 5-unit safety buffer.
    # Reduce the buffer when recent waste is high.
    replenishment_df["Safety_Stock_Units"] = np.maximum(
        np.ceil(5 * (1 - replenishment_df["Waste_Rate"].clip(upper=0.80))), 1
    )
    # Calculate the reorder point.
    replenishment_df["Reorder_Point_Units"] = np.ceil(
        replenishment_df["Lead_Time_Demand"] + replenishment_df["Safety_Stock_Units"]
    )

    # Calculate how many units are needed.
    replenishment_df["Required_Order_Units"] = (
        replenishment_df["Reorder_Point_Units"]
        - replenishment_df["Latest_Closing_Stock"]
    ).clip(lower=0)

    # Round orders upward to the minimum order quantity.
    replenishment_df["Suggested_Order_Units"] = np.where(
        replenishment_df["Required_Order_Units"] > 0,
        np.ceil(
            replenishment_df["Required_Order_Units"]
            / replenishment_df["Minimum_Order_Qty"]
        )
        * replenishment_df["Minimum_Order_Qty"],
        0,
    )

    replenishment_df["Suggested_Order_Units"] = replenishment_df[
        "Suggested_Order_Units"
    ].astype("int64")

    # Calculate estimated purchasing cost.
    replenishment_df["Suggested_Order_Cost_AED"] = (
        replenishment_df["Suggested_Order_Units"] * replenishment_df["Unit_Cost_AED"]
    ).round(2)

    # --------------------------------------------------
    # 3. CLASSIFY REPLENISHMENT PRIORITY
    # --------------------------------------------------

    conditions = [
        replenishment_df["Suggested_Order_Units"] <= 0,
        replenishment_df["Latest_Closing_Stock"] <= 0,
        (
            replenishment_df["Latest_Closing_Stock"]
            < replenishment_df["Reorder_Point_Units"]
        )
        & (replenishment_df["Recent_Lost_Sales"] > 0),
    ]

    priority_values = [
        "No Reorder",
        "Critical",
        "Urgent",
    ]

    replenishment_df["Priority"] = np.select(
        conditions, priority_values, default="Reorder"
    )

    priority_order = {
        "Critical": 0,
        "Urgent": 1,
        "Reorder": 2,
        "No Reorder": 3,
    }

    replenishment_df["Priority_Sort"] = replenishment_df["Priority"].map(priority_order)

    # --------------------------------------------------
    # 4. REPLENISHMENT KPIs
    # --------------------------------------------------

    total_recommendations = len(replenishment_df)

    products_to_reorder = int((replenishment_df["Suggested_Order_Units"] > 0).sum())

    total_order_units = int(replenishment_df["Suggested_Order_Units"].sum())

    total_order_cost = float(replenishment_df["Suggested_Order_Cost_AED"].sum())

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("PRODUCT RECORDS", f"{total_recommendations:,}")

    col2.metric("ITEMS TO REORDER", f"{products_to_reorder:,}")

    col3.metric("SUGGESTED ORDER UNITS", f"{total_order_units:,}")

    col4.metric("ESTIMATED ORDER COST", f"AED {total_order_cost:,.2f}")

    # --------------------------------------------------
    # 5. REPLENISHMENT PRIORITY
    # --------------------------------------------------

    st.subheader("Replenishment Priority")

    priority_counts = (
        replenishment_df["Priority"]
        .value_counts()
        .reindex(["Critical", "Urgent", "Reorder", "No Reorder"], fill_value=0)
    )

    p1, p2, p3, p4 = st.columns(4)

    p1.metric("CRITICAL", int(priority_counts["Critical"]))
    p2.metric("URGENT", int(priority_counts["Urgent"]))
    p3.metric("REORDER", int(priority_counts["Reorder"]))
    p4.metric("NO REORDER", int(priority_counts["No Reorder"]))

    priority_chart = priority_counts.rename_axis("Priority").reset_index(name="Records")

    fig_priority = px.bar(
        priority_chart,
        x="Priority",
        y="Records",
        color="Priority",
        title="Replenishment Records by Priority",
        text="Records",
    )

    fig_priority.update_layout(
        showlegend=False, xaxis_title="Priority Level", yaxis_title="Number of Records"
    )

    st.plotly_chart(fig_priority, use_container_width=True)

    # --------------------------------------------------
    # 6. FILTER RECOMMENDATIONS
    # --------------------------------------------------

    st.subheader("Filter Replenishment Recommendations")

    filter_col1, filter_col2 = st.columns(2)

    with filter_col1:
        branch_filter = st.selectbox(
            "Select Branch",
            ["All Branches"]
            + sorted(replenishment_df["Branch_Name"].dropna().unique().tolist()),
        )

    with filter_col2:
        product_filter = st.selectbox(
            "Select Product",
            ["All Products"]
            + sorted(replenishment_df["Product"].dropna().unique().tolist()),
        )

    priority_filter = st.multiselect(
        "Filter by Priority",
        options=["Critical", "Urgent", "Reorder", "No Reorder"],
        default=["Critical", "Urgent", "Reorder"],
    )

    display_df = replenishment_df[
        replenishment_df["Priority"].isin(priority_filter)
    ].copy()

    if branch_filter != "All Branches":
        display_df = display_df[display_df["Branch_Name"] == branch_filter]

    if product_filter != "All Products":
        display_df = display_df[display_df["Product"] == product_filter]

    display_df = display_df.sort_values(
        by=["Priority_Sort", "Suggested_Order_Cost_AED"], ascending=[True, False]
    )

    # --------------------------------------------------
    # 7. REPLENISHMENT ANALYTICS
    # --------------------------------------------------

    st.subheader("Replenishment Analytics")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        product_orders = (
            display_df.groupby("Product", as_index=False)
            .agg(Suggested_Order_Units=("Suggested_Order_Units", "sum"))
            .sort_values(by="Suggested_Order_Units", ascending=False)
        )

        fig_product_orders = px.bar(
            product_orders,
            x="Product",
            y="Suggested_Order_Units",
            title="Suggested Order Quantity by Product",
            text="Suggested_Order_Units",
        )

        fig_product_orders.update_layout(
            xaxis_title="Product", yaxis_title="Order Units"
        )

        st.plotly_chart(fig_product_orders, use_container_width=True)

    with chart_col2:
        branch_costs = (
            display_df.groupby("Branch_Name", as_index=False)
            .agg(Suggested_Order_Cost_AED=("Suggested_Order_Cost_AED", "sum"))
            .sort_values(by="Suggested_Order_Cost_AED", ascending=False)
        )

        fig_branch_costs = px.bar(
            branch_costs,
            x="Branch_Name",
            y="Suggested_Order_Cost_AED",
            title="Estimated Purchasing Cost by Branch",
        )

        fig_branch_costs.update_traces(
            texttemplate="AED %{y:,.0f}", textposition="outside"
        )

        fig_branch_costs.update_layout(
            xaxis_title="Branch",
            yaxis_title="Estimated Cost (AED)",
            xaxis_tickangle=-30,
        )

        st.plotly_chart(fig_branch_costs, use_container_width=True)

    # --------------------------------------------------
    # 8. CRITICAL STOCK ALERTS
    # --------------------------------------------------

    st.subheader("Critical Stock Alerts")

    critical_items = display_df[display_df["Priority"] == "Critical"].copy()

    if not critical_items.empty:

        st.warning(
            f"{len(critical_items)} zero-stock records require "
            "immediate replenishment attention."
        )

        critical_display = critical_items[
            [
                "Branch_Name",
                "Product",
                "Latest_Closing_Stock",
                "Recent_Lost_Sales",
                "Lead_Time_Days",
                "Suggested_Order_Units",
            ]
        ].rename(
            columns={
                "Branch_Name": "Branch",
                "Latest_Closing_Stock": "Current Stock",
                "Recent_Lost_Sales": "Recent Lost Sales",
                "Lead_Time_Days": "Lead Time (Days)",
                "Suggested_Order_Units": "Recommended Order",
            }
        )

        st.dataframe(critical_display, use_container_width=True, hide_index=True)

    else:
        st.success("No critical stock records match the selected filters.")

    # --------------------------------------------------
    # 9. SUPPLIER RECOMMENDATIONS
    # --------------------------------------------------

    st.subheader("Supplier Recommendations")

    required_po_columns = [
        "Product",
        "Supplier_ID",
        "Is_Late_Delivery",
        "Delivery_Delay_Days",
    ]

    supplier_performance = pd.DataFrame()

    if all(column in po_df.columns for column in required_po_columns):

        supplier_history = po_df.copy()

        supplier_history["Late_Flag"] = (
            supplier_history["Is_Late_Delivery"]
            .astype(str)
            .str.lower()
            .isin(["true", "1", "yes"])
        )

        supplier_history["Delivery_Delay_Days"] = pd.to_numeric(
            supplier_history["Delivery_Delay_Days"], errors="coerce"
        ).fillna(0)

        supplier_performance = supplier_history.groupby(
            ["Product", "Supplier_ID"], as_index=False
        ).agg(
            Historical_Orders=("Supplier_ID", "size"),
            Late_Deliveries=("Late_Flag", "sum"),
            Average_Delay_Days=("Delivery_Delay_Days", "mean"),
        )

        supplier_performance["On_Time_Rate"] = (
            1
            - (
                supplier_performance["Late_Deliveries"]
                / supplier_performance["Historical_Orders"]
            )
        ) * 100

        supplier_performance = supplier_performance.sort_values(
            by=["Product", "On_Time_Rate", "Average_Delay_Days", "Historical_Orders"],
            ascending=[True, False, True, False],
        )

        best_suppliers = supplier_performance.drop_duplicates(
            subset=["Product"]
        ).rename(
            columns={
                "Supplier_ID": "Recommended_Supplier",
                "On_Time_Rate": "Supplier_On_Time_Rate",
                "Average_Delay_Days": "Supplier_Average_Delay",
            }
        )

        supplier_display = display_df.merge(
            best_suppliers[
                [
                    "Product",
                    "Recommended_Supplier",
                    "Supplier_On_Time_Rate",
                    "Supplier_Average_Delay",
                ]
            ],
            on="Product",
            how="left",
        )

        supplier_display = supplier_display[
            supplier_display["Suggested_Order_Units"] > 0
        ][
            [
                "Branch_Name",
                "Product",
                "Recommended_Supplier",
                "Supplier_On_Time_Rate",
                "Supplier_Average_Delay",
            ]
        ].rename(
            columns={
                "Branch_Name": "Branch",
                "Supplier_On_Time_Rate": "Historical On-Time Rate (%)",
                "Supplier_Average_Delay": "Average Delivery Delay (Days)",
            }
        )

        st.dataframe(supplier_display, use_container_width=True, hide_index=True)

        st.caption(
            "Supplier suggestions use historical product-level delivery "
            "performance. They are recommendations, not confirmed allocations."
        )

    else:
        st.info(
            "Supplier recommendations are unavailable because the "
            "purchase-order data does not contain all required fields."
        )

    # --------------------------------------------------
    # 10. ESTIMATED REPLENISHMENT ARRIVAL
    # --------------------------------------------------

    st.subheader("Estimated Replenishment Arrival")

    arrival_df = display_df[display_df["Suggested_Order_Units"] > 0].copy()

    planning_date = pd.Timestamp.now().normalize()

    arrival_df["Estimated_Arrival_Date"] = planning_date + pd.to_timedelta(
        arrival_df["Lead_Time_Days"], unit="D"
    )

    arrival_display = arrival_df[
        [
            "Branch_Name",
            "Product",
            "Suggested_Order_Units",
            "Lead_Time_Days",
            "Estimated_Arrival_Date",
        ]
    ].rename(
        columns={
            "Branch_Name": "Branch",
            "Suggested_Order_Units": "Order Units",
            "Lead_Time_Days": "Lead Time (Days)",
            "Estimated_Arrival_Date": "Estimated Arrival",
        }
    )

    arrival_display["Estimated Arrival"] = arrival_display[
        "Estimated Arrival"
    ].dt.strftime("%d %b %Y")

    st.dataframe(arrival_display, use_container_width=True, hide_index=True)

    st.caption(
        "Arrival dates are estimates based on recorded lead times, "
        "not confirmed supplier delivery dates."
    )

    # --------------------------------------------------
    # 11. RECOMMENDED PURCHASE ORDERS
    # --------------------------------------------------

    st.subheader("Recommended Purchase Orders")

    display_columns = [
        "Branch_Name",
        "Product",
        "Category",
        "Priority",
        "Latest_Closing_Stock",
        "Reorder_Point_Units",
        "Recent_Lost_Sales",
        "Recent_Waste",
        "Lead_Time_Days",
        "Minimum_Order_Qty",
        "Suggested_Order_Units",
        "Suggested_Order_Cost_AED",
    ]

    purchase_display = display_df[display_columns].rename(
        columns={
            "Branch_Name": "Branch",
            "Latest_Closing_Stock": "Current Stock",
            "Reorder_Point_Units": "Reorder Point",
            "Recent_Lost_Sales": "Lost Sales",
            "Recent_Waste": "Recent Waste",
            "Lead_Time_Days": "Lead Time (Days)",
            "Minimum_Order_Qty": "Minimum Order",
            "Suggested_Order_Units": "Order Units",
            "Suggested_Order_Cost_AED": "Order Cost (AED)",
        }
    )

    st.dataframe(purchase_display, use_container_width=True, hide_index=True)

    st.caption(
        f"Showing {len(purchase_display)} records matching the selected filters."
    )

    # --------------------------------------------------
    # 12. REPLENISHMENT VALIDATION
    # --------------------------------------------------

    st.subheader("Replenishment Validation")

    cost_difference = (
        replenishment_df["Suggested_Order_Cost_AED"]
        - (
            replenishment_df["Suggested_Order_Units"]
            * replenishment_df["Unit_Cost_AED"]
        )
    ).abs()

    cost_checks_passed = int((cost_difference < 0.01).sum())

    order_checks_passed = int(
        (
            (replenishment_df["Suggested_Order_Units"] == 0)
            | (
                replenishment_df["Suggested_Order_Units"]
                >= replenishment_df["Minimum_Order_Qty"]
            )
        ).sum()
    )

    non_negative_checks = int(
        (
            (replenishment_df["Suggested_Order_Units"] >= 0)
            & (replenishment_df["Latest_Closing_Stock"] >= 0)
            & (replenishment_df["Suggested_Order_Cost_AED"] >= 0)
        ).sum()
    )

    v1, v2, v3 = st.columns(3)

    v1.metric("ORDER COST CHECKS", f"{cost_checks_passed}/{total_recommendations}")

    v2.metric("MINIMUM ORDER CHECKS", f"{order_checks_passed}/{total_recommendations}")

    v3.metric(
        "NON-NEGATIVE VALUE CHECKS", f"{non_negative_checks}/{total_recommendations}"
    )

    # --------------------------------------------------
    # 13. DOWNLOAD RECOMMENDATIONS
    # --------------------------------------------------

    st.subheader("Export Replenishment Recommendations")

    export_df = display_df.drop(columns=["Priority_Sort"], errors="ignore").copy()

    export_col1, export_col2 = st.columns(2)

    with export_col1:

        csv_data = export_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download CSV",
            data=csv_data,
            file_name="FESCO_Replenishment_Recommendations.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with export_col2:

        excel_buffer = BytesIO()

        with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:

            export_df.to_excel(writer, sheet_name="Recommendations", index=False)

            if not supplier_performance.empty:
                supplier_performance.to_excel(
                    writer, sheet_name="Supplier Performance", index=False
                )

        st.download_button(
            label="Download Excel",
            data=excel_buffer.getvalue(),
            file_name="FESCO_Replenishment_Recommendations.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    st.caption(
        "All recommendations and purchasing values are based on simulated "
        "academic project data. Downloads are planning outputs, not approved orders."
    )
