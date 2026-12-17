import os
import math
import numpy as np
import pandas as pd
from datetime import timedelta

SEED = 20261216
rng = np.random.default_rng(SEED)

START_DATE = "2024-01-01"
END_DATE = "2026-11-30"

dates = pd.date_range(START_DATE, END_DATE, freq="D")

OUTPUT_FOLDER = "data"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ============================================================
# 1. BRANCHES - MATCHING THE FESCO PRESENTATION
# ============================================================

branches = pd.DataFrame(
    [
        ["AJM-01", "FESCO Supermarket - Jurf Industrial Area 2", "Ajman", 1.00],
        ["AJM-02", "FESCO Supermarket Br-1 - Jurf Industrial Area 3", "Ajman", 0.92],
        ["SHJ-01", "FESCO Supermarket - Hay Al Sharq", "Sharjah", 1.08],
        [
            "UAQ-01",
            "Ahlam Al Madina Supermarket - Umm Al Thuoob",
            "Umm Al Quwain",
            0.72,
        ],
        ["RAK-01", "Al Ahlam Supermarket", "Ras Al Khaimah", 0.80],
    ],
    columns=["Branch_ID", "Branch_Name", "Emirate", "Demand_Scale"],
)

# ============================================================
# 2. PRODUCT CATALOGUE
# Costs, prices, shelf lives and stock levels are model inputs.
# ============================================================

products = pd.DataFrame(
    [
        ["PR001", "Apples", "Fresh Produce", 8, 2.40, 4.00, 21, 3, 2, 18, "SUP03"],
        ["PR002", "Bananas", "Fresh Produce", 11, 1.80, 3.00, 7, 3, 2, 20, "SUP03"],
        ["PR003", "Lettuce", "Fresh Produce", 9, 1.20, 2.20, 5, 2, 1, 12, "SUP03"],
        ["PR004", "Tomatoes", "Fresh Produce", 13, 1.60, 2.80, 7, 3, 2, 20, "SUP03"],
        ["PR005", "Milk", "Dairy", 14, 2.50, 4.00, 10, 3, 2, 24, "SUP02"],
        ["PR006", "Yoghurt", "Dairy", 12, 1.80, 3.00, 14, 3, 2, 24, "SUP02"],
        ["PR007", "Cheese", "Dairy", 5, 5.50, 8.50, 45, 4, 3, 30, "SUP02"],
        ["PR008", "Rice", "Essential Groceries", 7, 3.20, 5.00, 365, 5, 8, 90, "SUP01"],
        [
            "PR009",
            "Flour",
            "Essential Groceries",
            6,
            1.80,
            3.00,
            180,
            5,
            6,
            70,
            "SUP01",
        ],
        [
            "PR010",
            "Sugar",
            "Essential Groceries",
            5,
            2.20,
            3.50,
            365,
            5,
            5,
            65,
            "SUP01",
        ],
        [
            "PR011",
            "Cooking Oil",
            "Essential Groceries",
            4,
            6.00,
            9.00,
            365,
            5,
            4,
            55,
            "SUP01",
        ],
        ["PR012", "Dates", "Seasonal Groceries", 4, 5.00, 8.00, 180, 5, 3, 35, "SUP04"],
        [
            "PR013",
            "Frozen Iftar Snacks",
            "Seasonal Groceries",
            5,
            8.00,
            12.00,
            180,
            5,
            3,
            40,
            "SUP04",
        ],
        ["PR014", "Juice", "Seasonal Groceries", 10, 2.20, 3.80, 90, 3, 3, 45, "SUP02"],
    ],
    columns=[
        "Product_ID",
        "Product",
        "Category",
        "Base_Daily_Demand",
        "Unit_Cost_AED",
        "Selling_Price_AED",
        "Shelf_Life_Days",
        "Lead_Time_Days",
        "Minimum_Order_Qty",
        "Target_Stock_Units",
        "Supplier_ID",
    ],
)

# ============================================================
# 3. SUPPLIERS
# Reliability and lead times are configurable assumptions.
# ============================================================

suppliers = pd.DataFrame(
    [
        ["SUP01", "FreshCo", 0.86, 5, 2],
        ["SUP02", "DairyFresh", 0.91, 3, 1],
        ["SUP03", "GreenFarm", 0.83, 4, 2],
        ["SUP04", "NatureFoods", 0.88, 5, 2],
    ],
    columns=[
        "Supplier_ID",
        "Supplier",
        "On_Time_Rate",
        "Lead_Time_Days",
        "Typical_Delay_Days",
    ],
)

supplier_lookup = suppliers.set_index("Supplier_ID").to_dict("index")

# ============================================================
# 4. UAE OCCASION DATES
# Historical observed dates used for this simulation.
# Islamic dates are subject to moon sighting.
# ============================================================

RAMADAN_PERIODS = [
    {
        "year": 2024,
        "start": "2024-03-11",
        "end": "2024-04-09",
        "eid_start": "2024-04-10",
        "eid_end": "2024-04-12",
    },
    {
        "year": 2025,
        "start": "2025-03-01",
        "end": "2025-03-29",
        "eid_start": "2025-03-30",
        "eid_end": "2025-04-01",
    },
    {
        "year": 2026,
        "start": "2026-02-18",
        "end": "2026-03-19",
        "eid_start": "2026-03-20",
        "eid_end": "2026-03-22",
    },
]

EID_ADHA_PERIODS = [
    ("2024-06-16", "2024-06-19"),
    ("2025-06-05", "2025-06-09"),
    ("2026-05-26", "2026-05-30"),
]

# Indicative UAE school-year starting dates.
SCHOOL_STARTS = {2024: "2024-08-26", 2025: "2025-08-25", 2026: "2026-08-31"}

# ============================================================
# 5. CALENDAR AND EVENT CLASSIFICATION
# ============================================================


def between(date, start, end):
    return pd.Timestamp(start) <= date <= pd.Timestamp(end)


def calendar_info(date):

    pre_ramadan = False
    ramadan = False
    eid_fitr = False

    for period in RAMADAN_PERIODS:

        start = pd.Timestamp(period["start"])
        end = pd.Timestamp(period["end"])

        if start - timedelta(days=14) <= date < start:
            pre_ramadan = True

        if start <= date <= end:
            ramadan = True

        if between(date, period["eid_start"], period["eid_end"]):
            eid_fitr = True

    eid_adha = any(between(date, start, end) for start, end in EID_ADHA_PERIODS)

    national_day = date.month == 12 and date.day in [1, 2, 3]

    # Summer period used as a seasonal modelling assumption.
    summer = date.month in [6, 7, 8, 9]

    school_start = pd.Timestamp(SCHOOL_STARTS[date.year])

    back_to_school = (
        school_start - timedelta(days=14) <= date <= school_start + timedelta(days=14)
    )

    # Friday-Sunday shopping effect is a modelling assumption.
    weekend_shopping = date.weekday() in [4, 5, 6]

    if pre_ramadan:
        event = "Pre-Ramadan"
    elif ramadan:
        event = "Ramadan"
    elif eid_fitr:
        event = "Eid Al-Fitr"
    elif eid_adha:
        event = "Eid Al-Adha"
    elif national_day:
        event = "UAE National Day"
    elif back_to_school:
        event = "Back-to-School"
    elif summer:
        event = "Summer"
    else:
        event = "Regular Trading"

    return {
        "Weekday": date.day_name(),
        "Is_Weekend_Shopping_Day": weekend_shopping,
        "Is_Pre_Ramadan": pre_ramadan,
        "Is_Ramadan": ramadan,
        "Is_Eid_Al_Fitr": eid_fitr,
        "Is_Eid_Al_Adha": eid_adha,
        "Is_UAE_National_Day": national_day,
        "Is_Back_to_School": back_to_school,
        "Is_Summer": summer,
        "Primary_Event": event,
    }


calendar = pd.DataFrame([{"Date": date, **calendar_info(date)} for date in dates])

calendar.to_csv(os.path.join(OUTPUT_FOLDER, "Calendar.csv"), index=False)

# ============================================================
# 6. PRODUCT-SPECIFIC DEMAND CHANGES
# Multipliers are configurable scenario assumptions.
# They are not measured FESCO sales percentages.
# ============================================================


def demand_multiplier(product_id, info, date):

    multiplier = 1.0

    # PRE-RAMADAN STOCK-UP
    if info["Is_Pre_Ramadan"]:

        pre_ramadan_effects = {
            "PR008": 1.30,  # Rice
            "PR009": 1.22,  # Flour
            "PR010": 1.18,  # Sugar
            "PR011": 1.20,  # Cooking Oil
            "PR012": 1.45,  # Dates
            "PR013": 1.30,  # Frozen Iftar Snacks
            "PR014": 1.18,  # Juice
            "PR005": 1.08,  # Milk
            "PR006": 1.08,  # Yoghurt
        }

        multiplier *= pre_ramadan_effects.get(product_id, 1.02)

    # RAMADAN
    if info["Is_Ramadan"]:

        ramadan_effects = {
            "PR008": 1.12,
            "PR009": 1.08,
            "PR010": 1.08,
            "PR011": 1.10,
            "PR012": 1.45,
            "PR013": 1.30,
            "PR014": 1.20,
            "PR005": 1.10,
            "PR006": 1.12,
            "PR007": 1.08,
            "PR001": 1.02,
            "PR002": 1.03,
            "PR003": 0.96,
            "PR004": 1.00,
        }

        multiplier *= ramadan_effects.get(product_id, 1.0)

    # EID AL-FITR: some Ramadan-related purchases ease.
    if info["Is_Eid_Al_Fitr"]:

        eid_effects = {
            "PR008": 0.88,
            "PR009": 0.90,
            "PR010": 0.92,
            "PR011": 0.92,
            "PR012": 1.08,
            "PR013": 0.90,
            "PR014": 1.08,
            "PR005": 0.95,
        }

        multiplier *= eid_effects.get(product_id, 0.95)

    # EID AL-ADHA
    if info["Is_Eid_Al_Adha"]:

        adha_effects = {
            "PR008": 1.10,
            "PR009": 1.05,
            "PR010": 1.05,
            "PR011": 1.08,
            "PR012": 1.10,
            "PR013": 1.05,
            "PR014": 1.08,
            "PR005": 1.05,
            "PR006": 1.05,
        }

        multiplier *= adha_effects.get(product_id, 1.0)

    # NATIONAL DAY
    if info["Is_UAE_National_Day"]:

        multiplier *= {
            "PR008": 1.05,
            "PR009": 1.03,
            "PR010": 1.03,
            "PR011": 1.03,
            "PR014": 1.08,
        }.get(product_id, 1.01)

    # BACK-TO-SCHOOL
    if info["Is_Back_to_School"]:

        multiplier *= {"PR005": 1.06, "PR006": 1.06, "PR014": 1.05}.get(product_id, 1.0)

    # SUMMER: higher juice demand assumption.
    if info["Is_Summer"]:

        multiplier *= {"PR014": 1.10, "PR005": 1.02, "PR006": 1.02}.get(product_id, 1.0)

    # Shopping-day effect.
    if info["Is_Weekend_Shopping_Day"]:
        multiplier *= 1.06

    # Modest annual trend assumption.
    multiplier *= 1 + (0.02 * (date.year - 2024))

    return multiplier


# ============================================================
# 7. DAILY INVENTORY, SALES, WASTE AND SUPPLIER SIMULATION
# ============================================================

daily_records = []
purchase_orders = []

po_number = 1

for _, branch in branches.iterrows():

    for _, product in products.iterrows():

        product_id = product["Product_ID"]

        supplier = supplier_lookup[product["Supplier_ID"]]

        base_demand = product["Base_Daily_Demand"] * branch["Demand_Scale"]

        # Each batch contains [quantity, age in days].
        batches = [
            [
                max(
                    int(product["Target_Stock_Units"] * 0.55),
                    int(product["Minimum_Order_Qty"]),
                ),
                0,
            ]
        ]

        pending_deliveries = {}

        for day_number, date in enumerate(dates):

            info = calendar_info(date)

            opening_stock = sum(batch[0] for batch in batches)

            # ------------------------------------------------
            # A. RECEIVE PURCHASE ORDERS
            # ------------------------------------------------

            arrivals = pending_deliveries.pop(date, [])

            receipts = 0

            for order in arrivals:

                quantity = order["quantity"]

                receipts += quantity

                batches.append([quantity, 0])

            # ------------------------------------------------
            # B. AGE STOCK AND REMOVE EXPIRED PRODUCTS
            # ------------------------------------------------

            for batch in batches:
                batch[1] += 1

            expired_waste = 0
            remaining_batches = []

            for quantity, age in batches:

                if age >= product["Shelf_Life_Days"]:
                    expired_waste += quantity
                elif quantity > 0:
                    remaining_batches.append([quantity, age])

            batches = remaining_batches

            # ------------------------------------------------
            # C. CALCULATE DAILY CUSTOMER DEMAND
            # ------------------------------------------------

            multiplier = demand_multiplier(product_id, info, date)

            seasonal_wave = 1 + 0.03 * math.sin((date.month - 1) / 12 * 2 * math.pi)

            expected_demand = base_demand * multiplier * seasonal_wave

            demand = int(rng.poisson(max(0.1, expected_demand)))

            available_stock = sum(batch[0] for batch in batches)

            quantity_sold = min(demand, available_stock)

            lost_sales = max(0, demand - quantity_sold)

            # ------------------------------------------------
            # D. FIFO SALES - OLDEST STOCK FIRST
            # ------------------------------------------------

            batches.sort(key=lambda batch: batch[1], reverse=True)

            remaining_sales = quantity_sold

            for batch in batches:

                sold_from_batch = min(batch[0], remaining_sales)

                batch[0] -= sold_from_batch
                remaining_sales -= sold_from_batch

                if remaining_sales <= 0:
                    break

            batches = [batch for batch in batches if batch[0] > 0]

            # ------------------------------------------------
            # E. HANDLING / STORAGE WASTE
            # ------------------------------------------------

            stock_after_sales = sum(batch[0] for batch in batches)

            handling_rate = 0.015

            if product["Category"] in ["Fresh Produce", "Dairy"]:
                handling_rate = 0.035

            if info["Is_Summer"] and product["Category"] in ["Fresh Produce", "Dairy"]:
                handling_rate *= 1.60

            # Overstock increases handling/expiry exposure.
            target_stock = product["Target_Stock_Units"] * branch["Demand_Scale"]

            if stock_after_sales > target_stock * 1.25:
                handling_rate *= 1.35

            handling_waste = int(
                rng.binomial(int(stock_after_sales), min(handling_rate, 0.20))
            )

            remaining_waste = handling_waste

            for batch in batches:

                removed = min(batch[0], remaining_waste)

                batch[0] -= removed
                remaining_waste -= removed

                if remaining_waste <= 0:
                    break

            batches = [batch for batch in batches if batch[0] > 0]

            total_waste = expired_waste + handling_waste

            closing_stock = sum(batch[0] for batch in batches)

            # ------------------------------------------------
            # F. STOCK AUDITS AND DISCREPANCIES
            # ------------------------------------------------

            audit_performed = day_number % 30 == 0

            if audit_performed:

                discrepancy = int(rng.integers(-3, 4))

                physical_stock = max(0, closing_stock + discrepancy)
                discrepancy = physical_stock - closing_stock

            else:

                discrepancy = np.nan
                physical_stock = np.nan

            # ------------------------------------------------
            # G. FINANCIAL CALCULATIONS
            # ------------------------------------------------

            annual_cost_factor = 1 + 0.012 * (date.year - 2024)

            annual_price_factor = 1 + 0.008 * (date.year - 2024)

            unit_cost = round(product["Unit_Cost_AED"] * annual_cost_factor, 2)

            selling_price = round(product["Selling_Price_AED"] * annual_price_factor, 2)

            revenue = round(quantity_sold * selling_price, 2)

            cogs = round(quantity_sold * unit_cost, 2)

            waste_cost = round(total_waste * unit_cost, 2)

            gross_profit = round(revenue - cogs, 2)

            # ------------------------------------------------
            # H. SUPPLIER DELIVERY AND REORDERING
            # ------------------------------------------------

            on_order = sum(
                order["quantity"]
                for orders in pending_deliveries.values()
                for order in orders
            )

            lead_time = product["Lead_Time_Days"]

            reorder_point = math.ceil(expected_demand * lead_time + 5)

            inventory_position = closing_stock + on_order

            if inventory_position <= reorder_point:

                target = max(target_stock, reorder_point + expected_demand * 5)

                raw_order_quantity = max(0, target - inventory_position)

                minimum_order = product["Minimum_Order_Qty"]

                order_quantity = (
                    math.ceil(raw_order_quantity / minimum_order) * minimum_order
                )

                if order_quantity > 0:

                    order_date = date

                    supplier_lead = supplier["Lead_Time_Days"]

                    expected_date = order_date + pd.Timedelta(days=supplier_lead)

                    late_delivery = rng.random() > supplier["On_Time_Rate"]

                    if late_delivery:

                        delay = int(rng.integers(1, supplier["Typical_Delay_Days"] + 2))

                    else:
                        delay = 0

                    actual_date = expected_date + pd.Timedelta(days=delay)

                    po_id = f"PO-{po_number:06d}"
                    po_number += 1

                    pending_deliveries.setdefault(actual_date, []).append(
                        {"quantity": order_quantity}
                    )

                    purchase_orders.append(
                        {
                            "PO_ID": po_id,
                            "Order_Date": order_date,
                            "Expected_Delivery_Date": expected_date,
                            "Actual_Delivery_Date": actual_date,
                            "Delivery_Delay_Days": delay,
                            "Is_Late_Delivery": delay > 0,
                            "Branch_ID": branch["Branch_ID"],
                            "Branch_Name": branch["Branch_Name"],
                            "Emirate": branch["Emirate"],
                            "Product_ID": product_id,
                            "Product": product["Product"],
                            "Supplier_ID": product["Supplier_ID"],
                            "Order_Quantity": order_quantity,
                            "Unit_Cost_AED": unit_cost,
                            "Order_Value_AED": round(order_quantity * unit_cost, 2),
                        }
                    )

            # ------------------------------------------------
            # I. SAVE DAILY RECORD
            # ------------------------------------------------

            daily_records.append(
                {
                    "Date": date,
                    "Year": date.year,
                    "Month": date.month,
                    "Branch_ID": branch["Branch_ID"],
                    "Branch_Name": branch["Branch_Name"],
                    "Emirate": branch["Emirate"],
                    "Product_ID": product_id,
                    "Product": product["Product"],
                    "Category": product["Category"],
                    "Primary_Event": info["Primary_Event"],
                    "Weekday": info["Weekday"],
                    "Opening_Stock_Units": opening_stock,
                    "Receipts_Units": receipts,
                    "Demand_Units": demand,
                    "Quantity_Sold_Units": quantity_sold,
                    "Lost_Sales_Units": lost_sales,
                    "Expired_Waste_Units": expired_waste,
                    "Handling_Waste_Units": handling_waste,
                    "Wasted_Quantity_Units": total_waste,
                    "Closing_Stock_Units": closing_stock,
                    "Stock_Audit_Performed": audit_performed,
                    "Stock_Discrepancy_Units": discrepancy,
                    "Physical_Stock_Units": physical_stock,
                    "Unit_Cost_AED": unit_cost,
                    "Selling_Price_AED": selling_price,
                    "Revenue_AED": revenue,
                    "COGS_AED": cogs,
                    "Waste_Cost_AED": waste_cost,
                    "Gross_Profit_AED": gross_profit,
                    "Stockout_Flag": lost_sales > 0,
                }
            )


# ============================================================
# 8. CREATE DATAFRAMES
# ============================================================

daily = pd.DataFrame(daily_records)

purchase_orders_df = pd.DataFrame(purchase_orders)

# ============================================================
# 9. STOCK BALANCE VALIDATION
# Opening + receipts - sales - waste = closing
# ============================================================

daily["Calculated_Closing_Stock"] = (
    daily["Opening_Stock_Units"]
    + daily["Receipts_Units"]
    - daily["Quantity_Sold_Units"]
    - daily["Wasted_Quantity_Units"]
)

daily["Stock_Balance_Check"] = (
    daily["Calculated_Closing_Stock"] == daily["Closing_Stock_Units"]
)

# ============================================================
# 10. REPLENISHMENT PLANNING
# Based on the last 28 days of generated records.
# ============================================================

recent = daily[daily["Date"] >= dates[-28]]

planning = recent.groupby(
    ["Branch_ID", "Branch_Name", "Emirate", "Product_ID", "Product", "Category"],
    as_index=False,
).agg(
    Average_Daily_Sales=("Quantity_Sold_Units", "mean"),
    Latest_Closing_Stock=("Closing_Stock_Units", "last"),
    Recent_Lost_Sales=("Lost_Sales_Units", "sum"),
    Recent_Waste=("Wasted_Quantity_Units", "sum"),
)

planning = planning.merge(
    products[["Product_ID", "Lead_Time_Days", "Minimum_Order_Qty", "Unit_Cost_AED"]],
    on="Product_ID",
    how="left",
)

planning["Reorder_Point_Units"] = np.ceil(
    planning["Average_Daily_Sales"] * planning["Lead_Time_Days"] + 5
).astype(int)

planning["Suggested_Order_Units"] = np.maximum(
    0, planning["Reorder_Point_Units"] - planning["Latest_Closing_Stock"]
)

planning["Suggested_Order_Units"] = (
    np.ceil(planning["Suggested_Order_Units"] / planning["Minimum_Order_Qty"])
    * planning["Minimum_Order_Qty"]
).astype(int)

planning["Suggested_Order_Cost_AED"] = (
    planning["Suggested_Order_Units"] * planning["Unit_Cost_AED"]
).round(2)

# ============================================================
# 11. SAVE CSV FILES
# ============================================================

daily.to_csv(os.path.join(OUTPUT_FOLDER, "Daily_Operations.csv"), index=False)

branches.to_csv(os.path.join(OUTPUT_FOLDER, "Branches.csv"), index=False)

products.to_csv(os.path.join(OUTPUT_FOLDER, "Products.csv"), index=False)

suppliers.to_csv(os.path.join(OUTPUT_FOLDER, "Suppliers.csv"), index=False)

purchase_orders_df.to_csv(
    os.path.join(OUTPUT_FOLDER, "Purchase_Orders.csv"), index=False
)

planning.to_csv(os.path.join(OUTPUT_FOLDER, "Replenishment_Planning.csv"), index=False)

# ============================================================
# 12. EXPORT EXCEL WORKBOOK
# ============================================================

with pd.ExcelWriter("FESCO_Retail_Dataset.xlsx", engine="openpyxl") as writer:

    daily.to_excel(writer, sheet_name="Daily_Operations", index=False)

    branches.to_excel(writer, sheet_name="Branches", index=False)

    products.to_excel(writer, sheet_name="Products", index=False)

    suppliers.to_excel(writer, sheet_name="Suppliers", index=False)

    calendar.to_excel(writer, sheet_name="Calendar", index=False)

    purchase_orders_df.to_excel(writer, sheet_name="Purchase_Orders", index=False)

    planning.to_excel(writer, sheet_name="Replenishment", index=False)

# ============================================================
# 13. VALIDATION SUMMARY
# ============================================================

print("\nFESCO DATA GENERATION COMPLETED")
print("-----------------------------------")

print("Period:", START_DATE, "to", END_DATE)

print("Branches:", daily["Branch_ID"].nunique())
print("Products:", daily["Product_ID"].nunique())

print("Daily records:", len(daily))
print("Expected records:", 5 * 14 * len(dates))

print("Purchase orders:", len(purchase_orders_df))

print(
    "Stock balance checks passed:", daily["Stock_Balance_Check"].sum(), "/", len(daily)
)

print("Total units sold:", daily["Quantity_Sold_Units"].sum())

print("Total units wasted:", daily["Wasted_Quantity_Units"].sum())

print("Total lost sales:", daily["Lost_Sales_Units"].sum())

print("Total revenue AED:", round(daily["Revenue_AED"].sum(), 2))

print("Total waste cost AED:", round(daily["Waste_Cost_AED"].sum(), 2))

print("\nFiles saved in:", OUTPUT_FOLDER)
print("Excel workbook: FESCO_Retail_Dataset.xlsx")
