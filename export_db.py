import sqlite3
import pandas as pd
import os
from datetime import datetime
from openpyxl import load_workbook
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

DB_PATH     = "data/live/cryptotrack.db"
OUTPUT_PATH = "data/live/cryptotrack_database.xlsx"

if not os.path.exists(DB_PATH):
    print("Database not found. Start the app and register some users first.")
    exit()

conn = sqlite3.connect(DB_PATH)

# ── Only ethically necessary user fields ──────────────────────────────────────
users_df = pd.read_sql_query("""
    SELECT
        username                                    AS "Username",
        full_name                                   AS "Full Name",
        email                                       AS "Email",
        wallet_id                                   AS "Wallet ID",
        ROUND(balance, 4)                           AS "Balance (BTC)",
        datetime(created_at, 'unixepoch')           AS "Member Since"
    FROM users
    ORDER BY created_at DESC
""", conn)

# ── Only necessary transaction fields ────────────────────────────────────────
txs_df = pd.read_sql_query("""
    SELECT
        tx_id                                       AS "Transaction ID",
        sender_wallet                               AS "From Wallet",
        receiver_wallet                             AS "To Wallet",
        ROUND(amount, 6)                            AS "Amount (BTC)",
        ROUND(COALESCE(gas_fee, 0.0001), 6)         AS "Gas Fee (BTC)",
        ROUND(amount + COALESCE(gas_fee, 0.0001), 6) AS "Total Cost (BTC)",
        timestamp_step                              AS "Timestamp",
        ROUND(risk_score, 2)                        AS "Risk Score (%)",
        risk_tier                                   AS "Risk Tier",
        datetime(created_at, 'unixepoch')           AS "Date"
    FROM live_transactions
    ORDER BY created_at DESC
""", conn)

conn.close()

# ── Summary ───────────────────────────────────────────────────────────────────
summary_data = {
    "Metric": [
        "Total Users",
        "Total Transactions",
        "High Risk Transactions",
        "Medium Risk Transactions",
        "Low Risk Transactions",
        "Total BTC in Circulation",
        "Report Generated At",
    ],
    "Value": [
        len(users_df),
        len(txs_df),
        len(txs_df[txs_df["Risk Tier"] == "High Risk"])   if len(txs_df) > 0 else 0,
        len(txs_df[txs_df["Risk Tier"] == "Medium Risk"]) if len(txs_df) > 0 else 0,
        len(txs_df[txs_df["Risk Tier"] == "Low Risk"])    if len(txs_df) > 0 else 0,
        round(float(users_df["Balance (BTC)"].sum()), 4)  if len(users_df) > 0 else 0,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    ]
}
summary_df = pd.DataFrame(summary_data)

# ── Write to Excel ────────────────────────────────────────────────────────────
with pd.ExcelWriter(OUTPUT_PATH, engine="openpyxl") as writer:
    summary_df.to_excel(writer, sheet_name="Summary",      index=False)
    users_df.to_excel(  writer, sheet_name="Users",        index=False)
    txs_df.to_excel(    writer, sheet_name="Transactions", index=False)

# ── Styling ───────────────────────────────────────────────────────────────────
wb = load_workbook(OUTPUT_PATH)

ACCENT = "4A7CDC"
HIGH   = "E05252"
MED    = "D4A017"
LOW    = "2EBD7A"
WHITE  = "FFFFFF"

def thin_border():
    s = Side(style="thin", color="D0D0D0")
    return Border(left=s, right=s, top=s, bottom=s)

def style_sheet(ws, header_color=ACCENT):
    for cell in ws[1]:
        cell.fill      = PatternFill("solid", fgColor=header_color)
        cell.font      = Font(name="Arial", bold=True, color=WHITE, size=11)
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border    = thin_border()
    ws.row_dimensions[1].height = 28

    for row_idx, row in enumerate(ws.iter_rows(min_row=2), start=2):
        bg = "FFFFFF" if row_idx % 2 == 0 else "F5F7FF"
        for cell in row:
            cell.fill      = PatternFill("solid", fgColor=bg)
            cell.font      = Font(name="Arial", size=10)
            cell.alignment = Alignment(horizontal="left", vertical="center")
            cell.border    = thin_border()
        ws.row_dimensions[row_idx].height = 20

    for col in ws.columns:
        max_len   = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            try:
                if cell.value: max_len = max(max_len, len(str(cell.value)))
            except: pass
        ws.column_dimensions[col_letter].width = min(max_len + 4, 35)

    ws.freeze_panes = "A2"

# Style each sheet
style_sheet(wb["Summary"],      header_color=ACCENT)
style_sheet(wb["Users"],        header_color="2C6E49")
style_sheet(wb["Transactions"], header_color="2C3E6B")

# Bold metric column in summary
for row in wb["Summary"].iter_rows(min_row=2, max_col=1):
    for cell in row:
        cell.font = Font(name="Arial", bold=True, size=10)

# Color risk tiers in Transactions sheet
ws_txs = wb["Transactions"]
tier_col = None
for col in ws_txs.iter_cols(1, ws_txs.max_column, 1, 1):
    for cell in col:
        if cell.value == "Risk Tier":
            tier_col = cell.column
            break

if tier_col:
    for row in ws_txs.iter_rows(min_row=2, min_col=tier_col, max_col=tier_col):
        for cell in row:
            if cell.value == "High Risk":
                cell.font = Font(name="Arial", color=HIGH, bold=True, size=10)
            elif cell.value == "Medium Risk":
                cell.font = Font(name="Arial", color=MED, bold=True, size=10)
            elif cell.value == "Low Risk":
                cell.font = Font(name="Arial", color=LOW, bold=True, size=10)

# Sheet tab colors
wb["Summary"].sheet_properties.tabColor      = ACCENT
wb["Users"].sheet_properties.tabColor        = LOW
wb["Transactions"].sheet_properties.tabColor = "E05252"

wb.save(OUTPUT_PATH)

print(f"✅ Excel exported: {OUTPUT_PATH}")
print(f"   Users        : {len(users_df)}")
print(f"   Transactions : {len(txs_df)}")