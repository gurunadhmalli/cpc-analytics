# task_full_pipeline_all.py

import camelot
import pdfplumber
import pandas as pd
import re
import os
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from fpdf import FPDF

# -------------------------------
# Suppress warnings
# -------------------------------
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=pd.errors.ParserWarning)

# -------------------------------
# 1. Extract Account Information
# -------------------------------
def extract_account_info(pdf_path):
    account_data = {
        "account_number": None,
        "account_holder_name": None,
        "account_type": None,
        "ifsc": None,
        "micr": None,
        "bank_name": None,
        "address": None
    }

    with pdfplumber.open(pdf_path) as pdf:
        text = ""
        for page in pdf.pages[:2]:
            text += page.extract_text() + "\n"

        if not text.strip():
            return pd.DataFrame([account_data])

        account_data["account_number"] = re.search(r"Account\s*Number[:\-]?\s*(\d+)", text, re.I)
        account_data["account_number"] = account_data["account_number"].group(1) if account_data["account_number"] else None

        account_data["account_holder_name"] = re.search(r"(?i)account holder\s*[:\-]?\s*([A-Za-z &]+)", text, re.I)
        account_data["account_holder_name"] = account_data["account_holder_name"].group(1) if account_data["account_holder_name"] else None

        account_data["ifsc"] = re.search(r"IFSC\s*[:\-]?\s*([A-Z0-9]+)", text, re.I)
        account_data["ifsc"] = account_data["ifsc"].group(1) if account_data["ifsc"] else None

        account_data["micr"] = re.search(r"MICR\s*[:\-]?\s*(\d+)", text, re.I)
        account_data["micr"] = account_data["micr"].group(1) if account_data["micr"] else None

        if "HDFC" in text.upper():
            account_data["bank_name"] = "HDFC Bank"
        elif "ICICI" in text.upper():
            account_data["bank_name"] = "ICICI Bank"

        address_match = re.search(r"(Address|Addr)[^:]*:\s*(.+)", text, re.I)
        if address_match:
            account_data["address"] = address_match.group(2).strip()

    return pd.DataFrame([account_data])

# -------------------------------
# 2. Extract Transactions
# -------------------------------
def extract_transactions(pdf_path):
    try:
        tables = camelot.read_pdf(pdf_path, pages="all", flavor="lattice")
        if not tables or len(tables) == 0:
            tables = camelot.read_pdf(pdf_path, pages="all", flavor="stream")
    except Exception:
        tables = camelot.read_pdf(pdf_path, pages="all", flavor="stream")

    dfs = []
    for t in tables:
        df = t.df
        if df.empty:
            continue
        df = df.dropna(axis=1, how='all')

        expected_cols = ["transaction_date", "description", "withdrawal_amount", "deposit_amount", "balance"]
        if len(df.columns) > len(expected_cols):
            df = df.iloc[:, :len(expected_cols)]
        df.columns = expected_cols[:len(df.columns)]

        if df.iloc[0].str.contains("transaction_date|description", case=False).any():
            df = df[1:]

        dfs.append(df)

    if dfs:
        return pd.concat(dfs, ignore_index=True)
    else:
        return pd.DataFrame(columns=["transaction_date", "description", "withdrawal_amount", "deposit_amount", "balance"])

# -------------------------------
# 3. Clean Transactions
# -------------------------------
def clean_transactions(df):
    for col in ["withdrawal_amount", "deposit_amount", "balance"]:
        if col in df.columns:
            df[col] = df[col].str.replace(",", "", regex=True).str.replace("Cr", "", regex=True).str.strip()
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    if "transaction_date" in df.columns:
        df["transaction_date"] = pd.to_datetime(df["transaction_date"], errors="coerce", dayfirst=True)

    return df

# -------------------------------
# 4. Flag Transactions
# -------------------------------
def flag_transactions(df):
    if df.empty:
        return df

    entities = ["Guddu", "Prabhat", "Arif", "Coal India"]
    pattern = '|'.join(entities)
    df['flag_entity'] = df['description'].str.contains(pattern, case=False, na=False)

    df['flag_large_dd_withdrawal'] = (df['withdrawal_amount'] >= 10000) & df['description'].str.contains('DD', case=False, na=False)
    df['flag_large_rtgs_deposit'] = (df['deposit_amount'] >= 50000) & df['description'].str.contains('RTGS', case=False, na=False)

    return df

# -------------------------------
# 5. Transaction Summary
# -------------------------------
def transaction_summary(df):
    summary = {
        "total_transactions": len(df),
        "entity_flags": df['flag_entity'].sum(),
        "large_dd_withdrawals": df['flag_large_dd_withdrawal'].sum(),
        "large_rtgs_deposits": df['flag_large_rtgs_deposit'].sum()
    }
    return summary

# -------------------------------
# 6. Process a single PDF (return transactions df)
# -------------------------------
def process_pdf(pdf_path):
    bank_name = os.path.splitext(os.path.basename(pdf_path))[0].upper()
    print(f"\nProcessing {bank_name}...")

    account_df = extract_account_info(pdf_path)
    transactions_df = clean_transactions(extract_transactions(pdf_path))
    transactions_df = flag_transactions(transactions_df)

    account_csv = f"{bank_name}_account_info.csv"
    transactions_csv = f"{bank_name}_transactions.csv"
    flagged_csv = f"{bank_name}_transactions_flagged.csv"

    account_df.to_csv(account_csv, index=False)
    transactions_df.to_csv(transactions_csv, index=False)
    transactions_df.to_csv(flagged_csv, index=False)

    print(f"✅ Saved: {account_csv}, {transactions_csv}, {flagged_csv}")

    summary = transaction_summary(transactions_df)
    print("Summary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    return transactions_df, account_df

# -------------------------------
# 7. Task 3: ICICI plot
# -------------------------------
def plot_icici_transactions(df):
    df = df.dropna(subset=["transaction_date"])
    df = df.sort_values("transaction_date")

    plt.figure(figsize=(10, 5))
    sns.lineplot(x="transaction_date", y="withdrawal_amount", data=df, label="Withdrawal", marker='o')
    sns.lineplot(x="transaction_date", y="deposit_amount", data=df, label="Deposit", marker='o')
    plt.title("ICICI Bank Transactions Timeline")
    plt.xlabel("Date")
    plt.ylabel("Amount (INR)")
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plot_file = "ICICI_Transactions_Timeline.png"
    plt.savefig(plot_file, dpi=300)
    plt.close()
    print(f"✅ ICICI timeline plot saved: {plot_file}")
    return plot_file

# -------------------------------
# 8. Task 3: PDF Report
# -------------------------------
def generate_pdf_report(icici_plot_file):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Arial", '', 11)

    pdf.cell(0, 10, "Bank Statement Analysis Report", ln=True, align="C")
    pdf.ln(10)
    pdf.cell(0, 8, "Name: Malli Gurunadh", ln=True)
    pdf.cell(0, 8, "Email: your_email@example.com", ln=True)
    pdf.ln(10)

    pdf.multi_cell(0, 6, 
    """Methodology:
    1. Task 1: Extracted account and transaction data from HDFC and ICICI PDFs using pdfplumber and Camelot.
    2. Task 2: Cleaned data, standardized columns, and flagged transactions for specific entities, large DD withdrawals, and large RTGS deposits.
    3. Task 3: Generated timeline plot for ICICI withdrawals and deposits.
    """)
    pdf.ln(5)

    pdf.multi_cell(0, 6,
    """Challenges:
    - Inconsistent PDF layouts required using Camelot 'stream' fallback.
    - Mixed date formats needed careful parsing.
    - Windows temp file locks generated warnings but did not affect CSV outputs.
    """)
    pdf.ln(5)

    pdf.image(icici_plot_file, x=10, y=None, w=180)

    report_file = "Bank_Analysis_Report.pdf"
    pdf.output(report_file)
    print(f"✅ PDF report saved: {report_file}")

# -------------------------------
# 9. Main Execution
# -------------------------------
if __name__ == "__main__":
    pdf_files = [f for f in os.listdir() if f.lower().endswith(".pdf")]
    if not pdf_files:
        print("⚠️ No PDFs found in folder!")

    icici_df = None
    for pdf_file in pdf_files:
        df, account_df = process_pdf(pdf_file)
        if "ICICI" in pdf_file.upper():
            icici_df = df

    # Task 3: Plot + Report
    if icici_df is not None:
        plot_file = plot_icici_transactions(icici_df)
        generate_pdf_report(plot_file)
