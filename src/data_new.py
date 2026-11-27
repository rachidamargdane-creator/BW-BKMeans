"""New real datasets (never used before 12/11/2026). Pools fixed BEFORE any run by alphabetical alternation:
DEV (development on real data) and TEST (untouched until the method is frozen)."""
import os
import numpy as np, pandas as pd
D = os.environ.get("BWBK_RDATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "rdatasets")) + "/"
SPEC = {
 # ---------------- DEV ----------------
 "Arrests": dict(file="Arrests.csv", target="released", drop=[], cat=[], blocks={
     "Person": ["colour", "age", "sex"], "Status": ["employed", "citizen"], "Case": ["year", "checks"]}),
 "birthwt": dict(file="birthwt.csv", target="low", drop=["bwt"], cat=["race"], blocks={
     "Mother": ["age", "lwt", "race"], "Medical history": ["ptl", "ht", "ui"], "Behaviour and care": ["smoke", "ftv"]}),
 "crabs": dict(file="crabs.csv", target="sp", drop=["index"], cat=[], blocks={
     "Front and rear": ["sex", "FL", "RW"], "Carapace and body": ["CL", "CW", "BD"]}),
 "CreditCard": dict(file="CreditCard.csv", target="card", drop=[], cat=[], blocks={
     "Demographics": ["age", "owner", "selfemp", "dependents", "months"],
     "Finances": ["income", "share", "expenditure"], "Credit history": ["reports", "majorcards", "active"]}),
 "heartdisease": dict(file="heartdisease.csv", target="HeartDisease", drop=[], cat=[], blocks={
     "Clinical": ["Age", "Sex", "RestingBP", "Cholesterol", "FastingBS"],
     "ECG and exercise": ["RestingECG", "MaxHR", "HeartPeakReading", "Angina"]}),
 "hypothyroid": dict(file="data/hypothyroid.arff", target="Class", drop=["TBG", "TBG measured"], cat=[], blocks={
     "Patient": ["age", "sex", "referral source", "pregnant", "sick", "psych"],
     "Treatment and history": ["on thyroxine", "query on thyroxine", "on antithyroid medication", "thyroid surgery",
                               "I131 treatment", "query hypothyroid", "query hyperthyroid", "lithium", "goitre",
                               "tumor", "hypopituitary"],
     "Laboratory": ["TSH measured", "TSH", "T3 measured", "T3", "TT4 measured", "TT4", "T4U measured", "T4U",
                    "FTI measured", "FTI"]}),
 "mlc_churn": dict(file="mlc_churn.csv", target="churn", drop=[], cat=[], blocks={
     "Account": ["state", "account_length", "area_code", "international_plan", "voice_mail_plan",
                 "number_vmail_messages", "number_customer_service_calls"],
     "Day": ["total_day_minutes", "total_day_calls", "total_day_charge"],
     "Evening": ["total_eve_minutes", "total_eve_calls", "total_eve_charge"],
     "Night": ["total_night_minutes", "total_night_calls", "total_night_charge"],
     "International": ["total_intl_minutes", "total_intl_calls", "total_intl_charge"]}),
 "penguins": dict(file="penguins.csv", target="species", drop=[], cat=[], blocks={
     "Context": ["island", "sex"], "Bill": ["bill_length_mm", "bill_depth_mm"],
     "Body": ["flipper_length_mm", "body_mass_g"]}),
 # ---------------- TEST ----------------
 "attrition": dict(file="attrition.csv", target="Attrition", drop=[], cat=[], blocks={
     "Personal": ["Age", "Gender", "MaritalStatus", "Education", "EducationField", "DistanceFromHome",
                  "NumCompaniesWorked", "TotalWorkingYears"],
     "Job": ["BusinessTravel", "Department", "JobLevel", "JobRole", "OverTime", "YearsAtCompany",
             "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager", "TrainingTimesLastYear"],
     "Compensation": ["DailyRate", "HourlyRate", "MonthlyIncome", "MonthlyRate", "PercentSalaryHike", "StockOptionLevel"],
     "Satisfaction": ["EnvironmentSatisfaction", "JobInvolvement", "JobSatisfaction", "PerformanceRating",
                      "RelationshipSatisfaction", "WorkLifeBalance"]}),
 "Chile": dict(file="Chile.csv", target="vote", drop=[], cat=[], blocks={
     "Geography": ["region", "population"], "Person": ["sex", "age", "education"],
     "Socio-political": ["income", "statusquo"]}),
 "credit_data": dict(file="credit_data.csv", target="Status", drop=[], cat=[], blocks={
     "Personal": ["Seniority", "Home", "Age", "Marital", "Job", "Records"],
     "Finances": ["Expenses", "Income", "Assets", "Debt"], "Loan": ["Time", "Amount", "Price"]}),
 "german": dict(file="german.csv", target=20, drop=[], cat=[], header=None, blocks={
     "Account and credit history": [0, 2, 5, 15, 13], "Loan": [1, 3, 4, 7, 9],
     "Personal": [6, 8, 10, 11, 12, 14, 16, 17, 18, 19]}),
 "HMDA": dict(file="HMDA.csv", target="deny", drop=[], cat=[], blocks={
     "Ratios": ["pirat", "hirat", "lvrat"], "Credit history": ["chist", "mhist", "phist", "insurance"],
     "Applicant": ["unemp", "selfemp", "condomin", "afam", "single", "hschool"]}),
 "lending_club": dict(file="lending_club.csv", target="Class", drop=[], cat=[], blocks={
     "Loan": ["funded_amnt", "term", "int_rate", "sub_grade", "verification_status"],
     "Borrower": ["addr_state", "annual_inc", "emp_length"],
     "Credit behaviour": ["delinq_2yrs", "inq_last_6mths", "revol_util", "acc_now_delinq", "inq_fi",
                          "inq_last_12m", "delinq_amnt"],
     "Installment accounts": ["open_il_6m", "open_il_12m", "open_il_24m", "total_bal_il", "all_util",
                              "num_il_tl", "total_il_high_credit_limit"]}),
 "OJ": dict(file="OJ.csv", target="Purchase", drop=[], cat=["StoreID", "STORE"], blocks={
     "Context": ["WeekofPurchase", "StoreID", "Store7", "STORE"],
     "CH": ["PriceCH", "DiscCH", "SpecialCH", "SalePriceCH", "PctDiscCH"],
     "MM": ["PriceMM", "DiscMM", "SpecialMM", "SalePriceMM", "PctDiscMM"],
     "Comparison and loyalty": ["LoyalCH", "PriceDiff", "ListPriceDiff"]}),
 "wa_churn": dict(file="wa_churn.csv", target="churn", drop=[], cat=[], blocks={
     "Customer": ["female", "senior_citizen", "partner", "dependents"],
     "Services": ["phone_service", "multiple_lines", "internet_service", "online_security", "online_backup",
                  "device_protection", "tech_support", "streaming_tv", "streaming_movies"],
     "Account": ["tenure", "contract", "paperless_billing", "payment_method", "monthly_charges", "total_charges"]}),
}
DEV = ["Arrests", "birthwt", "crabs", "CreditCard", "heartdisease", "hypothyroid", "mlc_churn", "penguins"]
TEST = ["attrition", "Chile", "credit_data", "german", "HMDA", "lending_club", "OJ", "wa_churn"]


def _arff(path):
    names, rows, data = [], [], False
    for line in open(path):
        l = line.strip()
        if not l or l.startswith("%"): continue
        if l.lower().startswith("@attribute"):
            nm = l.split(None, 1)[1]
            names.append(nm.split("'")[1] if nm.startswith("'") else nm.split()[0])
        elif l.lower().startswith("@data"): data = True
        elif data: rows.append([x.strip() for x in l.split(",")])
    df = pd.DataFrame(rows, columns=names).replace("?", np.nan)
    for c in df.columns:
        try: df[c] = pd.to_numeric(df[c])
        except (ValueError, TypeError): pass
    return df


def load_new(name):
    sp = SPEC[name]
    raw = _arff(D + sp["file"]) if sp["file"].endswith(".arff") else pd.read_csv(D + sp["file"], header=sp.get("header", "infer"))
    raw = raw[raw[sp["target"]].notna()].reset_index(drop=True)
    y = pd.factorize(raw[sp["target"]], sort=True)[0]
    blocks = {b: [str(v) for v in vs] for b, vs in sp["blocks"].items()}
    cols = [v for vs in sp["blocks"].values() for v in vs]
    df = raw[cols].copy(); df.columns = [str(c) for c in cols]
    types = {}
    for c in df.columns:
        num = pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
        types[c] = "c" if (not num or df[c].nunique() <= 2 or c in [str(x) for x in sp["cat"]]) else "q"
        if types[c] == "c": df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    return df, types, blocks, y
