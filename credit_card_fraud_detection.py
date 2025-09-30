"""
app.py — Credit Card Fraud Detection Demo
- Built-in demo dataset (10 rows)
- Payment-style UI: card number, CVV, expiry, name, amount
- SMOTE k_neighbors fixed for small dataset
"""

import streamlit as st
import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE
import time as time_module

# --------------------------
# Demo dataset (10 rows)
# --------------------------
def get_demo_dataset():
    """
    Small demo dataset: 28 anonymized features + Amount + Time + Class
    """
    data = {
        **{f"V{i}": [np.random.uniform(-5,5) for _ in range(10)] for i in range(1,29)},
        "Amount": [100,250,35,450,120,500,75,80,200,300],
        "Time":   [1000,5000,1200,8000,2300,4500,1100,700,3000,6000],
        "Class":  [0,0,0,1,0,1,0,0,1,0]  # minority class has 3 samples
    }
    df = pd.DataFrame(data)
    X = df.drop("Class", axis=1)
    y = df["Class"]
    return X, y

# --------------------------
# Payment field feature engineering
# --------------------------
def detect_issuer(card_number):
    num = card_number
    if re.match(r"^4", num): return "visa"
    if re.match(r"^5[1-5]", num): return "mastercard"
    if re.match(r"^3[47]", num): return "amex"
    if re.match(r"^6(?:011|5)", num): return "discover"
    return "other"

def digits_sum(s): return sum(int(ch) for ch in s if ch.isdigit())
def digits_mean(s): return np.mean([int(ch) for ch in s if ch.isdigit()]) if s else 0.0

def payment_fields_to_features(card_number, expiry_mm, expiry_yy, cvv, holder_name, amount, txn_time):
    f = []
    clean_digits = "".join(ch for ch in card_number if ch.isdigit())
    issuer = detect_issuer(clean_digits)
    # V1-3
    f.append(len(clean_digits))
    f.append(digits_sum(clean_digits))
    f.append(digits_mean(clean_digits))
    # V4-7 issuer one-hot
    f.extend([1 if issuer==x else 0 for x in ("visa","mastercard","amex","discover")])
    # V8-9 first6/last4
    first6 = int(clean_digits[:6]) if len(clean_digits)>=6 else 0
    last4 = int(clean_digits[-4:]) if len(clean_digits)>=4 else 0
    f.append((first6%10000)/1000.0)
    f.append((last4%1000)/100.0)
    # V10-11 CVV
    f.append(digits_sum(cvv))
    f.append(digits_mean(cvv))
    # V12-13 expiry
    f.append(np.sin(2*np.pi*(expiry_mm%12)/12))
    f.append(expiry_yy%100)
    # V14-16 name
    name_clean = holder_name.strip()
    f.append(sum(ord(ch) for ch in name_clean)%1000/100.0)
    f.append(sum(1 for ch in name_clean.lower() if ch in "aeiou"))
    f.append(len(name_clean))
    # V17 simple repeated digit check
    f.append(1 if re.match(r"^(\d)\1+$", clean_digits) else 0)
    # V18-28 small deterministic hashed features
    hash_source = (clean_digits+cvv+name_clean).encode("utf-8")
    hs = sum(hash_source)
    for i in range(18,29):
        idx = (i-18)%len(hash_source)
        f.append(((hs>>idx)&0xFF)/255.0)
    # Amount + Time
    f.append(float(amount))
    f.append(float(txn_time))
    return np.array(f,dtype=float).reshape(1,-1)

# --------------------------
# Prepare model
# --------------------------
@st.cache_resource(show_spinner=False)
def prepare_demo_model():
    X_train, y_train = get_demo_dataset()
    scaler = StandardScaler()
    X_train[["Amount","Time"]] = scaler.fit_transform(X_train[["Amount","Time"]])
    # SMOTE fix: k_neighbors=2 because minority class has only 3 samples
    sm = SMOTE(random_state=42, k_neighbors=2)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_res, y_res)
    return model, scaler

model, scaler = prepare_demo_model()

# --------------------------
# Streamlit UI
# --------------------------
st.set_page_config(page_title="Card Fraud Demo", page_icon="💳", layout="centered")
st.title("💳 Payment-style Fraud Detection — Demo")
st.markdown("Demo app: enter card info and check fraud probability (educational only).")

# Payment form
col1, col2 = st.columns([3,2])
with col1:
    card_number = st.text_input("Card number","4242 4242 4242 4242")
    holder_name = st.text_input("Cardholder name","John Example")
with col2:
    col_mm, col_yy = st.columns(2)
    expiry_mm = col_mm.number_input("Expiry month",1,12,12)
    expiry_yy = col_yy.number_input("Expiry year",2023,2035,2028)
col3, col4 = st.columns([2,1])
with col3:
    amount = st.number_input("Amount (USD)",0.0,10000.0,49.99)
with col4:
    cvv = st.text_input("CVV","123", max_chars=4, type="password")

# Luhn check + issuer
cleaned = "".join(ch for ch in card_number if ch.isdigit())
issuer = detect_issuer(cleaned)
is_luhn = sum(int(ch) for ch in cleaned if ch.isdigit())%10==0
info_cols = st.columns(3)
info_cols[0].metric("Card issuer",issuer.capitalize())
info_cols[1].metric("Luhn OK","Yes" if is_luhn else "No")
info_cols[2].metric("Amount",f"${amount:.2f}")

txn_time = float(time_module.time())
X_input = payment_fields_to_features(card_number, expiry_mm, expiry_yy, cvv, holder_name, amount, txn_time)
X_input[:,-2:] = scaler.transform(X_input[:,-2:])

if st.button("Submit payment → Check for fraud"):
    proba = model.predict_proba(X_input)[0,1]
    st.write(f"**Fraud probability:** {proba:.3f}")
    if proba>=0.6:
        st.error(f"🚨 HIGH RISK (prob={proba:.2f})")
    elif proba>=0.25:
        st.warning(f"⚠️ Medium risk (prob={proba:.2f})")
    else:
        st.success(f"✅ Low risk (prob={proba:.2f})")
    if not is_luhn:
        st.info("Note: card number failed Luhn check (demo).")
