# 💳 Credit Card Fraud Detection Demo

A **Streamlit demo app** to predict credit card fraud using a small built-in dataset.  
Includes a realistic payment-style UI with card number, expiry, CVV, cardholder name, and amount.  

> ⚠️ **Educational purpose only** — do **not** use real card information.

---

## 🛠 Features

- Payment-style frontend for entering transaction details  
- Fraud prediction with probability and risk level (Low/Medium/High)  
- Built-in small demo dataset for fast model training  
- Luhn check and card issuer detection for realism  
- Cached model for fast interactions  

---

## 📦 Requirements

Python 3.10+ and the following libraries:

```bash
pip install streamlit numpy pandas scikit-learn imbalanced-learn
