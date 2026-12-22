# FraudShield AI
### Graph-Based Fraud Detection System

A fraud detection dashboard built with Python and Streamlit that uses **graph analysis** and **machine learning** to identify suspicious financial transactions.

---

## What It Does

FraudShield AI analyses transaction data as a network graph where:
- Each **node** is an account (sender or receiver)
- Each **edge** is a transaction between two accounts

It then runs multiple detection methods on that graph to find fraud patterns that simple rule-based systems would miss.

---

## Fraud Patterns It Detects

| Pattern | What It Means | How It's Caught |
|---|---|---|
| **High volume sender** | One account sending large amounts to many others | Threshold + Risk Score |
| **Fan-out** | One sender → many different receivers quickly | Risk Score (fan-out signal) |
| **Cycle / Money laundering** | A → B → C → A (money going in a loop) | Cycle Detection (DFS) |
| **Velocity** | Many transactions in a short time window | Velocity Alerts |
| **Anomalies** | Transactions that look nothing like the rest | Isolation Forest (ML) |
| **Structuring** | Sending just under threshold repeatedly | Isolation Forest (ML) |

---

## Detection Methods

### 1. Threshold-Based
Flags any account whose total sent exceeds a user-defined threshold. Simple, fast, and explainable — but a fraudster who knows the threshold can avoid it.

### 2. Isolation Forest (Machine Learning)
An unsupervised ML model that finds anomalies without any manual rules. It builds random decision trees and measures how easy it is to isolate each transaction — anomalous transactions are isolated quickly because they don't look like the rest.

Features used: transaction amount, total sent per sender, total received per receiver, fan-out count, transaction frequency.

### 3. Both
Runs both methods and compares results. Transactions caught by both are shown in red; caught by only one in orange. Reduces false positives.

---

##  Dashboard Features

- **Transaction Network Graph** — visual graph with fraud nodes highlighted in red
- **Node Risk Scores** — per-account scoring with plain-English explanation of why each node was flagged
- **ML Anomaly Table** — per-transaction anomaly scores from Isolation Forest
- **Cycle Detection** — finds money laundering loops using depth-first search
- **Velocity Alerts** — flags accounts making 3+ transactions within 30 minutes
- **Download Reports** — export fraud alerts and full risk scores as CSV
- **CSV Upload** — load any transaction dataset, app rebuilds instantly
- **Threshold Slider** — adjust detection sensitivity in real time

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| Streamlit | Web dashboard |
| NetworkX | Graph construction and analysis |
| Scikit-learn | Isolation Forest ML model |
| Pandas | Data processing |
| Matplotlib | Graph visualisation |

---

##  How To Run

**1. Clone the repo**
```bash
git clone https://github.com/yourusername/fraudshield-ai.git
cd fraudshield-ai
```

**2. Install dependencies**
```bash
pip install streamlit pandas networkx matplotlib scikit-learn numpy
```

**3. Run the app**
```bash
streamlit run app.py

# Or run the original script directly (no browser, prints to terminal)
python main.py
```

**4. Test with sample data**

A sample dataset (`transactions_large.csv`) is included with 90+ transactions covering multiple fraud patterns. Upload it via the sidebar to see all detection methods in action.

---

## File Structure

```
fraudshield-ai/
│
├── main.py                   # Original Python script (graph + detection)
├── app.py                    # Full Streamlit dashboard
├── transactions.csv          # Default small dataset (7 transactions)
├── transactions_large.csv    # Large test dataset (90+ transactions, multiple fraud patterns)
└── README.md                 # This file
```

---

## Sample Fraud Patterns in Test Dataset

The included `transactions_large.csv` contains these deliberately planted fraud patterns:

- **Node M** — fan-out fraud, sending to 4 receivers in 15 minutes
- **Node X** — structuring, sending $999 eight times to avoid a $1,000 threshold  
- **Node C1** — high-value fan-out + cycle involvement
- **Nodes A→B→C→A** — classic money laundering cycle
- **Nodes G→H→I→J→K→G** — multi-hop laundering cycle
- **Clean nodes** — R1–R10, normal low-value chain transactions

---

## How To Use Your Own Data

Your CSV just needs these 4 columns:

```csv
sender,receiver,amount,time
Alice,Bob,1500,10:00
Bob,Charlie,1200,10:05
```

Upload it via the sidebar and the entire app rebuilds automatically.

---

## Why This Project

Traditional fraud detection uses hardcoded rules — flag anything over $X. This project explores a graph-based approach where the *structure* of transactions (who sends to whom, how often, in what pattern) reveals fraud that pure amount-based rules miss.

The addition of Isolation Forest means the system can detect anomalies it was never explicitly programmed to find — making it more robust against novel fraud patterns.

---

*Built with Streamlit · NetworkX · Scikit-learn*