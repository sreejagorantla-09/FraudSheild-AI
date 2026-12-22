import streamlit as st
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.main { background-color: #0E1117; color: white; }
.metric-card { background-color: #1E2633; padding: 20px; border-radius: 12px; text-align: center; }
.sidebar .sidebar-content { background-color: #111827; }
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.title("FraudShield AI")

menu = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Transactions", "Fraud Alerts", "Reports"]
)

st.sidebar.markdown("---")
st.sidebar.info("Fraud Monitoring System")

threshold = st.sidebar.slider("Fraud Threshold ($)", 100, 5000, 2000, step=100)

# Detection method toggle — NEW
detection_method = st.sidebar.radio(
    "Detection Method",
    ["Threshold-Based", "ML — Isolation Forest", "Both"]
)

# ---------------- LOAD DATA ----------------
uploaded_file = st.sidebar.file_uploader("Upload Transaction Dataset", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
else:
    data = pd.read_csv("transactions.csv")

data.columns = [c.strip().lower() for c in data.columns]

# ---------------- CREATE GRAPH ----------------
G = nx.DiGraph()
for _, row in data.iterrows():
    G.add_edge(row['sender'], row['receiver'], weight=row['amount'])

# ---------------- THRESHOLD-BASED DETECTION ----------------
def threshold_detection(data, G, threshold):
    suspicious = []
    colors     = []
    for node in G.nodes():
        total_sent = sum(G[node][n]['weight'] for n in G.successors(node))
        if total_sent > threshold:
            suspicious.append(node)
            colors.append("red")
        else:
            colors.append("lightblue")
    return suspicious, colors

# ---------------- ML — ISOLATION FOREST ----------------
def isolation_forest_detection(data):
    """
    Builds features per transaction and uses Isolation Forest to flag anomalies.
    Returns a copy of data with an 'ml_fraud' column (True = flagged).
    """
    df = data.copy()

    # Encode sender and receiver as numbers so the model can use them
    le = LabelEncoder()
    all_nodes = list(set(df['sender']) | set(df['receiver']))
    le.fit(all_nodes)
    df['sender_enc']   = le.transform(df['sender'])
    df['receiver_enc'] = le.transform(df['receiver'])

    # Features: amount, sender total sent, receiver total received, fan-out
    sender_total  = df.groupby('sender')['amount'].sum().rename('sender_total')
    receiver_total= df.groupby('receiver')['amount'].sum().rename('receiver_total')
    sender_fanout = df.groupby('sender')['receiver'].nunique().rename('sender_fanout')
    sender_count  = df.groupby('sender')['amount'].count().rename('sender_count')

    df = df.join(sender_total,   on='sender')
    df = df.join(receiver_total, on='receiver')
    df = df.join(sender_fanout,  on='sender')
    df = df.join(sender_count,   on='sender')
    df = df.fillna(0)

    features = df[['amount', 'sender_total', 'receiver_total', 'sender_fanout', 'sender_count']]

    # contamination = expected % of fraud in dataset (0.2 = assume 20% anomalous)
    model = IsolationForest(contamination=0.2, random_state=42)
    preds = model.fit_predict(features)

    # IsolationForest returns -1 for anomalies, 1 for normal
    df['ml_fraud']      = preds == -1
    df['anomaly_score'] = -model.score_samples(features)  # higher = more anomalous

    return df

# ---------------- RISK SCORING ----------------
def compute_risk(data, threshold):
    risk = {}
    for _, row in data.iterrows():
        s = row['sender']
        if s not in risk:
            risk[s] = {"total_sent": 0, "receivers": set(), "tx_count": 0, "score": 0, "reasons": []}
        risk[s]["total_sent"] += row['amount']
        risk[s]["receivers"].add(row['receiver'])
        risk[s]["tx_count"]   += 1

    centrality   = nx.out_degree_centrality(G)
    sender_avg   = data.groupby('sender')['amount'].mean().to_dict()

    for node, r in risk.items():
        score, reasons = 0, []

        if r["total_sent"] >= threshold:
            score += 30
            reasons.append(f"Total sent ${r['total_sent']:,.0f} exceeds threshold ${threshold:,}")

        if len(r["receivers"]) >= 3:
            score += 25
            reasons.append(f"Sent to {len(r['receivers'])} different accounts (fan-out)")

        if r["tx_count"] >= 3:
            score += 20
            reasons.append(f"Made {r['tx_count']} transactions (high frequency)")

        c = centrality.get(node, 0)
        if c >= 0.4:
            score += 15
            reasons.append(f"High network centrality ({c:.2f}) — acts as a hub")

        node_txs = data[data['sender'] == node]['amount']
        avg      = sender_avg.get(node, 0)
        if avg > 0 and node_txs.max() > avg * 2:
            score += 10
            reasons.append(f"One tx (${node_txs.max():,.0f}) far above their average (${avg:,.0f})")

        r["score"]      = min(score, 100)
        r["reasons"]    = reasons
        r["receivers"]  = list(r["receivers"])
        r["centrality"] = round(c, 3)

    return risk

# ---------------- VELOCITY ----------------
def compute_velocity(data, window_minutes=30):
    flagged = []
    if 'time' not in data.columns:
        return flagged
    try:
        data = data.copy()
        data['time_parsed'] = pd.to_datetime(data['time'], format='%H:%M')
        for sender, group in data.groupby('sender'):
            group = group.sort_values('time_parsed')
            times = group['time_parsed'].tolist()
            for i in range(len(times)):
                window = [t for t in times if t >= times[i] and (t - times[i]).seconds <= window_minutes * 60]
                if len(window) >= 3:
                    flagged.append({"sender": sender, "tx_in_window": len(window), "window": f"{window_minutes} min"})
                    break
    except Exception:
        pass
    return flagged

# ---------------- CYCLE DETECTION ----------------
def detect_cycles(data):
    graph = {}
    for _, row in data.iterrows():
        s, r = row['sender'], row['receiver']
        if s not in graph: graph[s] = []
        if r not in graph[s]: graph[s].append(r)

    cycles, seen = [], set()

    def canonical(path):
        rotations = [tuple(path[i:] + path[:i]) for i in range(len(path))]
        return min(rotations)

    def dfs(node, path, visited):
        if node in visited:
            if node in path:
                cp = path[path.index(node):]
                key = canonical(cp)
                if key not in seen:
                    seen.add(key)
                    cycles.append(" → ".join(cp) + " → " + cp[0])
            return
        visited.add(node)
        for nb in graph.get(node, []):
            dfs(nb, path + [node], visited.copy())

    for node in graph:
        dfs(node, [], set())
    return cycles

# ---- Run everything ----
risk     = compute_risk(data, threshold)
cycles   = detect_cycles(data)
velocity = compute_velocity(data)
ml_data  = isolation_forest_detection(data)

# Determine suspicious accounts based on selected method
thresh_suspicious, node_colors = threshold_detection(data, G, threshold)
ml_suspicious = list(ml_data[ml_data['ml_fraud'] == True]['sender'].unique())

if detection_method == "Threshold-Based":
    suspicious_accounts = thresh_suspicious
elif detection_method == "ML — Isolation Forest":
    suspicious_accounts = ml_suspicious
    # Recolor nodes based on ML results
    node_colors = ["red" if n in ml_suspicious else "lightblue" for n in G.nodes()]
else:  # Both — flag if either method catches it
    suspicious_accounts = list(set(thresh_suspicious) | set(ml_suspicious))
    node_colors = []
    for n in G.nodes():
        if n in thresh_suspicious and n in ml_suspicious:
            node_colors.append("red")        # caught by both
        elif n in thresh_suspicious or n in ml_suspicious:
            node_colors.append("orange")     # caught by one
        else:
            node_colors.append("lightblue")

# ================================================================
# DASHBOARD
# ================================================================
if menu == "Dashboard":

    st.title("FraudShield AI")
    st.caption("Graph-Based Fraud Detection System")

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Transactions",   len(data))
    col2.metric("Unique Nodes",   len(set(data['sender']) | set(data['receiver'])))
    col3.metric("Fraud Alerts",   len(suspicious_accounts))
    col4.metric("Cycles Found",   len(cycles))
    col5.metric("Velocity Flags", len(velocity))

    st.markdown("---")

    graph_col, chart_col = st.columns(2)

    with graph_col:
        st.subheader("Transaction Network Graph")
        if detection_method == "Both":
            st.caption("🔴 Both methods flagged  🟠 One method flagged  🔵 Clean")
        fig, ax = plt.subplots(figsize=(24, 18))
        pos = nx.spring_layout(G, k=5, iterations=200, seed=42)
        nx.draw(G, pos, with_labels=True, node_color=node_colors,
                node_size=3000, font_size=12, edgecolors='black',
                linewidths=2, arrows=True, ax=ax)
        nx.draw_networkx_edge_labels(G, pos, edge_labels=nx.get_edge_attributes(G, 'weight'), ax=ax)
        ax.set_facecolor('#FFFFFF')
        st.pyplot(fig)

    with chart_col:
        st.subheader("Transaction Statistics")
        accounts, totals = [], []
        for node in G.nodes():
            total_sent = sum(G[node][n]['weight'] for n in G.successors(node))
            accounts.append(node)
            totals.append(total_sent)
        st.bar_chart(pd.DataFrame({'Account': accounts, 'Total Sent': totals}).set_index('Account'))

    st.markdown("---")

    # ---- ML results table ----
    if detection_method in ["ML — Isolation Forest", "Both"]:
        st.subheader("ML Anomaly Detection — Isolation Forest")
        st.caption("Higher anomaly score = more suspicious. Model was trained on: amount, total sent, total received, fan-out, transaction count.")
        ml_display = ml_data[['sender', 'receiver', 'amount', 'ml_fraud', 'anomaly_score']].copy()
        ml_display['anomaly_score'] = ml_display['anomaly_score'].round(4)
        ml_display['ml_fraud'] = ml_display['ml_fraud'].map({True: "🔴 Flagged", False: "🟢 Clean"})
        ml_display = ml_display.sort_values('anomaly_score', ascending=False)
        st.dataframe(ml_display, use_container_width=True)
        st.markdown("---")

    # Risk table
    st.subheader("Node Risk Scores")
    risk_rows = []
    for node, r in risk.items():
        risk_rows.append({
            "Node":        node,
            "Total Sent":  f'${r["total_sent"]:,.0f}',
            "Receivers":   len(r["receivers"]),
            "Tx Count":    r["tx_count"],
            "Centrality":  r["centrality"],
            "Score /100":  r["score"],
            "Risk Level":  "🔴 High" if r["score"] >= 60 else "🟡 Medium" if r["score"] >= 30 else "🟢 Low",
            "Why flagged": " | ".join(r["reasons"]) if r["reasons"] else "—"
        })
    st.dataframe(pd.DataFrame(risk_rows).sort_values("Score /100", ascending=False), use_container_width=True)

    st.markdown("---")

    # Fraud alert table + download
    st.subheader("Fraud Alert Transactions")
    fraud_table = data[data['sender'].isin(suspicious_accounts)]
    st.dataframe(fraud_table, use_container_width=True)
    st.download_button(
        label="⬇ Download Fraud Report as CSV",
        data=fraud_table.to_csv(index=False),
        file_name="fraud_report.csv",
        mime="text/csv"
    )

    st.markdown("---")

    # Velocity
    st.subheader("Velocity Alerts")
    if velocity:
        for v in velocity:
            st.warning(f"⚡ **{v['sender']}** made {v['tx_in_window']} transactions within {v['window']}")
    else:
        st.info("No velocity alerts detected.")

    st.markdown("---")

    # Cycles
    st.subheader("Cycle Detection (Money Laundering Patterns)")
    if cycles:
        st.warning(f"{len(cycles)} unique cycle(s) found — possible layering/laundering pattern")
        for c in cycles:
            st.error(f"🔄 {c}")
    else:
        st.success("No cycles detected.")

# ================================================================
# TRANSACTIONS
# ================================================================
elif menu == "Transactions":
    st.title("Transactions")
    st.dataframe(data, use_container_width=True)
    st.download_button("⬇ Download All Transactions", data.to_csv(index=False), "transactions.csv", "text/csv")

# ================================================================
# FRAUD ALERTS
# ================================================================
elif menu == "Fraud Alerts":
    st.title("Fraud Alerts")
    st.caption(f"Detection method: **{detection_method}**")

    if suspicious_accounts:
        st.warning(f"{len(suspicious_accounts)} suspicious account(s) flagged")
        for acc in suspicious_accounts:
            r = risk.get(acc, {})
            in_thresh = acc in thresh_suspicious
            in_ml     = acc in ml_suspicious
            tag = ""
            if detection_method == "Both":
                tag = " *(threshold + ML)*" if in_thresh and in_ml else " *(threshold only)*" if in_thresh else " *(ML only)*"
            st.error(
                f"**{acc}**{tag} — Total sent: ${r.get('total_sent', 0):,.0f} | "
                f"Risk score: {r.get('score', 0)}/100 | "
                f"Sent to {len(r.get('receivers', []))} accounts"
            )
            if r.get("reasons"):
                with st.expander(f"Why was {acc} flagged?"):
                    for reason in r["reasons"]:
                        st.write(f"• {reason}")
    else:
        st.success("No fraud alerts.")

    st.markdown("---")
    st.subheader("Velocity Alerts")
    if velocity:
        for v in velocity:
            st.warning(f"⚡ **{v['sender']}** made {v['tx_in_window']} transactions within {v['window']}")
    else:
        st.info("No velocity alerts.")

    st.markdown("---")
    st.subheader("Detected Cycles")
    if cycles:
        for c in cycles:
            st.warning(f"🔄 {c}")
    else:
        st.info("No cycles found.")

# ================================================================
# REPORTS
# ================================================================
elif menu == "Reports":
    st.title("Reports")

    st.subheader("Summary")
    st.write(f"- Total transactions analysed: **{len(data)}**")
    st.write(f"- Detection method: **{detection_method}**")
    st.write(f"- Fraud threshold: **${threshold:,}**")
    st.write(f"- Suspicious accounts: **{len(suspicious_accounts)}**")
    st.write(f"- Cycles detected: **{len(cycles)}**")
    st.write(f"- Velocity alerts: **{len(velocity)}**")

    st.markdown("---")
    st.subheader("Full Risk Scores")
    report_rows = []
    for node, r in risk.items():
        report_rows.append({
            "Node":       node,
            "Total Sent": r["total_sent"],
            "Receivers":  len(r["receivers"]),
            "Tx Count":   r["tx_count"],
            "Centrality": r["centrality"],
            "Score":      r["score"],
            "Risk Level": "High" if r["score"] >= 60 else "Medium" if r["score"] >= 30 else "Low",
            "ML Flagged": "Yes" if node in ml_suspicious else "No",
            "Reasons":    " | ".join(r["reasons"]) if r["reasons"] else "—"
        })
    report_df = pd.DataFrame(report_rows).sort_values("Score", ascending=False)
    st.dataframe(report_df, use_container_width=True)
    st.download_button("⬇ Download Full Report", report_df.to_csv(index=False), "full_fraud_report.csv", "text/csv")