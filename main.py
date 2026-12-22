import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

# Read CSV file
data = pd.read_csv("transactions.csv")

print(data)

# Create directed graph
G = nx.DiGraph()

# Add transactions
for index, row in data.iterrows():

    sender = row['Sender']
    receiver = row['Receiver']
    amount = row['Amount']
    time = row['Time']

    G.add_edge(sender, receiver, weight=amount, time=time)

# Print graph edges
print(G.edges(data=True))

# Draw graph
plt.figure(figsize=(12,8))

plt.title(
    "Fraud Detection Using Transaction Network Graph",
    fontsize=16
)
pos = nx.spring_layout(
    G,
    k=3,
    iterations=200,
    seed=42
)

node_colors = []

for node in G.nodes():

    total_sent = 0

    for neighbor in G.successors(node):

        total_sent += G[node][neighbor]['weight']

    if total_sent > 2000:

        node_colors.append('red')

    else:

        node_colors.append('lightblue')

nx.draw(
    G,
    pos,
    with_labels=True,
    node_color=node_colors,
    node_size=3500,
    font_size=12,
    font_weight='bold',
    edgecolors='black',
    linewidths=2,
    arrows=True,
    arrowsize=20
)

# Edge labels
edge_labels = {}

for u, v, data in G.edges(data=True):

    edge_labels[(u, v)] = f"{data['weight']} | {data['time']}"

nx.draw_networkx_edge_labels(
    G,
    pos,
    edge_labels=edge_labels
)
import matplotlib.patches as mpatches

red_patch = mpatches.Patch(
    color='red',
    label='Suspicious Account'
)

blue_patch = mpatches.Patch(
    color='lightblue',
    label='Normal Account'
)

plt.legend(
    handles=[red_patch, blue_patch]
)

plt.show()

accounts = []
totals = []

for node in G.nodes():

    total_sent = 0

    for neighbor in G.successors(node):

        total_sent += G[node][neighbor]['weight']

    accounts.append(node)
    totals.append(total_sent)

plt.figure(figsize=(8,5))

plt.bar(accounts, totals)

plt.title("Total Amount Sent By Accounts")

plt.xlabel("Accounts")

plt.ylabel("Amount")

plt.show()
# Fraud detection
print("\nSuspicious Accounts:")

for node in G.nodes():

    total_sent = 0

    for neighbor in G.successors(node):

        total_sent += G[node][neighbor]['weight']

    if total_sent > 2000:

        print(node, "is suspicious")

# Detect circular transactions
print("\nCircular Transactions:")

cycles = list(nx.simple_cycles(G))

for cycle in cycles:
    print(cycle)