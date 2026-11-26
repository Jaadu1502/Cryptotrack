import pandas as pd
import numpy as np
import json
import os

# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading data...")
edges  = pd.read_csv("data/elliptic/elliptic_txs_edgelist.csv")
data   = pd.read_csv("data/elliptic/elliptic_clean.csv")

# Load SHAP explanations (has risk scores for all transactions)
with open("models/xai/shap_explanations.json", "r") as f:
    shap_data = json.load(f)

# Build txId → explanation lookup
tx_lookup = {str(e["txId"]): e for e in shap_data}

print(f"Loaded {len(edges)} edges, {len(data)} transactions, {len(shap_data)} SHAP explanations")

# ── Build wallet profiles ─────────────────────────────────────────────────────

print("Building wallet profiles...")

wallet_profiles = {}

for _, row in edges.iterrows():
    src = str(int(row["txId1"]))
    dst = str(int(row["txId2"]))

    if src not in wallet_profiles:
        wallet_profiles[src] = {
            "walletId"        : src,
            "outgoing_txs"    : [],   # transactions sent to
            "incoming_txs"    : [],   # transactions received from
        }

    wallet_profiles[src]["outgoing_txs"].append(dst)

    # Also track incoming for destination
    if dst not in wallet_profiles:
        wallet_profiles[dst] = {
            "walletId"        : dst,
            "outgoing_txs"    : [],
            "incoming_txs"    : [],
        }
    wallet_profiles[dst]["incoming_txs"].append(src)

print(f"Found {len(wallet_profiles)} unique wallets in transaction graph")

# ── Score each wallet ─────────────────────────────────────────────────────────
print("Scoring wallets...")

scored_wallets = []

for wallet_id, profile in wallet_profiles.items():
    outgoing = profile["outgoing_txs"]
    incoming = profile["incoming_txs"]
    all_txs  = list(set(outgoing + incoming + [wallet_id]))

    # Get risk scores for all connected transactions
    risk_scores = []
    tx_details  = []

    for tx_id in all_txs:
        if tx_id in tx_lookup:
            tx  = tx_lookup[tx_id]
            risk_scores.append(tx["risk_score_pct"])
            tx_details.append({
                "txId"          : tx["txId"],
                "risk_score_pct": tx["risk_score_pct"],
                "risk_tier"     : tx["risk_tier"],
                "predicted"     : tx["predicted"],
                "direction"     : "outgoing" if tx_id in outgoing else "incoming" if tx_id in incoming else "self",
            })

    if not risk_scores:
        continue

    # Wallet risk metrics
    max_risk   = max(risk_scores)
    avg_risk   = np.mean(risk_scores)
    high_count = sum(1 for s in risk_scores if s >= 75)
    med_count  = sum(1 for s in risk_scores if 45 <= s < 75)
    low_count  = sum(1 for s in risk_scores if s < 45)
    total_txs  = len(risk_scores)

    # Peeling chain detection:
    # A wallet is flagged as a peeling chain suspect if:
    # - It has many outgoing transactions (fan-out)
    # - Most destinations are single-use (appear only once in edges)
    # - High proportion of connected high risk transactions
    out_count        = len(outgoing)
    peel_chain_score = 0

    if out_count >= 3:
        # Check how many destinations appear only once (temporary wallets)
        dst_counts = edges[edges["txId1"] == int(wallet_id)]["txId2"].value_counts()
        single_use = (dst_counts == 1).sum()
        if out_count > 0:
            peel_ratio = single_use / out_count
            if peel_ratio >= 0.7 and high_count >= 2:
                peel_chain_score = round(peel_ratio * 100, 1)

    # Overall wallet risk tier
    if max_risk >= 75 or high_count >= 2 or peel_chain_score > 0:
        wallet_tier = "High Risk"
    elif avg_risk >= 45 or med_count >= 2:
        wallet_tier = "Medium Risk"
    else:
        wallet_tier = "Low Risk"

    # Sort transactions by risk score descending
    tx_details.sort(key=lambda x: x["risk_score_pct"], reverse=True)

    scored_wallets.append({
        "walletId"        : wallet_id,
        "wallet_tier"     : wallet_tier,
        "max_risk_pct"    : round(float(max_risk), 2),
        "avg_risk_pct"    : round(float(avg_risk), 2),
        "total_txs"       : int(total_txs),
        "high_risk_count" : int(high_count),
        "med_risk_count"  : int(med_count),
        "low_risk_count"  : int(low_count),
        "outgoing_count"  : int(out_count),
        "incoming_count"  : int(len(incoming)),
        "peel_chain_score": float(peel_chain_score),
        "is_peel_chain"   : bool(peel_chain_score > 0),
        "transactions"    : tx_details[:20],
    })

# ── Sort by max risk descending ───────────────────────────────────────────────
scored_wallets.sort(key=lambda w: w["max_risk_pct"], reverse=True)

# ── Summary stats ─────────────────────────────────────────────────────────────
total         = len(scored_wallets)
high_risk     = sum(1 for w in scored_wallets if w["wallet_tier"] == "High Risk")
med_risk      = sum(1 for w in scored_wallets if w["wallet_tier"] == "Medium Risk")
low_risk      = sum(1 for w in scored_wallets if w["wallet_tier"] == "Low Risk")
peel_chains   = sum(1 for w in scored_wallets if w["is_peel_chain"])

summary = {
    "total_wallets"     : total,
    "high_risk_wallets" : high_risk,
    "med_risk_wallets"  : med_risk,
    "low_risk_wallets"  : low_risk,
    "peel_chain_wallets": peel_chains,
}

print(f"\n── Wallet Risk Summary ──")
print(f"Total Wallets    : {total}")
print(f"High Risk        : {high_risk}")
print(f"Medium Risk      : {med_risk}")
print(f"Low Risk         : {low_risk}")
print(f"Peel Chain Flags : {peel_chains}")

# ── Save ──────────────────────────────────────────────────────────────────────
os.makedirs("models/wallets", exist_ok=True)

output = {
    "summary" : summary,
    "wallets" : scored_wallets,
}

with open("models/wallets/wallet_profiles.json", "w") as f:
    json.dump(output, f, indent=2)

print(f"\nWallet profiles saved to models/wallets/wallet_profiles.json")