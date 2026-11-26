from flask import Flask, jsonify, request
from flask_cors import CORS
import json
import os
import pandas as pd

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}}, supports_credentials=True)

# ── Load data once at startup ─────────────────────────────────────────────────
SHAP_PATH       = "models/xai/shap_explanations.json"
IMPORTANCE_PATH = "models/xai/global_feature_importance.csv"
WALLETS_PATH    = "models/wallets/wallet_profiles.json"
METRICS_PATH    = "models/metrics/model_metrics.json"

print("Loading SHAP explanations...")
with open(SHAP_PATH, "r") as f:
    ALL_EXPLANATIONS = json.load(f)
TX_LOOKUP = {str(e["txId"]): e for e in ALL_EXPLANATIONS}
print(f"Loaded {len(ALL_EXPLANATIONS)} transactions.")

print("Loading wallet profiles...")
if os.path.exists(WALLETS_PATH):
    with open(WALLETS_PATH, "r") as f:
        WALLET_DATA = json.load(f)
    ALL_WALLETS   = WALLET_DATA["wallets"]
    WALLET_SUMMARY = WALLET_DATA["summary"]
    WALLET_LOOKUP  = {str(w["walletId"]): w for w in ALL_WALLETS}
    print(f"Loaded {len(ALL_WALLETS)} wallet profiles.")
else:
    ALL_WALLETS    = []
    WALLET_SUMMARY = {}
    WALLET_LOOKUP  = {}
    print("Wallet profiles not found. Run wallet_aggregator.py first.")

# Load model metrics
MODEL_METRICS = {}
if os.path.exists(METRICS_PATH):
    with open(METRICS_PATH, "r") as f:
        MODEL_METRICS = json.load(f)
    print("Model metrics loaded.")
else:
    # Default fallback metrics
    MODEL_METRICS = {
        "fusion" : { "roc_auc": 0.8807, "accuracy": 95.68 },
        "gnn"    : { "roc_auc": 0.8356, "accuracy": 92.57 },
        "bilstm" : { "roc_auc": 0.8847, "accuracy": 95.68 },
        "overall": { "display_accuracy": "95.68%", "display_roc_auc": "0.88" }
    }
    print("Using default metrics. Run save_metrics.py to generate dynamic metrics.")

def make_response(data, status=200):
    return jsonify(data), status


# ── Transaction Routes ────────────────────────────────────────────────────────

@app.route("/api/stats", methods=["GET"])
def get_stats():
    high    = sum(1 for e in ALL_EXPLANATIONS if e["risk_tier"] == "High Risk")
    medium  = sum(1 for e in ALL_EXPLANATIONS if e["risk_tier"] == "Medium Risk")
    low     = sum(1 for e in ALL_EXPLANATIONS if e["risk_tier"] == "Low Risk")
    illicit = sum(1 for e in ALL_EXPLANATIONS if e["predicted"] == "Illicit")
    licit   = sum(1 for e in ALL_EXPLANATIONS if e["predicted"] == "Licit")

    # Count live transactions if they exist
    live_count = 0
    live_path  = "data/live/live_transactions.csv"
    if os.path.exists(live_path):
        try:
            live_df    = pd.read_csv(live_path)
            live_count = len(live_df)
        except:
            live_count = 0

    return make_response({
        "total"        : len(ALL_EXPLANATIONS) + live_count,
        "base_total"   : len(ALL_EXPLANATIONS),
        "live_total"   : live_count,
        "high_risk"    : high,
        "medium_risk"  : medium,
        "low_risk"     : low,
        "illicit_count": illicit,
        "licit_count"  : licit,
    })


@app.route("/api/transactions", methods=["GET"])
def get_transactions():
    page      = int(request.args.get("page",     1))
    per_page  = min(int(request.args.get("per_page", 50)), 200)
    tier      = request.args.get("tier",      None)
    predicted = request.args.get("predicted", None)
    split     = request.args.get("split",     None)
    sort      = request.args.get("sort",      "desc")

    results = ALL_EXPLANATIONS
    if tier:      results = [e for e in results if e["risk_tier"] == tier]
    if predicted: results = [e for e in results if e["predicted"] == predicted]
    if split:     results = [e for e in results if e["split"] == split]

    if sort == "natural":
        pass
    else:
        results = sorted(results, key=lambda e: e["risk_score_pct"], reverse=(sort != "asc"))

    total     = len(results)
    start     = (page - 1) * per_page
    page_data = results[start:start + per_page]

    slim = [{
        "txId"          : e["txId"],
        "risk_score_pct": e["risk_score_pct"],
        "risk_tier"     : e["risk_tier"],
        "predicted"     : e["predicted"],
        "true_label"    : e["true_label"],
        "split"         : e["split"],
    } for e in page_data]

    return make_response({
        "page"       : page,
        "per_page"   : per_page,
        "total"      : total,
        "total_pages": (total + per_page - 1) // per_page,
        "transactions": slim,
    })


def get_live_tx(tx_id):
    """Look up a live transaction from the database and format it like Elliptic data"""
    import sqlite3
    db_path = "data/live/cryptotrack.db"
    if not os.path.exists(db_path):
        return None
    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        c.execute("SELECT * FROM live_transactions WHERE tx_id = ?", (str(tx_id),))
        row = c.fetchone()
        conn.close()
        if not row:
            return None
        row = dict(row)
        # Format to match Elliptic transaction structure
        shap_factors = json.loads(row.get("shap_factors", "[]"))
        reasons = [{"feature": f, "shap_value": 0.5, "direction": "increases illicit risk"} for f in shap_factors]
        return {
            "txId"          : row["tx_id"],
            "risk_score_pct": round(float(row["risk_score"]), 2),
            "risk_tier"     : row["risk_tier"],
            "predicted"     : row["predicted"],
            "true_label"    : row["predicted"],
            "split"         : "live",
            "top_reasons"   : reasons,
            "amount"        : row["amount"],
            "gas_fee"       : row.get("gas_fee", 0.0001),
            "sender_wallet" : row["sender_wallet"],
            "receiver_wallet": row["receiver_wallet"],
            "timestamp_step": row["timestamp_step"],
            "is_live"       : True,
        }
    except Exception as e:
        print(f"Live tx lookup error: {e}")
        return None


@app.route("/api/transactions/<tx_id>", methods=["GET"])
def get_transaction(tx_id):
    # Check Elliptic dataset first
    tx = TX_LOOKUP.get(str(tx_id))
    if not tx:
        # Check live transactions
        tx = get_live_tx(tx_id)
    if not tx:
        return make_response({"error": f"Transaction {tx_id} not found."}, 404)
    return make_response(tx)


@app.route("/api/search", methods=["GET"])
def search_transaction():
    tx_id = request.args.get("txId", "").strip()
    if not tx_id:
        return make_response({"error": "Please provide a txId query parameter."}, 400)
    # Check Elliptic dataset first
    tx = TX_LOOKUP.get(tx_id)
    if not tx:
        # Check live transactions
        tx = get_live_tx(tx_id)
    if not tx:
        return make_response({"error": f"Transaction {tx_id} not found."}, 404)
    return make_response(tx)


@app.route("/api/metrics", methods=["GET"])
def get_metrics():
    """Returns model performance metrics dynamically."""
    # Reload from file every time so it reflects retraining
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            metrics = json.load(f)
    else:
        metrics = MODEL_METRICS
    return make_response(metrics)


@app.route("/api/features", methods=["GET"])
def get_feature_importance():
    if not os.path.exists(IMPORTANCE_PATH):
        return make_response({"error": "Feature importance file not found."}, 404)
    df = pd.read_csv(IMPORTANCE_PATH)
    return make_response({"features": df.to_dict(orient="records")})


@app.route("/api/health", methods=["GET"])
def health():
    return make_response({
        "status"              : "ok",
        "transactions_loaded" : len(ALL_EXPLANATIONS),
        "wallets_loaded"      : len(ALL_WALLETS),
    })


# ── Wallet Routes ─────────────────────────────────────────────────────────────

@app.route("/api/wallets/live", methods=["GET"])
def get_live_wallets():
    """Returns registered live wallets with their stats"""
    import sqlite3 as sq
    db_path = "data/live/cryptotrack.db"
    if not os.path.exists(db_path):
        return make_response({"wallets": [], "total": 0})
    try:
        conn = sq.connect(db_path)
        conn.row_factory = sq.Row
        c = conn.cursor()
        c.execute("""
            SELECT
                u.wallet_id, u.username, u.full_name,
                u.balance, u.created_at,
                COUNT(t.id) as tx_count,
                COALESCE(MAX(t.risk_score), 0) as max_risk,
                COALESCE(AVG(t.risk_score), 0) as avg_risk
            FROM users u
            LEFT JOIN live_transactions t
                ON t.sender_wallet = u.wallet_id OR t.receiver_wallet = u.wallet_id
            GROUP BY u.wallet_id
            ORDER BY max_risk DESC
        """)
        rows = [dict(r) for r in c.fetchall()]
        conn.close()

        # Add risk tier
        for w in rows:
            if w["max_risk"] >= 75:   w["wallet_tier"] = "High Risk"
            elif w["max_risk"] >= 45: w["wallet_tier"] = "Medium Risk"
            else:                     w["wallet_tier"] = "Low Risk"
            w["max_risk"]  = round(float(w["max_risk"]), 2)
            w["avg_risk"]  = round(float(w["avg_risk"]), 2)

        return make_response({"wallets": rows, "total": len(rows)})
    except Exception as e:
        return make_response({"wallets": [], "total": 0, "error": str(e)})


@app.route("/api/wallets/stats", methods=["GET"])
def get_wallet_stats():
    """
    Returns wallet-level summary statistics.
    """
    return make_response(WALLET_SUMMARY)


@app.route("/api/wallets", methods=["GET"])
def get_wallets():
    """
    Returns paginated list of wallet risk profiles.
    Query params:
      - page     : page number (default 1)
      - per_page : results per page (default 50, max 200)
      - tier     : filter by wallet_tier (High Risk / Medium Risk / Low Risk)
      - peel     : if "true", filter only peel chain wallets
      - sort     : max_risk / avg_risk (default max_risk desc)
    """
    page     = int(request.args.get("page",     1))
    per_page = min(int(request.args.get("per_page", 50)), 200)
    tier     = request.args.get("tier",  None)
    peel     = request.args.get("peel",  None)
    sort     = request.args.get("sort",  "max_risk")

    results = ALL_WALLETS
    if tier: results = [w for w in results if w["wallet_tier"] == tier]
    if peel == "true": results = [w for w in results if w["is_peel_chain"]]

    if sort == "avg_risk":
        results = sorted(results, key=lambda w: w["avg_risk_pct"], reverse=True)
    else:
        results = sorted(results, key=lambda w: w["max_risk_pct"], reverse=True)

    total     = len(results)
    start     = (page - 1) * per_page
    page_data = results[start:start + per_page]

    # Slim version for list view
    slim = [{
        "walletId"        : w["walletId"],
        "wallet_tier"     : w["wallet_tier"],
        "max_risk_pct"    : w["max_risk_pct"],
        "avg_risk_pct"    : w["avg_risk_pct"],
        "total_txs"       : w["total_txs"],
        "high_risk_count" : w["high_risk_count"],
        "outgoing_count"  : w["outgoing_count"],
        "incoming_count"  : w["incoming_count"],
        "is_peel_chain"   : w["is_peel_chain"],
        "peel_chain_score": w["peel_chain_score"],
    } for w in page_data]

    return make_response({
        "page"       : page,
        "per_page"   : per_page,
        "total"      : total,
        "total_pages": (total + per_page - 1) // per_page,
        "wallets"    : slim,
    })


@app.route("/api/wallets/<wallet_id>", methods=["GET"])
def get_wallet(wallet_id):
    """
    Returns full details for a single wallet including all its transactions.
    Example: /api/wallets/12780335
    """
    wallet = WALLET_LOOKUP.get(str(wallet_id))
    if not wallet:
        return make_response({"error": f"Wallet {wallet_id} not found."}, 404)
    return make_response(wallet)


@app.route("/api/wallets/search", methods=["GET"])
def search_wallet():
    """
    Search for a wallet by ID.
    Example: /api/wallets/search?walletId=12780335
    """
    wallet_id = request.args.get("walletId", "").strip()
    if not wallet_id:
        return make_response({"error": "Please provide a walletId query parameter."}, 400)
    wallet = WALLET_LOOKUP.get(wallet_id)
    if not wallet:
        return make_response({"error": f"Wallet {wallet_id} not found."}, 404)
    return make_response(wallet)


# ── Auth & Live Transaction Routes ───────────────────────────────────────────
from auth import (
    register_user, verify_otp, login_user,
    get_user_by_wallet, get_user_by_email,
    claim_faucet, send_transaction,
    get_wallet_transactions, delete_account,
    calculate_gas_fee,
)

@app.route("/api/auth/register", methods=["POST"])
def register():
    body      = request.get_json()
    email     = body.get("email",     "").strip().lower()
    pwd       = body.get("password",  "")
    username  = body.get("username",  "").strip()
    full_name = body.get("fullName",  "").strip()

    if not email or not pwd:
        return make_response({"error": "Email and password required."}, 400)
    if not username:
        return make_response({"error": "Username required."}, 400)
    if not full_name:
        return make_response({"error": "Full name required."}, 400)
    if len(pwd) < 6:
        return make_response({"error": "Password must be at least 6 characters."}, 400)
    if len(username) < 3:
        return make_response({"error": "Username must be at least 3 characters."}, 400)
    if not username.isalnum() and "_" not in username:
        return make_response({"error": "Username can only contain letters, numbers and underscores."}, 400)

    result = register_user(email, pwd, username, full_name)
    if "error" in result:
        return make_response(result, 400)
    return make_response(result, 201)


@app.route("/api/auth/verify", methods=["POST"])
def verify():
    body  = request.get_json()
    email = body.get("email", "").strip().lower()
    otp   = body.get("otp", "").strip()
    if not email or not otp:
        return make_response({"error": "Email and OTP required."}, 400)
    result = verify_otp(email, otp)
    if "error" in result:
        return make_response(result, 400)
    return make_response(result)


@app.route("/api/auth/login", methods=["POST"])
def login():
    body  = request.get_json()
    email = body.get("email", "").strip().lower()
    pwd   = body.get("password", "")
    if not email or not pwd:
        return make_response({"error": "Email and password required."}, 400)
    result = login_user(email, pwd)
    if "error" in result:
        return make_response(result, 401)
    return make_response(result)


@app.route("/api/wallet/me", methods=["GET"])
def wallet_me():
    wallet_id = request.args.get("walletId", "").strip()
    if not wallet_id:
        return make_response({"error": "walletId required."}, 400)
    user = get_user_by_wallet(wallet_id)
    if not user:
        return make_response({"error": "Wallet not found."}, 404)
    return make_response({
        "wallet_id": user["wallet_id"],
        "email"    : user["email"],
        "balance"  : user["balance"],
    })


@app.route("/api/wallet/faucet", methods=["POST"])
def faucet():
    body      = request.get_json()
    wallet_id = body.get("walletId", "").strip()
    if not wallet_id:
        return make_response({"error": "walletId required."}, 400)
    result = claim_faucet(wallet_id)
    if "error" in result:
        return make_response(result, 400)
    return make_response(result)


@app.route("/api/wallet/send", methods=["POST"])
def send():
    body            = request.get_json()
    sender_wallet   = body.get("senderWallet", "").strip()
    receiver_wallet = body.get("receiverWallet", "").strip()
    amount          = float(body.get("amount", 0))
    if not sender_wallet or not receiver_wallet:
        return make_response({"error": "Sender and receiver wallets required."}, 400)
    result = send_transaction(sender_wallet, receiver_wallet, amount)
    if "error" in result:
        return make_response(result, 400)
    return make_response(result)


@app.route("/api/wallet/transactions", methods=["GET"])
def wallet_txs():
    wallet_id = request.args.get("walletId", "").strip()
    if not wallet_id:
        return make_response({"error": "walletId required."}, 400)
    txs = get_wallet_transactions(wallet_id)
    return make_response({"transactions": txs})


@app.route("/api/wallet/lookup", methods=["GET"])
def wallet_lookup_route():
    wallet_id = request.args.get("walletId", "").strip()
    if not wallet_id:
        return make_response({"error": "walletId required."}, 400)
    user = get_user_by_wallet(wallet_id)
    if not user:
        return make_response({"exists": False})
    return make_response({"exists": True, "wallet_id": wallet_id})

@app.route("/api/wallet/estimate-fee", methods=["GET"])
def estimate_fee():
    """Returns estimated gas fee for a given amount"""
    try:
        amount = float(request.args.get("amount", 0))
        if amount <= 0:
            return make_response({"fee": 0.0001, "total": amount + 0.0001})
        fee   = calculate_gas_fee(amount)
        total = round(amount + fee, 6)
        return make_response({"fee": fee, "total": total})
    except:
        return make_response({"fee": 0.0001, "total": 0.0001})


@app.route("/api/wallet/delete", methods=["POST"])
def delete_acc():
    body      = request.get_json()
    wallet_id = body.get("walletId",  "").strip()
    password  = body.get("password",  "")
    if not wallet_id or not password:
        return make_response({"error": "Wallet ID and password required."}, 400)
    result = delete_account(wallet_id, password)
    if "error" in result:
        return make_response(result, 400)
    return make_response(result)


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, port=5000)