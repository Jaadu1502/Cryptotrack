import sqlite3
import hashlib
import random
import string
import time
import json
import os
import numpy as np
import pandas as pd
from datetime import datetime

DB_PATH = "data/live/cryptotrack.db"
LIVE_TX_PATH = "data/live/live_transactions.csv"
LIVE_SHAP_PATH = "data/live/live_shap.json"

# ── Database setup ────────────────────────────────────────────────────────────
def get_db():
    os.makedirs("data/live", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    c = conn.cursor()

    # Users table
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            email         TEXT UNIQUE NOT NULL,
            username      TEXT UNIQUE NOT NULL,
            full_name     TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            wallet_id     TEXT UNIQUE NOT NULL,
            balance       REAL DEFAULT 0.0,
            is_verified   INTEGER DEFAULT 0,
            otp           TEXT,
            otp_expires   REAL,
            created_at    REAL DEFAULT (strftime('%s','now')),
            last_faucet   REAL DEFAULT 0
        )
    """)

    # Add columns to existing db if they don't exist (migration)
    try:
        c.execute("ALTER TABLE users ADD COLUMN username TEXT")
    except: pass
    try:
        c.execute("ALTER TABLE users ADD COLUMN full_name TEXT")
    except: pass

    # Transactions table
    c.execute("""
        CREATE TABLE IF NOT EXISTS live_transactions (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            tx_id           TEXT UNIQUE NOT NULL,
            sender_wallet   TEXT NOT NULL,
            receiver_wallet TEXT NOT NULL,
            amount          REAL NOT NULL,
            gas_fee         REAL DEFAULT 0.0,
            timestamp_step  INTEGER NOT NULL,
            risk_score      REAL DEFAULT 0.0,
            risk_tier       TEXT DEFAULT 'Low Risk',
            predicted       TEXT DEFAULT 'Licit',
            created_at      REAL DEFAULT (strftime('%s','now')),
            shap_factors    TEXT DEFAULT '[]'
        )
    """)

    # Migration — add gas_fee if not exists
    try:
        c.execute("ALTER TABLE live_transactions ADD COLUMN gas_fee REAL DEFAULT 0.0")
    except: pass

    conn.commit()
    conn.close()
    print("Database initialized.")

# ── Helpers ───────────────────────────────────────────────────────────────────
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def calculate_gas_fee(amount):
    """
    Dynamic gas fee based on transaction amount.
    Mirrors real Bitcoin fee structure:
    - Small amounts (<0.1 BTC)  → flat ₿0.0001 minimum
    - Medium amounts (0.1–1.0)  → 0.1% of amount
    - Large amounts (>1.0)      → 0.05% of amount
    """
    if amount < 0.1:
        fee = 0.0001
    elif amount <= 1.0:
        fee = round(amount * 0.001, 6)
    else:
        fee = round(amount * 0.0005, 6)
    return max(fee, 0.0001)  # minimum fee always ₿0.0001

def generate_wallet_id():
    """Generate a wallet ID in the same format as Elliptic dataset (8-9 digit number)"""
    conn = get_db()
    c = conn.cursor()
    while True:
        # Generate 8-9 digit number like dataset txIds
        wallet_id = str(random.randint(100000000, 999999999))
        c.execute("SELECT id FROM users WHERE wallet_id = ?", (wallet_id,))
        if not c.fetchone():
            conn.close()
            return wallet_id

def generate_tx_id():
    """Generate a transaction ID in the same format as Elliptic dataset"""
    conn = get_db()
    c = conn.cursor()
    while True:
        tx_id = str(random.randint(100000000, 999999999))
        c.execute("SELECT id FROM live_transactions WHERE tx_id = ?", (tx_id,))
        if not c.fetchone():
            conn.close()
            return tx_id

def generate_otp():
    return ''.join(random.choices(string.digits, k=6))

def get_next_timestamp():
    """
    Quarterly timestamp system — every 3 months = 1 new timestamp step.
    Dataset covers 49 steps (~weekly). Live transactions continue quarterly:
    
    Q1 2026 (Jan-Mar)  = timestamp 50
    Q2 2026 (Apr-Jun)  = timestamp 51
    Q3 2026 (Jul-Sep)  = timestamp 52
    Q4 2026 (Oct-Dec)  = timestamp 53
    Q1 2027 (Jan-Mar)  = timestamp 54
    ... and so on
    """
    from datetime import datetime
    now          = datetime.now()
    base_year    = 2026
    base_quarter = 1   # Q1 2026 = timestamp 50
    base_step    = 50

    current_quarter  = (now.month - 1) // 3 + 1
    quarters_elapsed = (now.year - base_year) * 4 + (current_quarter - base_quarter)
    return base_step + max(0, quarters_elapsed)

# ── Feature generation ────────────────────────────────────────────────────────
def generate_features(amount, sender_wallet, receiver_wallet, timestamp_step):
    """
    Generate realistic features by sampling from the dataset.
    Uses a mix of illicit and licit transactions based on:
    - Transaction amount (larger = more suspicious)
    - Number of past transactions from sender (more = more suspicious)
    - Random variance to make each transaction unique
    """
    try:
        data = pd.read_csv("data/elliptic/elliptic_clean.csv")
        feature_cols = [c for c in data.columns if c not in ['txId', 'class', 'label', 'f1']]

        # Count sender's past transactions — more past txs = higher suspicion
        past_tx_count = 0
        if os.path.exists(DB_PATH):
            conn = get_db()
            c    = conn.cursor()
            c.execute("SELECT COUNT(*) FROM live_transactions WHERE sender_wallet = ?", (sender_wallet,))
            past_tx_count = c.fetchone()[0]
            conn.close()

        # Determine illicit mix ratio based on amount and past behavior
        # Small amount + few past txs = mostly licit sample
        # Large amount + many past txs = mostly illicit sample
        amount_factor  = min(amount / 2.0, 1.0)          # 0→0, 2+→1
        history_factor = min(past_tx_count / 5.0, 1.0)   # 0→0, 5+→1
        illicit_ratio  = (amount_factor * 0.6 + history_factor * 0.4)
        illicit_ratio  = max(0.05, min(illicit_ratio, 0.95))  # clamp 5%–95%

        # Sample from illicit and licit pools
        illicit_pool = data[data['label'] == 1][feature_cols]
        licit_pool   = data[data['label'] == 0][feature_cols]

        n_illicit = max(1, int(50 * illicit_ratio))
        n_licit   = max(1, 50 - n_illicit)

        illicit_sample = illicit_pool.sample(min(n_illicit, len(illicit_pool)), random_state=random.randint(0,9999))
        licit_sample   = licit_pool.sample(min(n_licit,   len(licit_pool)),   random_state=random.randint(0,9999))

        combined = pd.concat([illicit_sample, licit_sample])
        base_features = combined.mean().values

        # Add small noise for uniqueness
        noise = np.random.normal(0, 0.05, len(base_features))
        features = base_features + noise

        print(f"Feature generation: amount={amount}, illicit_ratio={illicit_ratio:.2f}, past_txs={past_tx_count}")
        return features, feature_cols

    except Exception as e:
        print(f"Feature generation error: {e}")
        return None, None

# ── Model scoring ─────────────────────────────────────────────────────────────
def score_transaction(features, feature_cols):
    """
    Run features through saved BiLSTM + GNN embeddings approach.
    Since we can't run the full GNN on a single node, we use the fusion
    model with interpolated embeddings.
    """
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import precision_recall_curve
        import joblib

        # Load embeddings from training
        gnn_emb    = pd.read_csv("models/gnn/gnn_embeddings.csv")
        bilstm_emb = pd.read_csv("models/bilstm/bilstm_embeddings.csv")
        data       = pd.read_csv("data/elliptic/elliptic_clean.csv")
        labels     = data["label"].reset_index(drop=True)

        gnn_emb.columns    = [f"gnn_{c}"    for c in gnn_emb.columns]
        bilstm_emb.columns = [f"bilstm_{c}" for c in bilstm_emb.columns]

        X = pd.concat([gnn_emb, bilstm_emb], axis=1).reset_index(drop=True)
        y = labels

        train_idx = np.load("data/train_idx.npy")
        test_idx  = np.load("data/test_idx.npy")

        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]

        scaler         = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)

        # Train fusion model
        model = LogisticRegression(max_iter=1000, class_weight="balanced", C=0.1, random_state=42)
        model.fit(X_train_scaled, y_train)

        # Threshold
        train_probs = model.predict_proba(X_train_scaled)[:, 1]
        prec, rec, thresholds = precision_recall_curve(y_train, train_probs)
        f1 = 2 * (prec[:-1] * rec[:-1]) / (prec[:-1] + rec[:-1] + 1e-8)
        best_threshold = thresholds[np.argmax(f1)]

        # For new transaction: interpolate embeddings from nearest neighbors
        # Find the most similar transaction in the dataset based on features
        feat_df = data[[c for c in data.columns if c not in ['txId','class','label','f1']]]
        feat_arr = feat_df.values

        # Normalize input features
        feat_norm = (features - feat_arr.mean(axis=0)) / (feat_arr.std(axis=0) + 1e-8)
        feat_arr_norm = (feat_arr - feat_arr.mean(axis=0)) / (feat_arr.std(axis=0) + 1e-8)

        # Find k nearest neighbors
        distances = np.linalg.norm(feat_arr_norm - feat_norm, axis=1)
        k = 5
        nearest_idx = np.argsort(distances)[:k]

        # Interpolate embeddings from nearest neighbors
        new_gnn    = gnn_emb.iloc[nearest_idx].mean().values
        new_bilstm = bilstm_emb.iloc[nearest_idx].mean().values

        new_x = np.concatenate([new_gnn, new_bilstm]).reshape(1, -1)
        new_x_scaled = scaler.transform(new_x)

        # Score
        prob      = float(model.predict_proba(new_x_scaled)[0][1])
        predicted = "Illicit" if prob >= best_threshold else "Licit"

        # Risk tier
        if prob * 100 >= 75:   tier = "High Risk"
        elif prob * 100 >= 45: tier = "Medium Risk"
        else:                  tier = "Low Risk"

        # Get SHAP-like feature importance (use model coefficients as proxy)
        import shap
        explainer   = shap.LinearExplainer(model, X_train_scaled)
        shap_values = explainer.shap_values(new_x_scaled)[0]

        feature_names = list(X.columns)
        shap_series   = pd.Series(shap_values, index=feature_names)
        top_factors   = shap_series.abs().nlargest(7).index.tolist()

        return {
            "risk_score" : round(prob * 100, 2),
            "risk_tier"  : tier,
            "predicted"  : predicted,
            "shap_factors": top_factors,
        }

    except Exception as e:
        print(f"Scoring error: {e}")
        return {
            "risk_score"  : 0.0,
            "risk_tier"   : "Low Risk",
            "predicted"   : "Licit",
            "shap_factors": [],
        }

# ── Auth functions ────────────────────────────────────────────────────────────
def register_user(email, password, username, full_name):
    conn = get_db()
    c    = conn.cursor()

    # Check email
    c.execute("SELECT id FROM users WHERE email = ?", (email,))
    if c.fetchone():
        conn.close()
        return {"error": "Email already registered."}

    # Check username
    c.execute("SELECT id FROM users WHERE username = ?", (username.lower(),))
    if c.fetchone():
        conn.close()
        return {"error": "Username already taken."}

    wallet_id     = generate_wallet_id()
    password_hash = hash_password(password)
    otp           = generate_otp()
    otp_expires   = time.time() + 600  # 10 minutes

    c.execute("""
        INSERT INTO users (email, username, full_name, password_hash, wallet_id, otp, otp_expires)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (email, username.lower(), full_name, password_hash, wallet_id, otp, otp_expires))

    conn.commit()
    conn.close()

    print(f"[MOCK OTP] Email: {email} | OTP: {otp}")

    return {
        "message"  : "Registration successful. Check your email for OTP.",
        "mock_otp" : otp,
        "wallet_id": wallet_id,
        "username" : username.lower(),
    }

def verify_otp(email, otp):
    conn = get_db()
    c    = conn.cursor()

    c.execute("SELECT * FROM users WHERE email = ?", (email,))
    user = c.fetchone()

    if not user:
        conn.close()
        return {"error": "User not found."}

    if user["otp"] != otp:
        conn.close()
        return {"error": "Invalid OTP."}

    if time.time() > user["otp_expires"]:
        conn.close()
        return {"error": "OTP expired. Please register again."}

    c.execute("UPDATE users SET is_verified = 1, otp = NULL WHERE email = ?", (email,))
    conn.commit()
    conn.close()

    return {"message": "Email verified successfully. You can now login."}

def login_user(email, password):
    conn = get_db()
    c    = conn.cursor()

    c.execute("SELECT * FROM users WHERE email = ?", (email,))
    user = c.fetchone()

    if not user:
        conn.close()
        return {"error": "Email not found."}

    if user["password_hash"] != hash_password(password):
        conn.close()
        return {"error": "Incorrect password."}

    if not user["is_verified"]:
        conn.close()
        return {"error": "Please verify your email first."}

    conn.close()
    return {
        "message"  : "Login successful.",
        "user_id"  : user["id"],
        "email"    : user["email"],
        "username" : user["username"] or "",
        "full_name": user["full_name"] or "",
        "wallet_id": user["wallet_id"],
        "balance"  : user["balance"],
    }

def get_user_by_wallet(wallet_id):
    conn = get_db()
    c    = conn.cursor()
    c.execute("SELECT * FROM users WHERE wallet_id = ?", (wallet_id,))
    user = c.fetchone()
    conn.close()
    return dict(user) if user else None

def get_user_by_email(email):
    conn = get_db()
    c    = conn.cursor()
    c.execute("SELECT * FROM users WHERE email = ?", (email,))
    user = c.fetchone()
    conn.close()
    return dict(user) if user else None

# ── Faucet ────────────────────────────────────────────────────────────────────
def claim_faucet(wallet_id):
    conn = get_db()
    c    = conn.cursor()

    c.execute("SELECT * FROM users WHERE wallet_id = ?", (wallet_id,))
    user = c.fetchone()

    if not user:
        conn.close()
        return {"error": "Wallet not found."}

    # Check 24 hour cooldown
    now = time.time()
    if now - user["last_faucet"] < 86400:
        hours_left = round((86400 - (now - user["last_faucet"])) / 3600, 1)
        conn.close()
        return {"error": f"Faucet available in {hours_left} hours."}

    # Give 1 BTC
    faucet_amount = 1.0
    c.execute("""
        UPDATE users SET balance = balance + ?, last_faucet = ?
        WHERE wallet_id = ?
    """, (faucet_amount, now, wallet_id))

    conn.commit()
    conn.close()

    return {"message": f"₿{faucet_amount} added to your wallet!", "amount": faucet_amount}

# ── Send transaction ──────────────────────────────────────────────────────────
def send_transaction(sender_wallet, receiver_wallet, amount):
    conn = get_db()
    c    = conn.cursor()

    # Validate sender
    c.execute("SELECT * FROM users WHERE wallet_id = ?", (sender_wallet,))
    sender = c.fetchone()
    if not sender:
        conn.close()
        return {"error": "Sender wallet not found."}

    # Validate receiver — only registered users
    c.execute("SELECT * FROM users WHERE wallet_id = ?", (receiver_wallet,))
    receiver = c.fetchone()
    if not receiver:
        conn.close()
        return {"error": "Receiver wallet not found. You can only send to registered CryptoTrack wallets."}

    if sender_wallet == receiver_wallet:
        conn.close()
        return {"error": "Cannot send to your own wallet."}

    if amount <= 0:
        conn.close()
        return {"error": "Amount must be greater than 0."}

    # Calculate gas fee
    gas_fee   = calculate_gas_fee(amount)
    total_cost = round(amount + gas_fee, 6)

    if sender["balance"] < total_cost:
        conn.close()
        return {"error": f"Insufficient balance. You need ₿{total_cost:.6f} (₿{amount} + ₿{gas_fee} fee). You have ₿{sender['balance']:.4f}."}

    # Generate transaction
    tx_id          = generate_tx_id()
    timestamp_step = get_next_timestamp()

    # Generate features and score
    print(f"Generating features for transaction {tx_id}...")
    features, feature_cols = generate_features(amount, sender_wallet, receiver_wallet, timestamp_step)

    print(f"Scoring transaction {tx_id}...")
    score_result = score_transaction(features, feature_cols) if features is not None else {
        "risk_score": 0.0, "risk_tier": "Low Risk", "predicted": "Licit", "shap_factors": []
    }

    # Update balances
    c.execute("UPDATE users SET balance = balance - ? WHERE wallet_id = ?", (total_cost, sender_wallet))
    c.execute("UPDATE users SET balance = balance + ? WHERE wallet_id = ?", (amount, receiver_wallet))

    # Save transaction with gas fee
    shap_factors_json = json.dumps(score_result["shap_factors"])
    c.execute("""
        INSERT INTO live_transactions
        (tx_id, sender_wallet, receiver_wallet, amount, gas_fee, timestamp_step, risk_score, risk_tier, predicted, shap_factors)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        tx_id, sender_wallet, receiver_wallet, amount, gas_fee,
        timestamp_step, score_result["risk_score"],
        score_result["risk_tier"], score_result["predicted"],
        shap_factors_json
    ))

    conn.commit()
    conn.close()

    # Save to CSV for dynamic count
    save_to_csv(tx_id, sender_wallet, receiver_wallet, amount, timestamp_step, score_result)

    return {
        "message"       : "Transaction successful!",
        "tx_id"         : tx_id,
        "amount"        : amount,
        "gas_fee"       : gas_fee,
        "total_cost"    : total_cost,
        "timestamp_step": timestamp_step,
        "risk_score"    : score_result["risk_score"],
        "risk_tier"     : score_result["risk_tier"],
        "predicted"     : score_result["predicted"],
    }

def save_to_csv(tx_id, sender, receiver, amount, timestamp_step, score_result):
    """Save transaction to live_transactions.csv for dynamic count"""
    os.makedirs("data/live", exist_ok=True)
    row = {
        "txId"           : tx_id,
        "sender_wallet"  : sender,
        "receiver_wallet": receiver,
        "amount"         : amount,
        "timestamp_step" : timestamp_step,
        "risk_score"     : score_result["risk_score"],
        "risk_tier"      : score_result["risk_tier"],
        "predicted"      : score_result["predicted"],
        "created_at"     : datetime.now().isoformat(),
    }
    df = pd.DataFrame([row])
    if os.path.exists(LIVE_TX_PATH):
        df.to_csv(LIVE_TX_PATH, mode="a", header=False, index=False)
    else:
        df.to_csv(LIVE_TX_PATH, index=False)

def get_wallet_transactions(wallet_id):
    """Get all transactions for a wallet"""
    conn = get_db()
    c    = conn.cursor()
    c.execute("""
        SELECT * FROM live_transactions
        WHERE sender_wallet = ? OR receiver_wallet = ?
        ORDER BY created_at DESC
    """, (wallet_id, wallet_id))
    rows = c.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def delete_account(wallet_id, password):
    """Delete a user account, their transactions, and CSV entries"""
    conn = get_db()
    c    = conn.cursor()
    c.execute("SELECT * FROM users WHERE wallet_id = ?", (wallet_id,))
    user = c.fetchone()
    if not user:
        conn.close()
        return {"error": "Wallet not found."}
    if user["password_hash"] != hash_password(password):
        conn.close()
        return {"error": "Incorrect password."}

    # Delete all transactions involving this wallet
    c.execute("""
        DELETE FROM live_transactions
        WHERE sender_wallet = ? OR receiver_wallet = ?
    """, (wallet_id, wallet_id))

    # Delete the user
    c.execute("DELETE FROM users WHERE wallet_id = ?", (wallet_id,))
    conn.commit()
    conn.close()

    # Remove transactions from CSV file too
    if os.path.exists(LIVE_TX_PATH):
        try:
            df = pd.read_csv(LIVE_TX_PATH)
            before = len(df)
            df = df[
                (df["sender_wallet"].astype(str) != str(wallet_id)) &
                (df["receiver_wallet"].astype(str) != str(wallet_id))
            ]
            after = len(df)
            # Save cleaned CSV — if empty write empty file with headers
            if len(df) == 0:
                # Write empty CSV with headers only
                pd.DataFrame(columns=df.columns).to_csv(LIVE_TX_PATH, index=False)
            else:
                df.to_csv(LIVE_TX_PATH, index=False)
            print(f"CSV cleanup: removed {before - after} transactions for wallet {wallet_id}")
        except Exception as e:
            print(f"CSV cleanup error: {e}")

    return {"message": "Account and all associated transactions deleted successfully."}

# Initialize DB on import
init_db()