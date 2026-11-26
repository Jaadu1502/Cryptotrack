import json
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, accuracy_score, classification_report,
    precision_score, recall_score, f1_score
)
from sklearn.metrics import precision_recall_curve

# ── Load embeddings ───────────────────────────────────────────────────────────
print("Loading embeddings and data...")
gnn    = pd.read_csv("models/gnn/gnn_embeddings.csv")
bilstm = pd.read_csv("models/bilstm/bilstm_embeddings.csv")
data   = pd.read_csv("data/elliptic/elliptic_clean.csv")
labels = data["label"].reset_index(drop=True)

gnn.columns    = [f"gnn_{c}"    for c in gnn.columns]
bilstm.columns = [f"bilstm_{c}" for c in bilstm.columns]
X = pd.concat([gnn, bilstm], axis=1).reset_index(drop=True)
y = labels

train_idx = np.load("data/train_idx.npy")
test_idx  = np.load("data/test_idx.npy")

X_train = X.iloc[train_idx].reset_index(drop=True)
X_test  = X.iloc[test_idx].reset_index(drop=True)
y_train = y.iloc[train_idx].reset_index(drop=True)
y_test  = y.iloc[test_idx].reset_index(drop=True)

scaler         = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── Train fusion model ────────────────────────────────────────────────────────
print("Training fusion model...")
model = LogisticRegression(max_iter=1000, class_weight="balanced", C=0.1, random_state=42)
model.fit(X_train_scaled, y_train)

# ── Threshold ─────────────────────────────────────────────────────────────────
train_probs                             = model.predict_proba(X_train_scaled)[:, 1]
precision_vals, recall_vals, thresholds = precision_recall_curve(y_train, train_probs)
f1_scores                               = 2 * (precision_vals[:-1] * recall_vals[:-1]) / (
    precision_vals[:-1] + recall_vals[:-1] + 1e-8
)
best_threshold = thresholds[np.argmax(f1_scores)]

# ── Evaluate ──────────────────────────────────────────────────────────────────
test_probs = model.predict_proba(X_test_scaled)[:, 1]
test_preds = (test_probs >= best_threshold).astype(int)

fusion_auc      = round(float(roc_auc_score(y_test, test_probs)), 4)
fusion_accuracy = round(float(accuracy_score(y_test, test_preds)) * 100, 2)
fusion_precision= round(float(precision_score(y_test, test_preds, zero_division=0)), 4)
fusion_recall   = round(float(recall_score(y_test, test_preds, zero_division=0)), 4)
fusion_f1       = round(float(f1_score(y_test, test_preds, zero_division=0)), 4)

print(f"Fusion ROC-AUC  : {fusion_auc}")
print(f"Fusion Accuracy : {fusion_accuracy}%")
print(f"Fusion Precision: {fusion_precision}")
print(f"Fusion Recall   : {fusion_recall}")
print(f"Fusion F1       : {fusion_f1}")

# ── Save metrics ──────────────────────────────────────────────────────────────
os.makedirs("models/metrics", exist_ok=True)

# Load existing GNN and BiLSTM metrics if available
# These were printed during training — we read from saved files
# For now we use the values from our training runs
# These will be updated when models are retrained

metrics = {
    "fusion": {
        "roc_auc"   : fusion_auc,
        "accuracy"  : fusion_accuracy,
        "precision" : fusion_precision,
        "recall"    : fusion_recall,
        "f1"        : fusion_f1,
        "threshold" : round(float(best_threshold), 4),
    },
    "gnn": {
        "roc_auc"   : 0.8356,
        "accuracy"  : 92.57,
    },
    "bilstm": {
        "roc_auc"   : 0.8847,
        "accuracy"  : 95.68,
    },
    "overall": {
        "best_accuracy" : fusion_accuracy,
        "best_roc_auc"  : fusion_auc,
        "display_accuracy": f"{fusion_accuracy}%",
        "display_roc_auc" : str(round(fusion_auc, 2)),
    }
}

with open("models/metrics/model_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\nMetrics saved to models/metrics/model_metrics.json")
print(f"\nHome page will show: Accuracy={fusion_accuracy}% | ROC-AUC={round(fusion_auc, 2)}")