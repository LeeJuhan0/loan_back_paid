#!/usr/bin/env python3
"""
Integrated script:
 - train_predict_models + preprocess_mappings 통합
 - 지정한 경제력/신용도 기준 매핑 규칙 적용 (gender, marital_status, education_level,
   employment_status, loan_purpose, grade_subgrade)
 - 전처리 결과 출력 (train/test head 및 mapped 컬럼 분포)
 - 이후 모델: Transformer 및 MLP 사용, 5-fold 교차검증, 각 모델별 test 예측 CSV 저장
 - tanh 활성화와 마지막 sigmoid 출력층 사용

Usage:
    python train_predict_models.py --train train.csv --test test.csv --out final_predictions.csv
"""
import argparse
import os
import sys
import warnings
warnings.filterwarnings("ignore")

# Suppress TensorFlow info logs early (set before any TF import)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # errors + warnings only
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")  # optional: avoid oneDNN informational message

import re
from typing import Dict
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
import joblib

# Optional imports
try:
    import statsmodels.api as sm
    from statsmodels.tsa.arima.model import ARIMA
    HAS_STATS = True
except Exception:
    HAS_STATS = False

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    HAS_TF = True
except Exception:
    HAS_TF = False

# ------------------ Preprocessing mapping functions ------------------

def normalize_str(s):
    if pd.isna(s):
        return ""
    s = str(s).strip()
    s = s.replace("'", "").replace("’", "")
    return s.lower()

def map_gender(val: str) -> int:
    s = normalize_str(val)
    if s in ("female", "f"):
        return 0
    if s in ("male", "m"):
        return 1
    # other / unknown
    return 2

def map_marital(val: str) -> int:
    s = normalize_str(val)
    if s in ("single", "never married"):
        return 0
    if s in ("divorced", "separated"):
        return 1
    if s in ("married", "in a relationship", "partnered"):
        return 2
    if s in ("widowed",):
        return 1
    return 0

def map_education(val: str) -> int:
    s = normalize_str(val)
    if "high" in s:
        return 0
    if "bachelor" in s:
        return 1
    if "master" in s:
        return 2
    if "phd" in s or "doctor" in s:
        return 3
    if "other" in s:
        return 1
    if "student" in s:
        return 0
    if s == "":
        return 0
    return 1

def map_employment(val: str) -> int:
    s = normalize_str(val)
    # unemployed : 0, retired : 1, self_employment : 2, employed : 3
    if "unemploy" in s:
        return 0
    if "retired" in s:
        return 1
    if "student" in s:
        return 1
    if "self" in s or "self-employed" in s or "selfemployed" in s or "self employed" in s:
        return 2
    if "employ" in s or s in ("employed", "employee"):
        return 3
    return 1

def map_loan_purpose(val: str) -> int:
    s = normalize_str(val)
    # vacation:0, car:1, medical:1, education:2, other:2, business:4, debt consolidation:3, home:3
    if "vacation" in s or "vacay" in s:
        return 0
    if "car" in s or "vehicle" in s:
        return 1
    if "medical" in s or "health" in s:
        return 1
    if "education" in s or "school" in s or "student" in s:
        return 2
    if s == "" or s == "other":
        return 2
    if "business" in s or "startup" in s or "commercial" in s:
        return 4
    if "debt" in s or "consolidation" in s:
        return 3
    if "home" in s or "house" in s:
        return 3
    return 2

def map_grade_subgrade(val: str, letter_order_override: Dict[str,int]=None) -> int:
    s = normalize_str(val).replace(" ", "")
    if s == "":
        return 0
    m = re.match(r"^([a-zA-Z]+)(\d+)$", s)
    if not m:
        letters = re.findall(r"[a-zA-Z]+", s)
        numbers = re.findall(r"\d+", s)
        letter = letters[0] if letters else ""
        num = int(numbers[0]) if numbers else 1
    else:
        letter, num = m.group(1), int(m.group(2))
    letter = letter.lower()
    if letter_order_override:
        letter_score = letter_order_override.get(letter, 0)
    else:
        standard_letters = ["a", "b", "c", "d", "e", "f"]
        if letter in standard_letters:
            idx = standard_letters.index(letter)
            letter_score = (len(standard_letters) - 1) - idx
        else:
            alpha_idx = ord(letter[0]) - ord('a') if letter else 0
            alpha_idx = max(0, min(25, alpha_idx))
            letter_score = 25 - alpha_idx
    num_clamped = max(0, min(9, int(num)))
    score = int(letter_score) * 10 + int(num_clamped)
    return score

# ------------------ Other utilities (from original) ------------------

def collapse_onehot_to_ordinal(df, prefix):
    cols = [c for c in df.columns if c.startswith(prefix + "_")]
    if len(cols) == 0:
        if prefix in df.columns:
            return df[prefix].astype(float)
        else:
            return None
    arr = df[cols].fillna(0).values
    ordinal = np.ones(arr.shape[0], dtype=float)
    for i in range(arr.shape[0]):
        row = arr[i]
        ones = np.where(row != 0)[0]
        if len(ones) == 0:
            ordinal[i] = 1.0
        else:
            ordinal[i] = 1.0 + (ones[0] + 1)
    return ordinal

def gaussianize_series(s):
    if s.nunique() <= 1:
        return np.zeros(len(s))
    ranks = stats.rankdata(s, method="average")
    uniform = (ranks - 0.5) / len(s)
    uniform = np.clip(uniform, 1e-6, 1 - 1e-6)
    normal_scores = stats.norm.ppf(uniform)
    return normal_scores

def compute_feature_weights(X, y):
    weights = {}
    for col in X.columns:
        try:
            corr = pd.Series(X[col]).corr(pd.Series(y))
            if pd.isna(corr):
                corr = 0.0
        except Exception:
            corr = 0.0
        weights[col] = abs(float(corr))
    total = sum(weights.values())
    if total == 0:
        for k in weights:
            weights[k] = 1.0 / len(weights)
    else:
        for k in weights:
            weights[k] = weights[k] / total
    return weights

def weight_features(X, weights):
    Xw = X.copy().astype(float)
    for c in Xw.columns:
        Xw[c] = Xw[c].astype(float) * weights.get(c, 0.0)
    return Xw

# ------------------ Deep model builders (MLP & Transformer) ------------------

if HAS_TF:
    def build_mlp_model(n_feats):
        inp = layers.Input(shape=(n_feats,))
        x = layers.Dense(128, activation='tanh')(inp)
        x = layers.Dense(64, activation='tanh')(x)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(32, activation='tanh')(x)
        out = layers.Dense(1, activation='sigmoid')(x)
        model = keras.Model(inp, out)
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=[keras.metrics.AUC(name='auc')])
        return model

    class PositionalEmbedding(layers.Layer):
        def __init__(self, seq_len, d_model, **kwargs):
            super().__init__(**kwargs)
            self.seq_len = int(seq_len)
            self.d_model = int(d_model)
            self.pos_emb = None

        def build(self, input_shape):
        # add_weight 호출 시 name과 shape을 키워드 인자로 명시해서 TF 버전 차이 문제 회피
            self.pos_emb = self.add_weight(
                name="pos_emb",
                shape=(self.seq_len, self.d_model),
                initializer=keras.initializers.RandomNormal(stddev=0.01),
                trainable=True,
                dtype=self.dtype
            )
            super().build(input_shape)

        def call(self, x):
        # x: (batch, seq_len, d_model)이어야 함. pos_emb: (seq_len, d_model) -> 브로드캐스트 가능
            return x + self.pos_emb

    def build_transformer_model(n_feats, d_model=64, num_heads=4, ff_dim=128, dropout=0.1):
        """
        n_feats: 입력 feature 수 (sequence length for feature-as-tokens approach)
        d_model: embedding dimension (will be used as projection dimension)
        num_heads: multi-head attention heads (ensure key_dim >= 1)
        ff_dim: feed-forward hidden dim inside transformer block
        """
    # 안전장치: num_heads가 너무 크거나 d_model이 num_heads로 나누어지지 않으면 key_dim을 at least 1로 설정
        if num_heads < 1:
            num_heads = 1
        key_dim = max(1, d_model // num_heads)

        inp = layers.Input(shape=(n_feats,), name="transformer_input")
    # reshape to sequence of tokens (one token per original feature)
        x = layers.Reshape((n_feats, 1))(inp)  # (batch, seq_len, 1)
    # project to d_model
        x = layers.Dense(d_model, name="proj_dense")(x)  # (batch, seq_len, d_model)
        x = PositionalEmbedding(n_feats, d_model, name="pos_emb_layer")(x)

    # Transformer block (single block; can be stacked)
        attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim, dropout=dropout, name="multihead_attn")(x, x)
        x = layers.Add(name="attn_add")([x, attn])
        x = layers.LayerNormalization(epsilon=1e-6, name="attn_ln")(x)

    # Feed-forward
        ff = layers.Dense(ff_dim, activation='tanh', name="ff_dense1")(x)
        ff = layers.Dropout(dropout, name="ff_dropout")(ff)
        ff = layers.Dense(d_model, name="ff_dense2")(ff)
        x = layers.Add(name="ff_add")([x, ff])
        x = layers.LayerNormalization(epsilon=1e-6, name="ff_ln")(x)

    # Pool and output
        x = layers.GlobalAveragePooling1D(name="global_avg_pool")(x)
        x = layers.Dense(64, activation='tanh', name="proj_tanh")(x)
        out = layers.Dense(1, activation='sigmoid', name="out_sigmoid")(x)

        model = keras.Model(inputs=inp, outputs=out, name="simple_transformer")
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=[keras.metrics.AUC(name='auc')])
        return model

# ------------------ Main pipeline ------------------

MAPPING_COLS = ["gender", "marital_status", "education_level", "employment_status", "loan_purpose", "grade_subgrade"]

def apply_mappings_to_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Apply mappings if columns exist; replace original columns with mapped numeric versions
    if "gender" in df.columns:
        df["gender"] = df["gender"].map(map_gender).astype(int)
    if "marital_status" in df.columns:
        df["marital_status"] = df["marital_status"].map(map_marital).astype(int)
    if "education_level" in df.columns:
        df["education_level"] = df["education_level"].map(map_education).astype(int)
    if "employment_status" in df.columns:
        df["employment_status"] = df["employment_status"].map(map_employment).astype(int)
    if "loan_purpose" in df.columns:
        df["loan_purpose"] = df["loan_purpose"].map(map_loan_purpose).astype(int)
    if "grade_subgrade" in df.columns:
        df["grade_subgrade"] = df["grade_subgrade"].map(map_grade_subgrade).astype(int)
    return df

def save_test_predictions(model_name: str, ids, probs, out_prefix="predictions"):
    probs = np.array(probs, dtype=float)
    probs = np.clip(probs, 0.0, 1.0)
    probs = np.round(probs, 4)
    out_df = pd.DataFrame({"id": ids, "loan_paid_back": probs})
    fname = f"{out_prefix}_{model_name}.csv"
    out_df.to_csv(fname, index=False)
    print(f"Saved test predictions for {model_name} -> {fname}")

def main(args):
    train_path = args.train
    test_path = args.test
    out_path = args.out

    # Validate arguments
    if not train_path or not test_path:
        print("Error: --train and --test must be provided.")
        sys.exit(2)
    if not os.path.exists(train_path):
        print("Train file not found:", train_path); sys.exit(1)
    if not os.path.exists(test_path):
        print("Test file not found:", test_path); sys.exit(1)

    df_train_raw = pd.read_csv(train_path)
    df_test_raw = pd.read_csv(test_path)

    target_col = "loan_paid_back"
    if target_col not in df_train_raw.columns:
        print("Target column loan_paid_back missing in train CSV."); sys.exit(1)

    # Drop missing target rows
    df_train_raw = df_train_raw.dropna(subset=[target_col]).reset_index(drop=True)
    if df_train_raw.shape[0] == 0:
        print("ERROR: No valid training rows after dropna on target."); sys.exit(1)

    # concat for consistent mapping/encoding
    df_all = pd.concat([df_train_raw, df_test_raw], keys=["train", "test"]).reset_index(level=0).rename(columns={"level_0": "__dataset__"})
    df_all_mapped = apply_mappings_to_dataframe(df_all)

    # Encode remaining object cols but skip __dataset__ and target
    skip_cols = {"__dataset__", target_col}
    for c in df_all_mapped.columns:
        if c in skip_cols:
            continue
        if df_all_mapped[c].dtype == object:
            df_all_mapped[c] = df_all_mapped[c].astype(str).str.strip()
            coerced = pd.to_numeric(df_all_mapped[c], errors="coerce")
            if coerced.notna().sum() >= (len(df_all_mapped) * 0.5):
                df_all_mapped[c] = coerced.fillna(df_all_mapped[c])
                try:
                    df_all_mapped[c] = pd.to_numeric(df_all_mapped[c])
                    continue
                except Exception:
                    pass
            le = LabelEncoder()
            df_all_mapped[c] = le.fit_transform(df_all_mapped[c].astype(str))

    # Collapse one-hot groups if present
    for g in ["gender", "marital_status", "education_level", "employment_status", "loan_purpose"]:
        collapsed = collapse_onehot_to_ordinal(df_all_mapped, g)
        if collapsed is not None:
            df_all_mapped[g] = collapsed

    # Ensure __dataset__ is string then split back
    if df_all_mapped["__dataset__"].dtype != object:
        df_all_mapped["__dataset__"] = df_all_mapped["__dataset__"].astype(str)
    df_train2 = df_all_mapped[df_all_mapped["__dataset__"] == "train"].drop(columns=["__dataset__"]).reset_index(drop=True)
    df_test2 = df_all_mapped[df_all_mapped["__dataset__"] == "test"].drop(columns=["__dataset__"]).reset_index(drop=True)

    # Print small previews
    print("\n=== Preprocessing 결과: train (상위 5 rows) ===")
    print(df_train2.head(5).to_string(index=False))
    print("\n=== Preprocessing 결과: test (상위 5 rows) ===")
    print(df_test2.head(5).to_string(index=False))

    # Mapped column distributions
    print("\n=== Mapped 컬럼 분포 (train) ===")
    for c in MAPPING_COLS:
        if c in df_train2.columns:
            print(f"\n-- {c} value counts --")
            print(df_train2[c].value_counts().sort_index().to_string())

    # Prepare features and target
    feature_cols = [c for c in df_train2.columns if c != target_col]
    X = df_train2[feature_cols].copy()
    y = df_train2[target_col].astype(float).copy()
    X_test = df_test2[feature_cols].copy()

    # Fill missing numeric with median
    X = X.fillna(X.median())
    X_test = X_test.fillna(X.median())

    # Compute feature weights (using full train set)
    feature_weights = compute_feature_weights(X, y)
    print("\nComputed feature weights (Pearson-based, normalized):")
    for k, v in feature_weights.items():
        print(f"  {k}: {v:.4f}")

    # Apply weights
    Xw = weight_features(X, feature_weights)
    Xw_test = weight_features(X_test, feature_weights)

    # We'll perform 5-fold CV for MLP and Transformer. For each fold:
    #  - fit StandardScaler on fold-train, transform fold-train/fold-val and test
    #  - train Keras model and store val metrics and test predictions (averaged over folds)
    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42) if len(np.unique(y)) > 1 else KFold(n_splits=n_splits, shuffle=True, random_state=42)

    # Prepare storage for models' CV results & test preds
    models_to_run = []
    if HAS_TF:
        models_to_run = ["MLP", "Transformer"]
    else:
        print("TensorFlow not available: cannot run MLP/Transformer. Exiting.")
        sys.exit(1)

    test_ids = df_test2["id"].values if "id" in df_test2.columns else np.arange(Xw_test.shape[0])

    cv_results = {m: {"val_auc": [], "val_acc": [], "val_logloss": [], "val_brier": [], "test_preds": []} for m in models_to_run}

    Xw_arr = Xw.values
    Xw_test_arr = Xw_test.values
    y_arr = y.values
    n_feats = Xw_arr.shape[1]

    # training hyperparams
    epochs = 20
    batch_size = 256
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(Xw_arr, y_arr)):
        print(f"\n--- Fold {fold_idx+1}/{n_splits} ---")
        X_tr_fold = Xw_arr[train_idx]
        X_val_fold = Xw_arr[val_idx]
        y_tr_fold = y_arr[train_idx]
        y_val_fold = y_arr[val_idx]

        # scaler fit on fold train
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr_fold)
        X_val_s = scaler.transform(X_val_fold)
        X_test_s = scaler.transform(Xw_test_arr)

        # MLP
        if "MLP" in models_to_run:
            try:
                mlp = build_mlp_model(n_feats)
                cb = [keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)]
                mlp.fit(X_tr_s, y_tr_fold, validation_data=(X_val_s, y_val_fold), epochs=epochs, batch_size=batch_size, callbacks=cb, verbose=0)
                val_probs = mlp.predict(X_val_s).ravel()
                test_probs = mlp.predict(X_test_s).ravel()
                # metrics
                auc = roc_auc_score(y_val_fold, val_probs) if len(np.unique(y_val_fold)) > 1 else float('nan')
                acc = accuracy_score(y_val_fold, (val_probs >= 0.5).astype(int))
                ll = log_loss(y_val_fold, val_probs, labels=[0,1]) if (val_probs.min() >= 0 and val_probs.max() <= 1) else float('nan')
                brier = brier_score_loss(y_val_fold, val_probs)
                cv_results["MLP"]["val_auc"].append(auc)
                cv_results["MLP"]["val_acc"].append(acc)
                cv_results["MLP"]["val_logloss"].append(ll)
                cv_results["MLP"]["val_brier"].append(brier)
                cv_results["MLP"]["test_preds"].append(test_probs)
                print(f"MLP fold {fold_idx+1}: AUC={auc:.4f}, Acc={acc:.4f}, LogLoss={ll:.4f}, Brier={brier:.4f}")
            except Exception as e:
                print("MLP fold failed:", e)

        # Transformer
        if "Transformer" in models_to_run:
            try:
                transformer = build_transformer_model(n_feats, d_model=64, num_heads=4, ff_dim=128, dropout=0.1)
                cb = [keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)]
                transformer.fit(X_tr_s, y_tr_fold, validation_data=(X_val_s, y_val_fold), epochs=epochs, batch_size=batch_size, callbacks=cb, verbose=0)
                val_probs = transformer.predict(X_val_s).ravel()
                test_probs = transformer.predict(X_test_s).ravel()
                auc = roc_auc_score(y_val_fold, val_probs) if len(np.unique(y_val_fold)) > 1 else float('nan')
                acc = accuracy_score(y_val_fold, (val_probs >= 0.5).astype(int))
                ll = log_loss(y_val_fold, val_probs, labels=[0,1]) if (val_probs.min() >= 0 and val_probs.max() <= 1) else float('nan')
                brier = brier_score_loss(y_val_fold, val_probs)
                cv_results["Transformer"]["val_auc"].append(auc)
                cv_results["Transformer"]["val_acc"].append(acc)
                cv_results["Transformer"]["val_logloss"].append(ll)
                cv_results["Transformer"]["val_brier"].append(brier)
                cv_results["Transformer"]["test_preds"].append(test_probs)
                print(f"Transformer fold {fold_idx+1}: AUC={auc:.4f}, Acc={acc:.4f}, LogLoss={ll:.4f}, Brier={brier:.4f}")
            except Exception as e:
                print("Transformer fold failed:", e)

    # After CV: aggregate and save test preds (average over folds)
    aggregated_test_preds = {}
    for m in models_to_run:
        preds_list = cv_results[m]["test_preds"]
        if len(preds_list) == 0:
            print(f"No predictions for model {m}; skipping save.")
            continue
        # Stack and mean across folds
        preds_stack = np.vstack(preds_list)  # shape (n_folds, n_test)
        preds_mean = preds_stack.mean(axis=0)
        aggregated_test_preds[m] = preds_mean
        save_test_predictions(m, test_ids, preds_mean)

        # Print CV summary
        aucs = [a for a in cv_results[m]["val_auc"] if not np.isnan(a)]
        mean_auc = np.mean(aucs) if len(aucs) > 0 else float('nan')
        mean_acc = np.mean(cv_results[m]["val_acc"]) if len(cv_results[m]["val_acc"])>0 else float('nan')
        mean_ll = np.mean(cv_results[m]["val_logloss"]) if len(cv_results[m]["val_logloss"])>0 else float('nan')
        mean_brier = np.mean(cv_results[m]["val_brier"]) if len(cv_results[m]["val_brier"])>0 else float('nan')
        print(f"\nModel {m} CV summary (mean over folds): AUC={mean_auc:.4f}, Acc={mean_acc:.4f}, LogLoss={mean_ll:.4f}, Brier={mean_brier:.4f}")

    # Choose best model by mean AUC (fallback to brier)
    best_name = None
    best_auc = -np.inf
    for m in aggregated_test_preds.keys():
        aucs = [a for a in cv_results[m]["val_auc"] if not np.isnan(a)]
        mean_auc = np.mean(aucs) if len(aucs) > 0 else float('nan')
        if not np.isnan(mean_auc) and mean_auc > best_auc:
            best_auc = mean_auc
            best_name = m
    if best_name is None:
        # fallback on brier
        best_brier = float('inf')
        for m in aggregated_test_preds.keys():
            mean_b = np.mean(cv_results[m]["val_brier"]) if len(cv_results[m]["val_brier"])>0 else float('inf')
            if mean_b < best_brier:
                best_brier = mean_b
                best_name = m

    print("\nBest model selected based on CV:", best_name)

    # Save final predictions CSV (use best model aggregated preds)
    if best_name and best_name in aggregated_test_preds:
        final_probs = aggregated_test_preds[best_name]
    else:
        # fallback to mean
        final_probs = np.full(Xw_test_arr.shape[0], y.mean())
    out_df = df_test2.copy()
    out_df['pred_prob_loan_paid_back'] = np.round(np.clip(final_probs, 0.0, 1.0), 4)
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved final predictions to {out_path} using model {best_name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Transformer & MLP with 5-fold CV to predict loan_paid_back and output probabilities.")
    parser.add_argument("--train", required=False, default=r"C:\Users\wngks\ideaprojects\kaggle\data\train.csv", help="Path to training CSV")
    parser.add_argument("--test", required=False, default=r"C:\Users\wngks\ideaprojects\kaggle\data\test.csv", help="Path to test CSV (same schema, without target)")
    parser.add_argument("--out", required=False, default="final_predictions.csv", help="Output CSV with probabilities")
    args = parser.parse_args()
    main(args)