#!/usr/bin/env python3
"""
Integrated script:
 - train_predict_models + preprocess_mappings 통합
 - 지정한 경제력/신용도 기준 매핑 규칙 적용 (gender, marital_status, education_level,
   employment_status, loan_purpose, grade_subgrade)
 - 전처리 결과 출력 (train/test head 및 mapped 컬럼 분포)
 - 이후 기존 파이프라인(피처 가중치, 모델 학습/평가/비교, 최종 예측 CSV 저장) 수행

Usage:
    python train_predict_models.py --train train.csv --test test.csv --out predictions.csv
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
from sklearn.model_selection import train_test_split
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

# Gaussian copula conditional (unchanged)
def multivariate_gaussian_conditional_predict(X_train, y_train, X_test):
    dfXy = pd.DataFrame(X_train.copy())
    dfXy = dfXy.reset_index(drop=True)
    dfXy["__y__"] = y_train.reset_index(drop=True)
    Z = dfXy.apply(gaussianize_series, axis=0)
    Z = pd.DataFrame(Z.values.T, columns=dfXy.columns)
    mu = Z.mean(axis=0).values
    Sigma = np.cov(Z.values.T, bias=False)
    p = X_train.shape[1]
    Sigma_xx = Sigma[:p, :p]
    Sigma_xy = Sigma[:p, p].reshape(p, 1)
    Sigma_yx = Sigma[p, :p].reshape(1, p)
    Sigma_yy = Sigma[p, p]
    eps = 1e-6
    Sigma_xx += np.eye(p) * eps
    try:
        inv_Sigma_xx = np.linalg.inv(Sigma_xx)
    except np.linalg.LinAlgError:
        inv_Sigma_xx = np.linalg.pinv(Sigma_xx)
    Zx_test = []
    for col in X_train.columns:
        train_col = X_train[col].reset_index(drop=True)
        test_col = X_test[col].reset_index(drop=True)
        combined = pd.concat([train_col, test_col], ignore_index=True)
        z_comb = gaussianize_series(combined)
        z_test = z_comb[len(train_col):]
        Zx_test.append(z_test)
    Zx_test = np.vstack(Zx_test).T
    mu_x = mu[:p]
    mu_y = mu[p]
    preds = []
    for i in range(Zx_test.shape[0]):
        xz = Zx_test[i]
        mu_cond = mu_y + Sigma_yx.dot(inv_Sigma_xx).dot((xz - mu_x))
        var_cond = Sigma_yy - Sigma_yx.dot(inv_Sigma_xx).dot(Sigma_xy)
        var_cond = np.maximum(var_cond, 1e-6)
        p1 = stats.norm.cdf(mu_cond / np.sqrt(var_cond))
        preds.append(float(p1))
    return np.array(preds)

def fit_arima_predict(y_train, X_train, X_test):
    if not HAS_STATS:
        print("statsmodels not available; skipping ARIMA model.")
        return None
    try:
        model = ARIMA(endog=y_train, exog=X_train, order=(1,0,0))
        res = model.fit()
        preds = res.predict(start=len(y_train), end=len(y_train)+len(X_test)-1, exog=X_test)
        preds = np.clip(preds, 0.0, 1.0)
        return preds
    except Exception as e:
        print("ARIMA fit failed:", e)
        return None

def build_keras_cnn(input_shape):
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv1D(filters=32, kernel_size=2, activation='relu'),
        layers.GlobalMaxPooling1D(),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['AUC'])
    return model

def build_keras_rnn(input_shape):
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(32),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['AUC'])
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
    # Ensure probs is numpy array and same length as ids
    probs = np.array(probs, dtype=float)
    probs = np.clip(probs, 0.0, 1.0)
    # round to 4 decimal places
    probs = np.round(probs, 4)
    out_df = pd.DataFrame({"id": ids, "loan_paid_back": probs})
    fname = f"{out_prefix}_{model_name}.csv"
    out_df.to_csv(fname, index=False)
    print(f"Saved test predictions for {model_name} -> {fname}")

def main(args):
    train_path = args.train
    test_path = args.test
    out_path = args.out

    # Validate arguments and give helpful message
    if not train_path or not test_path:
        print("Error: --train and --test must be provided.")
        print("Example:")
        print("  python train_predict_models.py --train path/to/train.csv --test path/to/test.csv --out predictions.csv")
        sys.exit(2)

    if not os.path.exists(train_path):
        print("Train file not found:", train_path)
        sys.exit(1)
    if not os.path.exists(test_path):
        print("Test file not found:", test_path)
        sys.exit(1)

    df_train_raw = pd.read_csv(train_path)
    df_test_raw = pd.read_csv(test_path)

    # target column
    target_col = "loan_paid_back"
    if target_col not in df_train_raw.columns:
        print("Target column loan_paid_back missing in train CSV.")
        sys.exit(1)

    # Drop rows with missing target
    df_train_raw = df_train_raw.dropna(subset=[target_col]).reset_index(drop=True)
    if df_train_raw.shape[0] == 0:
        print("ERROR: train 데이터에 유효한 'loan_paid_back' 값이 없습니다. 파일 및 컬럼명을 확인하세요.")
        sys.exit(1)

    # Concatenate for consistent mapping/encoding
    df_all = pd.concat([df_train_raw, df_test_raw], keys=["train","test"]).reset_index(level=0).rename(columns={"level_0":"__dataset__"})
    df_all_mapped = apply_mappings_to_dataframe(df_all)

    # For any remaining object columns (not mapped), fallback to LabelEncoder to convert to numeric
    skip_cols = {"__dataset__", target_col}
    for c in df_all_mapped.columns:
        if c in skip_cols:
            continue
        if df_all_mapped[c].dtype == object:
            # ensure we convert strings consistently (strip)
            df_all_mapped[c] = df_all_mapped[c].astype(str).str.strip()
            # if the column contains numeric strings, try to coerce to numeric first
            coerced = pd.to_numeric(df_all_mapped[c], errors="coerce")
            if coerced.notna().sum() >= (len(df_all_mapped) * 0.5):
                # if majority looks numeric, fill and use numeric values
                df_all_mapped[c] = coerced.fillna(df_all_mapped[c])
                try:
                    df_all_mapped[c] = pd.to_numeric(df_all_mapped[c])
                    continue
                except Exception:
                    pass
            # finally label-encode genuinely categorical text
            le = LabelEncoder()
            df_all_mapped[c] = le.fit_transform(df_all_mapped[c].astype(str))

    # Collapse possible one-hot groups (if exist) into ordinal representation for grouped cols
    for g in ["gender","marital_status","education_level","employment_status","loan_purpose"]:
        collapsed = collapse_onehot_to_ordinal(df_all_mapped, g)
        if collapsed is not None:
            # overwrite column with collapsed ordinal
            df_all_mapped[g] = collapsed

    # Separate back train/test
    # ensure __dataset__ is still string (in case)
    if df_all_mapped["__dataset__"].dtype != object:
        df_all_mapped["__dataset__"] = df_all_mapped["__dataset__"].astype(str)
    df_train2 = df_all_mapped[df_all_mapped["__dataset__"] == "train"].drop(columns=["__dataset__"]).reset_index(drop=True)
    df_test2 = df_all_mapped[df_all_mapped["__dataset__"] == "test"].drop(columns=["__dataset__"]).reset_index(drop=True)

    # Print preprocessing results
    print("\n=== Preprocessing 결과: train (상위 5 rows) ===")
    print(df_train2.head(5).to_string(index=False))
    print("\n=== Preprocessing 결과: test (상위 5 rows) ===")
    print(df_test2.head(5).to_string(index=False))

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

    # Compute Pearson correlation weights
    feature_weights = compute_feature_weights(X, y)
    print("\nComputed feature weights (Pearson-based, normalized):")
    for k,v in feature_weights.items():
        print(f"  {k}: {v:.4f}")

    # Apply weights to features
    Xw = weight_features(X, feature_weights)
    Xw_test = weight_features(X_test, feature_weights)

    # Scale features
    scaler = StandardScaler()
    Xw_scaled = scaler.fit_transform(Xw)
    Xw_test_scaled = scaler.transform(Xw_test)

    # Train/validation split
    stratify_arg = y if len(np.unique(y))>1 else None
    X_tr, X_val, y_tr, y_val = train_test_split(Xw_scaled, y.values, test_size=0.2, random_state=42, stratify=stratify_arg)

    results = {}


    test_ids = None
    if "id" in df_test2.columns:
        test_ids = df_test2["id"].values
    else:
        test_ids = np.arange(Xw_test_scaled.shape[0])

    try:
        lr = LogisticRegression(max_iter=1000)
        lr.fit(X_tr, y_tr)
        p_val = lr.predict_proba(X_val)[:,1]
        results['LogisticRegression'] = (p_val, lr)
        print("\nTrained LogisticRegression")

        try:
            probs_test = lr.predict_proba(Xw_test_scaled)[:,1]
            save_test_predictions("LogisticRegression", test_ids, probs_test)
        except Exception as e:
            print("Failed saving LogisticRegression test preds:", e)
    except Exception as e:
        print("LogisticRegression failed:", e)

    try:
        gnb = GaussianNB()
        gnb.fit(X_tr, y_tr)
        p_val = gnb.predict_proba(X_val)[:,1]
        results['GaussianNB'] = (p_val, gnb)
        print("Trained GaussianNB")
        try:
            probs_test = gnb.predict_proba(Xw_test_scaled)[:,1]
            save_test_predictions("GaussianNB", test_ids, probs_test)
        except Exception as e:
            print("Failed saving GaussianNB test preds:", e)
    except Exception as e:
        print("GaussianNB failed:", e)

    try:
        X_tmp_tr, X_tmp_val, y_tmp_tr, y_tmp_val = train_test_split(Xw, y.values, test_size=0.2, random_state=42, stratify=stratify_arg)
        p_val = multivariate_gaussian_conditional_predict(pd.DataFrame(X_tmp_tr, columns=feature_cols), pd.Series(y_tmp_tr), pd.DataFrame(X_tmp_val, columns=feature_cols))
        results['GaussianCopulaConditional'] = (p_val, None)
        print("Computed Multivariate Gaussian conditional model predictions")
        try:
            preds_test = multivariate_gaussian_conditional_predict(pd.DataFrame(Xw, columns=feature_cols), pd.Series(y.reset_index(drop=True)), pd.DataFrame(Xw_test, columns=feature_cols))
            save_test_predictions("GaussianCopulaConditional", test_ids, preds_test)
        except Exception as e:
            print("Failed saving GaussianCopulaConditional test preds:", e)
    except Exception as e:
        print("Gaussian copula conditional model failed:", e)

    try:
        # Use a train/val split for validation earlier, but for test preds attempt full-fit if statsmodels available
        X_arima = Xw.reset_index(drop=True)
        X_ar_tr, X_ar_val, y_ar_tr, y_ar_val = train_test_split(X_arima, y.values, test_size=0.2, random_state=42, stratify=stratify_arg)
        p_val = fit_arima_predict(y_ar_tr, X_ar_tr, X_ar_val)
        if p_val is not None:
            results['ARIMA_exog'] = (p_val, None)
            print("ARIMA exog completed")

            if HAS_STATS:
                try:
                    preds_test = fit_arima_predict(y.values, Xw.reset_index(drop=True), pd.DataFrame(Xw_test, columns=feature_cols))
                    if preds_test is not None:
                        save_test_predictions("ARIMA_exog", test_ids, preds_test)
                except Exception as e:
                    print("Failed saving ARIMA_exog test preds:", e)
        else:
            print("ARIMA returned no predictions for validation.")
    except Exception as e:
        print("ARIMA modeling skipped/failed:", e)

    if HAS_TF:
        try:
            n_feats = Xw_scaled.shape[1]
            X_keras = Xw_scaled.reshape((-1, n_feats, 1))
            X_tr_k, X_val_k, y_tr_k, y_val_k = train_test_split(X_keras, y.values, test_size=0.2, random_state=42, stratify=stratify_arg)

            cnn = build_keras_cnn(input_shape=(n_feats,1))
            cnn.fit(X_tr_k, y_tr_k, epochs=30, batch_size=16, validation_data=(X_val_k, y_val_k), verbose=0)
            p_val = cnn.predict(X_val_k).ravel()
            results['Keras_CNN'] = (p_val, cnn)
            print("Trained Keras CNN")
            try:
                preds_test = cnn.predict(Xw_test_scaled.reshape((-1, n_feats, 1))).ravel()
                save_test_predictions("Keras_CNN", test_ids, preds_test)
            except Exception as e:
                print("Failed saving Keras_CNN test preds:", e)

            rnn = build_keras_rnn(input_shape=(n_feats,1))
            rnn.fit(X_tr_k, y_tr_k, epochs=30, batch_size=16, validation_data=(X_val_k, y_val_k), verbose=0)
            p_val = rnn.predict(X_val_k).ravel()
            results['Keras_RNN'] = (p_val, rnn)
            print("Trained Keras RNN")
            try:
                preds_test = rnn.predict(Xw_test_scaled.reshape((-1, n_feats, 1))).ravel()
                save_test_predictions("Keras_RNN", test_ids, preds_test)
            except Exception as e:
                print("Failed saving Keras_RNN test preds:", e)
        except Exception as e:
            print("Keras models failed:", e)
    else:
        print("\nTensorFlow/Keras not available, skipping CNN/RNN.")

    X_full = Xw_scaled
    y_full = y.values
    _, X_val_idx = train_test_split(np.arange(len(y_full)), test_size=0.2, random_state=42, stratify=stratify_arg)
    X_val_final = X_full[X_val_idx]
    y_val_final = y_full[X_val_idx]

    eval_results = {}
    for name, (p_val, model_obj) in results.items():
        try:
            if p_val is not None and len(p_val) == len(y_val_final):
                probs = p_val
            else:
                if hasattr(model_obj, "predict_proba"):
                    probs = model_obj.predict_proba(X_val_final)[:,1]
                elif HAS_TF and isinstance(model_obj, keras.Model):
                    probs = model_obj.predict(X_val_final.reshape((-1, X_val_final.shape[1], 1))).ravel()
                else:
                    probs = np.clip(p_val[:len(y_val_final)], 0.0, 1.0) if p_val is not None else np.zeros(len(y_val_final))
            auc = roc_auc_score(y_val_final, probs) if len(np.unique(y_val_final))>1 else float('nan')
            acc = accuracy_score(y_val_final, (probs>=0.5).astype(int))
            ll = log_loss(y_val_final, probs, labels=[0,1]) if (probs.min()>=0 and probs.max()<=1) else float('nan')
            brier = brier_score_loss(y_val_final, probs)
            eval_results[name] = {"auc":auc, "accuracy":acc, "logloss":ll, "brier":brier, "probs":probs, "model":model_obj}
            print(f"\nEval {name}: AUC={auc:.4f}, Acc={acc:.4f}, LogLoss={ll:.4f}, Brier={brier:.4f}")
        except Exception as e:
            print(f"Evaluation failed for {name}:", e)

    best_name = None
    best_auc = -np.inf
    for name, statsd in eval_results.items():
        auc = statsd.get("auc", float('nan'))
        if np.isnan(auc):
            continue
        if auc > best_auc:
            best_auc = auc
            best_name = name
    if best_name is None:
        best_brier = float('inf')
        for name, statsd in eval_results.items():
            b = statsd.get("brier", float('inf'))
            if b < best_brier:
                best_brier = b
                best_name = name

    print("\nBest model selected:", best_name)

    final_probs = None
    if best_name is None and 'LogisticRegression' in results:
        best_name = 'LogisticRegression'

    if best_name in results:
        _, best_model = results[best_name]
        try:
            if hasattr(best_model, "fit"):
                best_model.fit(Xw_scaled, y_full)
                if hasattr(best_model, "predict_proba"):
                    final_probs = best_model.predict_proba(Xw_test_scaled)[:,1]
                else:
                    if HAS_TF and isinstance(best_model, keras.Model):
                        final_probs = best_model.predict(Xw_test_scaled.reshape((-1, Xw_test_scaled.shape[1], 1))).ravel()
                    else:
                        final_probs = None
            else:
                if best_name == 'GaussianCopulaConditional':
                    final_probs = multivariate_gaussian_conditional_predict(pd.DataFrame(Xw, columns=feature_cols), y.reset_index(drop=True), pd.DataFrame(Xw_test, columns=feature_cols))
                elif best_name == 'ARIMA_exog':
                    p = fit_arima_predict(y.values, Xw.reset_index(drop=True), pd.DataFrame(Xw_test, columns=feature_cols))
                    final_probs = p
        except Exception as e:
            print("Retrain/predict with best model failed:", e)
            final_probs = None

    if final_probs is None:
        fallback_order = ['LogisticRegression','GaussianNB','GaussianCopulaConditional']
        for f in fallback_order:
            if f in results:
                model_obj = results[f][1]
                try:
                    if hasattr(model_obj, "fit"):
                        model_obj.fit(Xw_scaled, y_full)
                        final_probs = model_obj.predict_proba(Xw_test_scaled)[:,1]
                        best_name = f
                        break
                    elif f == 'GaussianCopulaConditional':
                        final_probs = multivariate_gaussian_conditional_predict(pd.DataFrame(Xw, columns=feature_cols), y.reset_index(drop=True), pd.DataFrame(Xw_test, columns=feature_cols))
                        best_name = f
                        break
                except Exception:
                    continue

    if final_probs is None:
        final_probs = np.full(Xw_test_scaled.shape[0], y.mean())
        print("Using constant mean predictor as final fallback.")

    out_df = df_test2.copy()
    out_df['pred_prob_loan_paid_back'] = np.round(np.clip(final_probs, 0.0, 1.0), 4)
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved final predictions to {out_path} using model {best_name}")

    try:
        save_test_predictions(f"FINAL_{best_name}", test_ids, final_probs, out_prefix="predictions")
    except Exception:
        pass

    # Save scaler and best model
    try:
        joblib.dump(scaler, "scaler.joblib")
        if best_name and best_name in results and results[best_name][1] is not None:
            joblib.dump(results[best_name][1], f"best_model_{best_name}.joblib")
            print(f"Saved best model to best_model_{best_name}.joblib and scaler.joblib")
    except Exception:
        pass

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train multiple models to predict loan_paid_back and output probabilities.")
    parser.add_argument("--train", required=False, default=r"C:\Users\wngks\ideaprojects\kaggle\data\train.csv", help="Path to training CSV")
    parser.add_argument("--test", required=False, default=r"C:\Users\wngks\ideaprojects\kaggle\data\test.csv", help="Path to test CSV (same schema, without target)")
    parser.add_argument("--out", required=False, default="final_predictions.csv", help="Output CSV with probabilities")
    args = parser.parse_args()
    main(args)