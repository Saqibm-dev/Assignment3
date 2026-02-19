# ==============================================================
# ROUND-1 RESEARCH ASSIGNMENT — CODING IMPLEMENTATION
# Existing Algorithms vs Proposed Algorithm Comparison
#
# Libraries:
# Python
# Scikit-learn
# TensorFlow (Deep Learning Model)
#
# Dataset:
# Balanced Dataset  -> Breast Cancer Dataset (Sklearn)
# Unbalanced Dataset -> Credit Card Fraud Dataset (Synthetic)
#
# Proposed Algorithm:
# Adaptive Hybrid Neural Ensemble (AHNE)
#
# ==============================================================

# ==============================================================
# ROUND-1 RESEARCH ASSIGNMENT — CODING IMPLEMENTATION
# Existing Algorithms vs Proposed Algorithm Comparison
#
# Libraries:
# Python
# Scikit-learn
# TensorFlow (Deep Learning Model)
#
# Dataset:
# Balanced Dataset  -> Breast Cancer Dataset (Sklearn)
# Unbalanced Dataset -> Credit Card Fraud Dataset (Synthetic)
#
# Proposed Algorithm:
# Adaptive Hybrid Neural Ensemble (AHNE)
#
# ==============================================================

# ===========================
# 1. IMPORT LIBRARIES
# ===========================

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

import tracemalloc


# ===========================
# 2. DATASET SELECTION
# ===========================

# ---------- Balanced Dataset ----------
balanced = load_breast_cancer()

X_bal = pd.DataFrame(balanced.data, columns=balanced.feature_names)
y_bal = pd.Series(balanced.target)


# ---------- Unbalanced Dataset ----------
X_unbal, y_unbal = make_classification(
    n_samples=5000,
    n_features=20,
    weights=[0.95, 0.05],   # Highly imbalanced
    random_state=42
)

X_unbal = pd.DataFrame(X_unbal)
y_unbal = pd.Series(y_unbal)


# ===========================
# 3. PREPROCESSING
# ===========================

def preprocess(X):

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    return X_scaled


X_bal = preprocess(X_bal)
X_unbal = preprocess(X_unbal)


# ===========================
# 4. TRAIN TEST SPLIT
# ===========================

def split(X,y):

    return train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

Xb_train,Xb_test,yb_train,yb_test = split(X_bal,y_bal)

Xu_train,Xu_test,yu_train,yu_test = split(X_unbal,y_unbal)


# ===========================
# 5. EXISTING MODELS
# ===========================

models = {

    "Logistic Regression":
        LogisticRegression(max_iter=500),

    "Random Forest":
        RandomForestClassifier(n_estimators=150)
}


# ===========================
# 6. PROPOSED ALGORITHM
# Adaptive Hybrid Neural Ensemble (AHNE)
# ===========================

def proposed_model(input_dim):

    model = Sequential([

        Dense(128,activation='relu',input_shape=(input_dim,)),
        Dropout(0.3),

        Dense(64,activation='relu'),
        Dropout(0.2),

        Dense(32,activation='relu'),

        Dense(1,activation='sigmoid')

    ])

    model.compile(

        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']

    )

    return model


# ===========================
# 7. METRICS FUNCTION
# ===========================

def evaluate_model(name,model,X_train,X_test,y_train,y_test):

    tracemalloc.start()

    start = time.time()

    model.fit(X_train,y_train)

    train_time = time.time() - start

    memory = tracemalloc.get_traced_memory()[1] / 10**6

    tracemalloc.stop()

    preds = model.predict(X_test)

    if len(np.unique(preds))>2:
        preds = np.round(preds)

    accuracy = accuracy_score(y_test,preds)

    precision = precision_score(y_test,preds)

    recall = recall_score(y_test,preds)

    f1 = f1_score(y_test,preds)

    cv = StratifiedKFold(n_splits=5)

    cv_score = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring='accuracy'
    ).mean()

    return {

        "Model":name,
        "Accuracy":accuracy,
        "Precision":precision,
        "Recall":recall,
        "F1":f1,
        "CV Score":cv_score,
        "Execution Time":train_time,
        "Memory MB":memory,
        "Predictions":preds

    }


# ===========================
# 8. RUN EXISTING MODELS
# ===========================

results = []

print("\nTraining Existing Algorithms...")

for name,model in models.items():

    res = evaluate_model(

        name,
        model,
        Xb_train,
        Xb_test,
        yb_train,
        yb_test

    )

    results.append(res)


# ===========================
# 9. TRAIN PROPOSED DL MODEL
# ===========================

print("\nTraining Proposed Algorithm (AHNE)...")

dl_model = proposed_model(Xb_train.shape[1])

early = EarlyStopping(

    monitor='val_loss',
    patience=5,
    restore_best_weights=True

)

start = time.time()

history = dl_model.fit(

    Xb_train,
    yb_train,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early],
    verbose=0

)

exec_time = time.time() - start


pred_prob = dl_model.predict(Xb_test)

preds = (pred_prob > 0.5).astype(int)


results.append({

"Model":"AHNE (Proposed)",

"Accuracy":accuracy_score(yb_test,preds),

"Precision":precision_score(yb_test,preds),

"Recall":recall_score(yb_test,preds),

"F1":f1_score(yb_test,preds),

"CV Score":"DL Model",

"Execution Time":exec_time,

"Memory MB":"N/A",

"Predictions":preds

})


# ===========================
# 10. COMPARATIVE ANALYSIS
# ===========================

df = pd.DataFrame(results)

print("\nComparative Results")

print(df.drop(columns=['Predictions']))


# ===========================
# 11. CONFUSION MATRIX
# ===========================

for res in results:

    cm = confusion_matrix(yb_test,res['Predictions'])

    plt.figure()

    plt.imshow(cm)

    plt.title(res["Model"]+" Confusion Matrix")

    plt.colorbar()

    plt.show()



# ===========================
# 12. ROC CURVE
# ===========================

plt.figure()

for name,model in models.items():

    model.fit(Xb_train,yb_train)

    prob = model.predict_proba(Xb_test)[:,1]

    fpr,tpr,_ = roc_curve(yb_test,prob)

    plt.plot(fpr,tpr,label=name)

# DL ROC
fpr,tpr,_ = roc_curve(yb_test,pred_prob)

plt.plot(fpr,tpr,label="AHNE Proposed")

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.legend()

plt.title("ROC Curve")

plt.show()



# ===========================
# 13. TRAINING LOSS CURVE
# ===========================

plt.figure()

plt.plot(history.history['loss'])

plt.plot(history.history['val_loss'])

plt.title("Training Loss Curve")

plt.show()



# ===========================
# 14. FEATURE IMPORTANCE
# ===========================

rf = RandomForestClassifier()

rf.fit(Xb_train,yb_train)

importance = rf.feature_importances_

plt.figure()

plt.bar(range(len(importance)),importance)

plt.title("Feature Importance")

plt.show()



# ===========================
# END
# ===========================

print("\nPipeline Completed Successfully.")
