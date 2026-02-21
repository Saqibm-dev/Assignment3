# ==============================================================
# ROUND-1 RESEARCH ASSIGNMENT — CODING IMPLEMENTATION
# Existing Algorithms vs Proposed Algorithm Comparison
#
# Goal:
# Compare traditional ML algorithms with a proposed
# Adaptive Hybrid Neural Ensemble (AHNE) deep learning model.
#
# Dataset:
# Balanced -> Breast Cancer Dataset (Sklearn)
# Unbalanced -> Synthetic Fraud Dataset
#
# Evaluation:
# Accuracy, Precision, Recall, F1 Score,
# Cross Validation Score,
# Execution Time,
# Memory Usage,
# ROC Curve,
# Confusion Matrix,
# Feature Importance
# ==============================================================


# ===========================
# 1. IMPORT LIBRARIES
# ===========================

# Used to measure training execution time
import time

# Numerical operations and array processing
import numpy as np

# DataFrame handling
import pandas as pd

# Plotting graphs and visualization
import matplotlib.pyplot as plt


# Dataset generators
from sklearn.datasets import load_breast_cancer, make_classification

# Train test split and cross validation
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

# Feature scaling
from sklearn.preprocessing import StandardScaler


# Performance evaluation metrics
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc
)

# Machine Learning Algorithms
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


# Deep Learning Framework
import tensorflow as tf

# Neural Network Model
from tensorflow.keras.models import Sequential

# Neural Network Layers
from tensorflow.keras.layers import Dense, Dropout

# Early stopping prevents overfitting
from tensorflow.keras.callbacks import EarlyStopping


# Memory usage monitoring
import tracemalloc



# ===========================
# 2. DATASET SELECTION
# ===========================

# ---------- Balanced Dataset ----------

# Load Breast Cancer Dataset
balanced = load_breast_cancer()

# Features converted into DataFrame
X_bal = pd.DataFrame(
    balanced.data,
    columns=balanced.feature_names
)

# Target labels
y_bal = pd.Series(balanced.target)



# ---------- Unbalanced Dataset ----------

# Create synthetic dataset with heavy imbalance
# 95% class 0 and 5% class 1

X_unbal, y_unbal = make_classification(

    n_samples=5000,      # Total records
    n_features=20,       # Number of features

    weights=[0.95,0.05],   # Highly imbalanced dataset

    random_state=42
)

# Convert into dataframe
X_unbal = pd.DataFrame(X_unbal)

# Convert target into Series
y_unbal = pd.Series(y_unbal)



# ===========================
# 3. PREPROCESSING
# ===========================

# Function to standardize dataset
def preprocess(X):

    # Initialize scaler
    scaler = StandardScaler()

    # Fit and transform dataset
    # Mean = 0 , Std Dev = 1
    X_scaled = scaler.fit_transform(X)

    return X_scaled


# Apply scaling
X_bal = preprocess(X_bal)

X_unbal = preprocess(X_unbal)



# ===========================
# 4. TRAIN TEST SPLIT
# ===========================

# Function for splitting dataset
def split(X,y):

    # Stratify keeps class ratio same
    return train_test_split(

        X,
        y,

        test_size=0.2,      # 80% training , 20% testing

        stratify=y,

        random_state=42     # Reproducibility
    )


# Balanced dataset split
Xb_train,Xb_test,yb_train,yb_test = split(X_bal,y_bal)

# Unbalanced dataset split
Xu_train,Xu_test,yu_train,yu_test = split(X_unbal,y_unbal)



# ===========================
# 5. EXISTING MODELS
# ===========================

# Dictionary containing baseline algorithms

models = {

    # Logistic Regression classifier
    "Logistic Regression":
        LogisticRegression(max_iter=500),

    # Random Forest ensemble model
    "Random Forest":
        RandomForestClassifier(n_estimators=150)
}



# ===========================
# 6. PROPOSED ALGORITHM
# Adaptive Hybrid Neural Ensemble (AHNE)
# ===========================

# Deep learning architecture
def proposed_model(input_dim):

    # Sequential Neural Network
    model = Sequential([

        # Input Layer + Hidden Layer
        Dense(
            128,
            activation='relu',
            input_shape=(input_dim,)
        ),

        # Prevent overfitting
        Dropout(0.3),

        Dense(64,activation='relu'),

        Dropout(0.2),

        Dense(32,activation='relu'),

        # Output Layer
        Dense(
            1,
            activation='sigmoid'
        )

    ])

    # Compile model
    model.compile(

        optimizer='adam',

        # Binary classification loss
        loss='binary_crossentropy',

        metrics=['accuracy']

    )

    return model



# ===========================
# 7. METRICS FUNCTION
# ===========================

# Generic evaluation function
def evaluate_model(
    name,
    model,
    X_train,
    X_test,
    y_train,
    y_test
):

    # Start tracking memory usage
    tracemalloc.start()

    # Track execution time
    start = time.time()

    # Train model
    model.fit(X_train,y_train)

    train_time = time.time() - start

    # Peak memory usage
    memory = tracemalloc.get_traced_memory()[1] / 10**6

    tracemalloc.stop()

    # Predictions
    preds = model.predict(X_test)

    # Convert probabilities to class labels
    if len(np.unique(preds)) > 2:

        preds = np.round(preds)


    # Evaluation Metrics

    accuracy = accuracy_score(y_test,preds)

    precision = precision_score(y_test,preds)

    recall = recall_score(y_test,preds)

    f1 = f1_score(y_test,preds)


    # Cross Validation

    cv = StratifiedKFold(n_splits=5)

    cv_score = cross_val_score(

        model,

        X_train,
        y_train,

        cv=cv,

        scoring='accuracy'

    ).mean()


    # Return dictionary result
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

# Train Logistic Regression and Random Forest
for name,model in models.items():

    res = evaluate_model(

        name,

        model,

        Xb_train,
        Xb_test,

        yb_train,
        yb_test

    )

    # Save result
    results.append(res)



# ===========================
# 9. TRAIN PROPOSED DL MODEL
# ===========================

print("\nTraining Proposed Algorithm (AHNE)...")

# Build AHNE model
dl_model = proposed_model(

    Xb_train.shape[1]
)

# Early stopping
early = EarlyStopping(

    monitor='val_loss',

    patience=5,

    restore_best_weights=True
)

# Measure execution time
start = time.time()

# Train model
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


# Prediction probabilities
pred_prob = dl_model.predict(Xb_test)

# Convert probability to label
preds = (pred_prob > 0.5).astype(int)


# Save results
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

# Convert results into dataframe
df = pd.DataFrame(results)

print("\nComparative Results")

# Hide prediction column
print(df.drop(columns=['Predictions']))



# ===========================
# 11. CONFUSION MATRIX
# ===========================

for res in results:

    # Compute confusion matrix
    cm = confusion_matrix(

        yb_test,

        res['Predictions']
    )

    plt.figure()

    plt.imshow(cm)

    plt.title(
        res["Model"]+" Confusion Matrix"
    )

    plt.colorbar()

    plt.show()



# ===========================
# 12. ROC CURVE
# ===========================

plt.figure()

for name,model in models.items():

    model.fit(Xb_train,yb_train)

    # Probability prediction
    prob = model.predict_proba(Xb_test)[:,1]

    fpr,tpr,_ = roc_curve(

        yb_test,

        prob
    )

    plt.plot(fpr,tpr,label=name)


# Deep Learning ROC Curve
fpr,tpr,_ = roc_curve(

    yb_test,

    pred_prob
)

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

# Training loss
plt.plot(history.history['loss'])

# Validation loss
plt.plot(history.history['val_loss'])

plt.title("Training Loss Curve")

plt.show()



# ===========================
# 14. FEATURE IMPORTANCE
# ===========================

# Random Forest importance
rf = RandomForestClassifier()

rf.fit(

    Xb_train,

    yb_train
)

importance = rf.feature_importances_

plt.figure()

plt.bar(

    range(len(importance)),

    importance
)

plt.title("Feature Importance")

plt.show()



# ===========================
# END
# ===========================

print("\nPipeline Completed Successfully.")
