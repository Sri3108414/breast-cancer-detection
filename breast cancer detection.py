import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

# --- 1. Data Acquisition and Exploration ---
def load_data():
    """Loads the dataset and converts it to a Pandas DataFrame."""
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target)
    
    # Target: 0 (Malignant), 1 (Benign)
    print(f"Dataset loaded with {X.shape[0]} samples and {X.shape[1]} features.")
    print("Class Distribution:\n", y.value_counts())
    return X, y

# --- 2. Preprocessing and Splitting ---
def preprocess_data(X, y):
    """Splits data, scales features, and handles transformation."""
    # Split data into training and testing sets (70/30 split)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Standardize features (Crucial for LR and SVM)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrame for better logging (optional)
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)

    return X_train_scaled, X_test_scaled, y_train, y_test

# --- 3. Model Training and Comparison ---
def train_and_evaluate(model, X_train, X_test, y_train, y_test, model_name):
    """Trains a model and prints initial evaluation metrics."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    print(f"\n--- Initial Evaluation: {model_name} ---")
    print(classification_report(y_test, y_pred, target_names=['Malignant', 'Benign']))
    
    return model, y_pred

# --- 4. Hyperparameter Tuning (Focusing on Random Forest) ---
def tune_random_forest(X_train, y_train):
    """Performs GridSearchCV to tune Random Forest, prioritizing Recall."""
    print("\n--- Hyperparameter Tuning: Random Forest (Optimizing for Recall) ---")
    
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, None],
        'min_samples_split': [2, 5]
    }
    
    # Use 'recall' as the scoring metric to minimize False Negatives
    grid_search = GridSearchCV(
        RandomForestClassifier(random_state=42), 
        param_grid, 
        cv=5, 
        scoring='recall', 
        n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    print("Best Parameters:", grid_search.best_params_)
    print(f"Best Recall Score (CV): {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_

# --- 5. Final Evaluation and Visualization ---
def final_evaluation(best_model, X_test, y_test, model_name):
    """Evaluates the best model and visualizes results."""
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    print(f"\n--- Final Performance of BEST Model ({model_name}) ---")
    print(classification_report(y_test, y_pred, target_names=['Malignant', 'Benign']))

    # Confusion Matrix Visualization
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    plt.matshow(cm, cmap=plt.cm.Blues, fignum=0)
    plt.title(f'Confusion Matrix for {model_name}')
    plt.colorbar()
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.xticks(np.arange(2), ['Malignant', 'Benign'])
    plt.yticks(np.arange(2), ['Malignant', 'Benign'])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha='center', va='center', color='red')
    plt.show() # 

    # ROC Curve Visualization
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate (1 - Specificity)')
    plt.ylabel('True Positive Rate (Recall)')
    plt.title(f'Receiver Operating Characteristic (ROC) Curve - {model_name}')
    plt.legend(loc="lower right")
    plt.show() # 

    # Feature Importance (If using Random Forest)
    if hasattr(best_model, 'feature_importances_'):
        feature_importances = pd.Series(best_model.feature_importances_, index=X_test.columns)
        feature_importances.nlargest(10).plot(kind='barh')
        plt.title('Top 10 Feature Importances')
        plt.xlabel('Importance Score')
        plt.ylabel('Feature')
        plt.show()

# --- Main Execution Block ---
if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = preprocess_data(X, y)
    
    # 1. Train and Evaluate Logistic Regression
    lr_model, _ = train_and_evaluate(
        LogisticRegression(random_state=42), X_train, X_test, y_train, y_test, 'Logistic Regression'
    )
    
    # 2. Train and Evaluate Support Vector Machine
    svm_model, _ = train_and_evaluate(
        SVC(random_state=42, probability=True), X_train, X_test, y_train, y_test, 'SVM'
    )
    
    # 3. Train and Evaluate Random Forest (Base)
    rf_base_model, _ = train_and_evaluate(
        RandomForestClassifier(random_state=42), X_train, X_test, y_train, y_test, 'Random Forest (Base)'
    )
    
    # 4. Hyperparameter Tuning
    best_rf_model = tune_random_forest(X_train, y_train)
    
    # 5. Final Evaluation on the best model
    final_evaluation(best_rf_model, X_test, y_test, 'Tuned Random Forest')