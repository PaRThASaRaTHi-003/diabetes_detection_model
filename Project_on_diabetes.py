# Required Libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
file_path = 'diabetes_database.csv'
diabetes_data = pd.read_csv(file_path)

# Data Preprocessing
X = diabetes_data.drop(columns=['Outcome'])  # Features
y = diabetes_data['Outcome']  # Target variable

# Split the data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=30)

# Feature scaling for numerical features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Initialize classifiers
log_reg = LogisticRegression()
knn = KNeighborsClassifier()
dtree = DecisionTreeClassifier()

# Train classifiers
log_reg.fit(X_train_scaled, y_train)
knn.fit(X_train_scaled, y_train)
dtree.fit(X_train_scaled, y_train)

# Make predictions
y_pred_log_reg = log_reg.predict(X_test_scaled)
y_pred_knn = knn.predict(X_test_scaled)
y_pred_dtree = dtree.predict(X_test_scaled)

# Evaluate models
def evaluate_model(y_test, y_pred, model_name):
    cm = confusion_matrix(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
    fpr, tpr, _ = roc_curve(y_test, y_pred)
    auc_score = auc(fpr, tpr)
    
    # Plot confusion matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, xticklabels=['No Diabetes', 'Diabetes'], yticklabels=['No Diabetes', 'Diabetes'])
    plt.title(f'{model_name} - Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()
    
    print(f"{model_name} Evaluation:")
    print(f"Precision: {precision:.2f}, Recall: {recall:.2f}, F1-score: {f1:.2f}, AUC: {auc_score:.2f}\n")
    return fpr, tpr, auc_score

# Evaluate each model
fpr_log_reg, tpr_log_reg, auc_log_reg = evaluate_model(y_test, y_pred_log_reg, 'Logistic Regression')
fpr_knn, tpr_knn, auc_knn = evaluate_model(y_test, y_pred_knn, 'K-Nearest Neighbors')
fpr_dtree, tpr_dtree, auc_dtree = evaluate_model(y_test, y_pred_dtree, 'Decision Tree')

# Plot ROC Curve
plt.figure(figsize=(8, 6))
plt.plot(fpr_log_reg, tpr_log_reg, color='blue', label=f'Logistic Regression (AUC = {auc_log_reg:.2f})')
plt.plot(fpr_knn, tpr_knn, color='green', label=f'K-Nearest Neighbors (AUC = {auc_knn:.2f})')
plt.plot(fpr_dtree, tpr_dtree, color='red', label=f'Decision Tree (AUC = {auc_dtree:.2f})')
plt.plot([0, 1], [0, 1], color='black', linestyle='--')
plt.title('ROC Curve - Model Comparison')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.show()
