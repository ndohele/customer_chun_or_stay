 
# IMPORTS
import joblib

#Step 1: Load and Reframe the Dataset

from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()
X = data.data
y = data.target # 0 for benign (not churn), 1 for malignant (churn)

#Step 2: Split Data into Training and Testing Sets

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Step 3: Train a Classification Model

from sklearn.linear_model import LogisticRegression
lr_model_churn = LogisticRegression(max_iter=10000)
lr_model_churn.fit(X_train, y_train)

#Step 4: Evaluate Model Performance

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

y_pred_churn = lr_model_churn.predict(X_test)
accuracy_churn = accuracy_score(y_test, y_pred_churn)
precision_churn = precision_score(y_test, y_pred_churn)
recall_churn = recall_score(y_test, y_pred_churn)
f1_churn = f1_score(y_test, y_pred_churn)

print("Churn Prediction Metrics:")
print(f"Accuracy: {accuracy_churn}")
print(f"Precision: {precision_churn}")
print(f"Recall: {recall_churn}")
print(f"F1-Score: {f1_churn}")

#Step 5 feature importance analysis

# step 6 save the trained model
joblib.dump(lr_model_churn, 'lr_model_churn.pkl')

# Step 7: Load the saved model and make predictions
loaded_model_churn = joblib.load('lr_model_churn.pkl')

# Example prediction
prediction_churn = loaded_model_churn.predict(X_test)
print("Example Predictions:", prediction_churn[:10])


