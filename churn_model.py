import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

df = pd.read_csv("Churn_Modelling.csv")

df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1, inplace=True)

df = pd.get_dummies(df, drop_first=True)


X = df.drop('Exited', axis=1)
y = df['Exited']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

lr = LogisticRegression()
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)

lin = LinearRegression()
lin.fit(X_train, y_train)
pred_lin = lin.predict(X_test)
pred_lin = (pred_lin > 0.5).astype(int)


dt = DecisionTreeClassifier()
dt.fit(X_train, y_train)
pred_dt = dt.predict(X_test)


rf = RandomForestClassifier()
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)


def evaluate(name, y_test, y_pred):
    print(f"\n{name} Results")
    print("Accuracy :", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall   :", recall_score(y_test, y_pred))
    print("F1 Score :", f1_score(y_test, y_pred))


print("===== MODEL PERFORMANCE =====")

evaluate("Logistic Regression", y_test, pred_lr)
evaluate("Linear Regression", y_test, pred_lin)
evaluate("Decision Tree", y_test, pred_dt)
evaluate("Random Forest", y_test, pred_rf)


sample = [600, 40, 3, 60000, 2, 1, 1, 50000, 1, 0, 1]

sample_df = pd.DataFrame([sample], columns=X.columns)
sample_scaled = scaler.transform(sample_df)

prediction = rf.predict(sample_scaled)

print("\n===== SAMPLE PREDICTION =====")
print("Churn" if prediction[0] == 1 else "Not Churn")