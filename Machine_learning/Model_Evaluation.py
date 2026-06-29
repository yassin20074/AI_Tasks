import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import LabelEncoder

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)

import matplotlib.pyplot as plt

 
# Load Dataset
 

df = pd.read_csv("data/cleaned_data.csv")

target = "Purchased"

encoder = LabelEncoder()

df[target] = encoder.fit_transform(df[target])

X = df.drop(columns=[target])

X = pd.get_dummies(X)

y = df[target]

 
# Train Test Split
 

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    random_state=42

)

 
# Train Model
 

model = RandomForestClassifier(random_state=42)

model.fit(X_train, y_train)

prediction = model.predict(X_test)

probability = model.predict_proba(X_test)[:,1]

 
# Metrics
 

print("Accuracy")

print(accuracy_score(y_test,prediction))

print()

print("Precision")

print(precision_score(y_test,prediction))

print()

print("Recall")

print(recall_score(y_test,prediction))

print()

print("F1")

print(f1_score(y_test,prediction))

print()

print("ROC AUC")

print(roc_auc_score(y_test,probability))

print()

print("Classification Report")

print(classification_report(y_test,prediction))

print()

print("Confusion Matrix")

print(confusion_matrix(y_test,prediction))

 
# ROC Curve
 
fpr,tpr,_=roc_curve(y_test,probability)

plt.figure(figsize=(8,6))

plt.plot(fpr,tpr)

plt.plot([0,1],[0,1])

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.show()