import joblib
import pandas as pd

from xgboost import XGBClassifier

from sklearn.model_selection import GridSearchCV

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

print("="*60)
print("Loading Dataset")
print("="*60)

X_train = joblib.load("models/X_train.pkl")
X_test = joblib.load("models/X_test.pkl")

y_train = joblib.load("models/y_train.pkl")
y_test = joblib.load("models/y_test.pkl")

y_train = y_train.map({"Yes":1,"No":0})
y_test = y_test.map({"Yes":1,"No":0})

xgb = XGBClassifier(
    objective="binary:logistic",
    random_state=42,
    eval_metric="logloss"
)

param_grid = {

    "n_estimators":[100,200,300],

    "learning_rate":[0.01,0.05,0.1],

    "max_depth":[3,5,7],

    "subsample":[0.8,1.0],

    "colsample_bytree":[0.8,1.0]

}

grid = GridSearchCV(

    estimator=xgb,

    param_grid=param_grid,

    scoring="roc_auc",

    cv=5,

    verbose=2,

    n_jobs=-1

)

print("\nSearching Best Parameters...\n")

grid.fit(X_train,y_train)

print("\nBest Parameters")

print(grid.best_params_)

print("\nBest CV Score")

print(grid.best_score_)

best_model = grid.best_estimator_

prediction = best_model.predict(X_test)

probability = best_model.predict_proba(X_test)[:,1]

accuracy = accuracy_score(y_test,prediction)
precision = precision_score(y_test,prediction)
recall = recall_score(y_test,prediction)
f1 = f1_score(y_test,prediction)
roc = roc_auc_score(y_test,probability)

print("\nAccuracy :",accuracy)
print("Precision :",precision)
print("Recall :",recall)
print("F1 Score :",f1)
print("ROC AUC :",roc)

joblib.dump(
    best_model,
    "models/final_xgboost_model.pkl"
)

pd.DataFrame([grid.best_params_]).to_csv(
    "models/best_parameters.csv",
    index=False
)

print("\nModel Saved Successfully!")