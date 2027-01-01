"""Train on early data, set alert thresholds on validation, report later test."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix
from data import FEATURES, TARGET

def split(df):
    a,b = int(.6*len(df)), int(.8*len(df))
    train, val, test = df.iloc[:a], df.iloc[a:b], df.iloc[b:]
    if any(part[TARGET].nunique()!=2 for part in (train,val,test)):
        raise ValueError("Each chronological partition must contain both classes")
    return train,val,test

def preprocessing():
    return ColumnTransformer([
        ("positive", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), FEATURES[:4]),
        ("other", StandardScaler(), FEATURES[4:])])

def train_models(train):
    # Fit detector only on known non-anomalous training transactions.
    detector = make_pipeline(preprocessing(), IsolationForest(n_estimators=150, random_state=42, n_jobs=1))
    detector.fit(train.loc[train[TARGET]==0, FEATURES])
    supervised = make_pipeline(preprocessing(), LogisticRegression(max_iter=500,class_weight="balanced",random_state=42))
    supervised.fit(train[FEATURES],train[TARGET])
    return detector,supervised

def scores(models, frame):
    detector, supervised = models
    return {"isolation_forest": -detector.score_samples(frame[FEATURES]),
            "logistic_regression": supervised.predict_proba(frame[FEATURES])[:,1],
            "amount_baseline": frame.amount.to_numpy()}

def alert_metrics(y, score, threshold, fp_cost=5, fn_cost=100):
    a = np.asarray(score)>=threshold
    tn,fp,fn,tp = [int(x) for x in confusion_matrix(y,a,labels=[0,1]).ravel()]
    return {"threshold":float(threshold), "tp":tp,"fp":fp,"fn":fn,"tn":tn,
            "precision":tp/(tp+fp) if tp+fp else 0., "recall":tp/(tp+fn) if tp+fn else 0.,
            "alert_rate":float(a.mean()),"simulated_cost":fp*fp_cost+fn*fn_cost}

def choose_threshold(y, score, fp_cost=5, fn_cost=100):
    candidates = np.unique(np.r_[np.quantile(score,np.linspace(0,1,301)),np.nextafter(max(score),np.inf)])
    result = [alert_metrics(y,score,t,fp_cost,fn_cost) for t in candidates]
    return min(result,key=lambda r:(r["simulated_cost"],r["alert_rate"]))["threshold"]

def evaluate(df, fp_cost=5, fn_cost=100):
    train,val,test = split(df)
    models = train_models(train)
    validation_scores = scores(models,val)
    test_scores = scores(models,test)
    result = {"split_rows": {"train":len(train),"validation":len(val),"test":len(test)},
              "test_start":str(test.timestamp.min()),"test_prevalence":float(test[TARGET].mean()),
              "cost_assumptions":{"false_positive":fp_cost,"false_negative":fn_cost},
              "models":{}}
    output = test.copy()
    for name,score in test_scores.items():
        t = choose_threshold(val[TARGET],validation_scores[name],fp_cost,fn_cost)
        output[name] = score
        result["models"][name] = {"average_precision":float(average_precision_score(test[TARGET],score)),
                                  "roc_auc":float(roc_auc_score(test[TARGET],score)),
                                  **alert_metrics(test[TARGET],score,t,fp_cost,fn_cost)}
    return models,output,result
