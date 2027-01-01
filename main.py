import argparse
import json
from pathlib import Path
import joblib
import pandas as pd
from data import simulate,validate
from model import evaluate
from report import render

def main():
    p=argparse.ArgumentParser(description="Transaction anomaly detection")
    p.add_argument("--csv",type=Path)
    p.add_argument("--out",type=Path,default=Path("artifacts"))
    p.add_argument("--false-positive-cost",type=float,default=5)
    p.add_argument("--false-negative-cost",type=float,default=100)
    a=p.parse_args()
    if not 0<a.false_positive_cost or not 0<a.false_negative_cost:
        p.error("Costs must be positive")
    data=validate(pd.read_csv(a.csv)) if a.csv else simulate()
    models,predictions,result=evaluate(data,a.false_positive_cost,a.false_negative_cost)
    result["dataset"]="user-provided CSV" if a.csv else "synthetic transaction simulation"
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    predictions.to_csv(a.out/"test_predictions.csv",index=False)
    joblib.dump(models,a.out/"models.joblib")
    render(predictions,result,a.out/"dashboard.html")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
