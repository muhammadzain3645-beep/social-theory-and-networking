"""Read back experiment results, verify invariants and summarize comparisons."""
import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score, f1_score, confusion_matrix

from report import save


def summarize(directory):
    splits=pd.read_csv(directory/"splits.csv")
    assert splits.MessageID.is_unique
    test=set(splits.loc[splits.split=="test","MessageID"])
    train=set(splits.loc[splits.split=="train","MessageID"])
    assert not test & train
    background=pd.read_csv(directory/"background.csv")
    assert set(background.MessageID)<=train
    predictions=pd.read_csv(directory/"predictions.csv")
    metrics=pd.read_csv(directory/"classification_metrics.csv")
    fig,ax=plt.subplots(figsize=(6,5))
    for _,row in metrics.iterrows():
        values=predictions[predictions.model==row.model]
        assert set(values.MessageID)==test and values.MessageID.is_unique
        assert np.isfinite(values.score).all()
        assert np.isclose(row.accuracy,(values.label==values.prediction).mean())
        assert np.isclose(row.macro_f1,f1_score(values.label,values.prediction,average="macro"))
        assert np.isclose(row.roc_auc,roc_auc_score(values.label,values.score))
        np.testing.assert_array_equal(confusion_matrix(values.label,values.prediction).ravel(),
                                      row[["tn","fp","fn","tp"]].astype(int))
        fpr,tpr,_=roc_curve(values.label,values.score)
        ax.plot(fpr,tpr,label=f"{row.model} {row.roc_auc:.3f}")
    ax.set(xlabel="False positive rate",ylabel="True positive rate",title="Held-out rumor scores")
    ax.legend();save(fig,directory/"roc.png")
    shap=pd.read_csv(directory/"shap_values.csv")
    assert set(shap.MessageID)<=test and set(shap.dimension)==set(range(1,301))
    notes=[]
    cnn=predictions[predictions.model=="CNN"]
    for label,pred,category in ((1,1,"TP"),(0,0,"TN"),(0,1,"FP"),(1,0,"FN")):
        available=int(((cnn.label==label)&(cnn.prediction==pred)).sum())
        notes.append(dict(category=category,available=available,
                          explained=int(shap[shap.category==category].MessageID.nunique())))
    pd.DataFrame(notes).to_csv(directory/"shap_coverage.csv",index=False)
    qualitative=[]
    for message,values in shap.groupby("MessageID"):
        assert len(values)==300
        residual=float(values.base_value.iloc[0]+values.shap.sum()-values.rumor_probability.iloc[0])
        assert abs(residual)<1e-4
        top=values.iloc[np.argsort(-abs(values.shap.values))[:10]]
        qualitative.append(dict(MessageID=message,category=values.category.iloc[0],
            rumor_probability=values.rumor_probability.iloc[0],additivity_residual=residual,
            top_dimensions=" ".join(map(str,top.dimension)),
            interpretation="Embedding dimensions have no supplied word mapping; signed contributions describe rumor probability."))
    pd.DataFrame(qualitative).to_csv(directory/"shap_qualitative.csv",index=False)
    rates=pd.read_csv(directory/"ranking_metrics.csv")
    winners=[]
    for period in (1,2,3):
        indicators=pd.read_csv(directory/f"indicators_{period}.csv")
        weights=pd.read_csv(directory/f"weights_{period}.csv")
        ranking=pd.read_csv(directory/f"rankings_{period}.csv")
        assert np.array_equal(indicators.out_degree,indicators.reach)
        assert np.isclose(weights.weight.sum(),1)
        norm=indicators[[c for c in indicators if c.endswith("_normalized")]].values
        entropy_scores=norm@weights.weight.values
        values=ranking[ranking.method=="entropy"].sort_values("UserID").score
        np.testing.assert_allclose(values,entropy_scores)
        for name,group in ranking.groupby("method"):
            assert group.UserID.nunique()==13819 and len(group)==13819
            assert set(group.UserID)==set(range(1,13820))
        group=rates[(rates.period==period)&(rates.k==300)]
        maximum=group.precision.max()
        winners.extend(dict(period=period,criterion="Precision@300",method=row.method,value=row.precision)
                       for _,row in group[group.precision==maximum].iterrows())
    pd.DataFrame(winners).to_csv(directory/"ranking_winners.csv",index=False)
    sir=pd.read_csv(directory/"sir_trials.csv")
    summary=sir.groupby(["period","method","k"]).infected.agg(["mean","std","count"]).reset_index()
    summary.to_csv(directory/"sir_summary.csv",index=False)
    fig,axes=plt.subplots(1,3,figsize=(15,5),constrained_layout=True)
    for period,ax in enumerate(axes,1):
        group=summary[(summary.period==period)&(summary.k==50)]
        ax.bar(group.method,group["mean"],yerr=group["std"])
        ax.tick_params(axis="x",rotation=90)
        ax.set(title=f"Period <= {period}",ylabel="Mean infected, 50 initial accounts")
    save(fig,directory/"sir_comparison.png")
    (directory/"verification.json").write_text(json.dumps(dict(
        passed=True,test_messages=len(test),training_background=len(background),
        classifiers=len(metrics),ranking_methods=ranking.method.nunique(),
        shap_additivity_checked=True,reach_duplicates_outdegree=True,
        python=platform.python_version(),
        versions={name:version(name) for name in ("numpy","scipy","torch","scikit-learn","shap","networkx","psutil","pandas")}),indent=2))
    print(directory)
    print(metrics[["model","accuracy","f1","macro_f1","roc_auc"]].to_string(index=False))
    print(pd.DataFrame(winners).to_string(index=False))
    print(summary[summary.k==50].sort_values(["period","mean"],ascending=[True,False]).groupby("period").head(1).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    summarize(parser.parse_args().directory)

