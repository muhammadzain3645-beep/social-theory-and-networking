"""Literature-review experiment with held-out classification and account ranking."""
import argparse
import copy
import json
import platform
import threading
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import psutil
import shap
import torch
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from classifiers import make_cnn
from dataset import DEFAULT_DATA, load_data
from new_improvements.graph_temporal_community import (
    build_undirected_norm_graph,
    community_participation,
    temporal_gnn_ranking,
)
from ranking import evaluate, rank_period
from report import write_rows, save
from run_experiment import publish_results


def probability(model, x):
    model.eval()
    with torch.inference_mode():
        tensor = torch.as_tensor(np.asarray(x), dtype=torch.float32)[:, None, :]
        return torch.cat([model(batch).softmax(1)[:, 1] for batch in tensor.split(256)]).numpy()


def classification(data, out, smoke, seed):
    rng = np.random.default_rng(seed)
    ids = np.arange(len(data.labels))
    if smoke:
        ids, _ = train_test_split(ids, train_size=400, stratify=data.labels, random_state=seed)
    train, rest = train_test_split(ids, test_size=.3, stratify=data.labels[ids], random_state=seed)
    valid, test = train_test_split(rest, test_size=.5, stratify=data.labels[rest], random_state=seed)
    assert not set(train) & set(test) and not set(valid) & set(test)
    write_rows(out / "splits.csv", [dict(MessageID=int(i+1), split=name) for name, indices in
                                   (("train", train), ("validation", valid), ("test", test)) for i in indices])
    x, y = data.vectors, data.labels
    torch.manual_seed(seed)
    model = make_cnn()
    optimizer = torch.optim.Adam([
        dict(params=[p for n,p in model.named_parameters() if not n.endswith("bias")], weight_decay=1e-4),
        dict(params=[p for n,p in model.named_parameters() if n.endswith("bias")])], lr=.001)
    best, state, history = -1., None, []
    for epoch in range(1, (1 if smoke else 8)+1):
        model.train()
        order = rng.permutation(train)
        for start in range(0, len(order), 32):
            batch = order[start:start+32]
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(torch.tensor(x[batch], dtype=torch.float32)[:,None,:]),
                                                     torch.tensor(y[batch]))
            loss.backward()
            optimizer.step()
        score = probability(model, x[valid])
        value = f1_score(y[valid], score >= .5, average="macro")
        history.append(dict(epoch=epoch, validation_macro_f1=value))
        if value > best:
            best, state = value, copy.deepcopy(model.state_dict())
        elif epoch - max(r["epoch"] for r in history if r["validation_macro_f1"]==best) >= 2:
            break
        print("CNN", history[-1], flush=True)
    model.load_state_dict(state)
    torch.save(model.state_dict(), out / "cnn.pt")
    write_rows(out / "cnn_validation.csv", history)
    metrics, selection, predictions = [], [], []
    scores = {"CNN": probability(model,x[test])}
    grids = {
        "Logistic Regression": [make_pipeline(StandardScaler(), LogisticRegression(C=c,max_iter=2000,random_state=seed)) for c in (.1,1)],
        "Random Forest": [RandomForestClassifier(n_estimators=30,max_features=18,min_samples_leaf=m,random_state=seed,n_jobs=1) for m in (1,2)],
        "SVM": [make_pipeline(StandardScaler(), SVC(C=c,kernel="poly",degree=3,gamma=1,coef0=1,cache_size=512)) for c in (.1,1)],
        "KNN": [KNeighborsClassifier(n_neighbors=k,n_jobs=2) for k in (3,5)]
    }
    for name, candidates in grids.items():
        fitted=[]
        for index, candidate in enumerate(candidates):
            candidate.fit(x[train],y[train])
            quality=f1_score(y[valid],candidate.predict(x[valid]),average="macro")
            selection.append(dict(model=name,candidate=index,parameters=str(candidate),validation_macro_f1=quality))
            fitted.append(quality)
        chosen=candidates[int(np.argmax(fitted))]
        scores[name]=chosen.decision_function(x[test]) if name=="SVM" else chosen.predict_proba(x[test])[:,1]
        print(name,"selected by validation",max(fitted),flush=True)
    write_rows(out/"model_selection.csv",selection)
    fig, axes=plt.subplots(1,5,figsize=(16,3),constrained_layout=True)
    for ax,(name,s) in zip(axes,scores.items()):
        pred=(s >= (0 if name=="SVM" else .5)).astype(int)
        cm=confusion_matrix(y[test],pred,labels=[0,1])
        metrics.append(dict(model=name,accuracy=accuracy_score(y[test],pred),
                            precision=precision_score(y[test],pred,zero_division=0),
                            recall=recall_score(y[test],pred),f1=f1_score(y[test],pred),
                            macro_f1=f1_score(y[test],pred,average="macro"),roc_auc=roc_auc_score(y[test],s),
                            tn=int(cm[0,0]),fp=int(cm[0,1]),fn=int(cm[1,0]),tp=int(cm[1,1])))
        predictions.extend(dict(model=name,MessageID=int(i+1),label=int(y[i]),prediction=int(p),score=float(v))
                           for i,p,v in zip(test,pred,s))
        ax.imshow(cm,cmap="Blues")
        for (a,b),v in np.ndenumerate(cm):
            ax.text(b,a,str(v),ha="center",va="center")
        ax.set(title=name,xlabel="Predicted",ylabel="True",xticks=[0,1],yticks=[0,1])
    save(fig,out/"confusion_matrices.png")
    write_rows(out/"classification_metrics.csv",metrics)
    write_rows(out/"predictions.csv",predictions)
    background_ids=rng.choice(train,min(8,len(train)),replace=False)
    write_rows(out/"background.csv",[dict(MessageID=int(i+1)) for i in background_ids])
    background=x[background_ids]
    np.save(out/"shap_background.npy",background)
    cnn_pred=scores["CNN"]>=.5
    chosen_ids=[]; categories=[]
    for label,pred,name in ((1,1,"TP"),(0,0,"TN"),(0,1,"FP"),(1,0,"FN")):
        pool=test[(y[test]==label)&(cnn_pred==pred)]
        if len(pool):
            picked=int(rng.choice(pool)); chosen_ids.append(picked); categories.append(name)
    # Add the closest distinct test example to the first selected example.
    if chosen_ids:
        distances=np.linalg.norm(x[test]-x[chosen_ids[0]],axis=1)
        distances[test==chosen_ids[0]]=np.inf
        chosen_ids.append(int(test[np.argmin(distances)]));categories.append("nearest_to_first")
    explainer=shap.Explainer(lambda z: probability(model,z),shap.maskers.Independent(background),algorithm="permutation",seed=seed)
    explanations=explainer(x[chosen_ids],max_evals=601,batch_size=64)
    rows=[]
    fig,axes=plt.subplots(len(chosen_ids),1,figsize=(10,3*len(chosen_ids)),squeeze=False)
    for ax,i,category,values,base in zip(axes.flat,chosen_ids,categories,explanations.values,explanations.base_values):
        top=np.argsort(np.abs(values))[-12:]
        ax.barh([str(j+1) for j in top],values[top])
        ax.set(title=f"MessageID {i+1} {category}; rumor probability",xlabel="SHAP contribution",ylabel="Embedding dimension")
        rows.extend(dict(MessageID=i+1,category=category,dimension=j+1,value=x[i,j],shap=float(v),
                         base_value=float(base),rumor_probability=float(probability(model,x[i:i+1])[0])) for j,v in enumerate(values))
    save(fig,out/"shap_examples.png")
    write_rows(out/"shap_values.csv",rows)
    a,b=explanations.values[0],explanations.values[-1]
    write_rows(out/"shap_consistency.csv",[dict(first_id=chosen_ids[0]+1,nearest_id=chosen_ids[-1]+1,
        embedding_distance=float(np.linalg.norm(x[chosen_ids[0]]-x[chosen_ids[-1]])),
        shap_cosine=float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12)),
        top20_overlap=len(set(np.argsort(abs(a))[-20:])&set(np.argsort(abs(b))[-20:]))/20)])
    return metrics


def entropy(matrix):
    span=np.ptp(matrix,axis=0)
    normalized=(matrix-matrix.min(0))/np.where(span>0,span,1)
    p=normalized/(normalized.sum(0)+1e-12)
    e=-(p*np.log(p+1e-12)).sum(0)/np.log(len(matrix))
    divergence=np.where(span>0,np.maximum(0,1-e),0)
    weights=divergence/(divergence.sum()+1e-12)
    return normalized,e,weights


def simulate(graph, rankings, seed, trials):
    edges=sorted(graph.edges(data="weight"))
    index=np.array([(u-1,v-1) for u,v,w in edges])
    weights=np.array([w for u,v,w in edges])
    rows=[]
    for trial in range(trials):
        rng=np.random.default_rng(seed+trial)
        # One-step infectious lifetime: each directed edge gets one transmission attempt.
        alive=rng.random(len(edges)) < 1-np.power(.9,weights)
        adjacency=[[] for _ in range(len(graph))]
        for u,v in index[alive]:
            adjacency[u].append(v)
        for name,ranking in rankings.items():
            for k in (10,50):
                seen=set((ranking[:k]-1).tolist());queue=list(seen)
                for u in queue:
                    for v in adjacency[u]:
                        if v not in seen:
                            seen.add(v);queue.append(v)
                rows.append(dict(method=name,k=k,trial=trial,infected=len(seen),fraction=len(seen)/len(graph)))
    return rows


def graphs(data,out,smoke,seed):
    allmetrics=[]; correlations=[]; measurements=[]; spreads=[]
    names=["in_degree","out_degree","pagerank","betweenness","reach"]
    tgnn_p2, tgnn_p3 = temporal_gnn_ranking(data, seed=seed)
    rumor_tx = data.transactions[data.labels[data.transactions[:, 2] - 1] == 1]
    in_deg_hist = [
        np.bincount(rumor_tx[rumor_tx[:, 3] <= p, 0] - 1, minlength=data.num_users).astype(float)
        for p in (1, 2, 3)
    ]
    for period in (1,2,3):
        start=time.perf_counter(); samples=[];stop=threading.Event()
        def monitor():
            while not stop.wait(.02):
                samples.append(psutil.Process().memory_info().rss)
        worker=threading.Thread(target=monitor);worker.start()
        tx=data.transactions
        tx=tx[(tx[:,3]<=period)&(data.labels[tx[:,2]-1]==1)]
        graph=nx.DiGraph();graph.add_nodes_from(range(1,data.num_users+1))
        for source,target,_,_,_ in tx:
            if source!=target:
                old=graph.get_edge_data(int(target),int(source),{}).get("weight",0)
                graph.add_edge(int(target),int(source),weight=old+1)
        construction=time.perf_counter()-start
        t=time.perf_counter()
        pr=nx.pagerank(graph,alpha=.85,weight="weight")
        for u,v,d in graph.edges(data=True):
            d["cost"]=1/d["weight"]
        # Seeded pivot sampling makes directed weighted betweenness feasible on CPU.
        bc=nx.betweenness_centrality(graph,k=8 if smoke else 64,weight="cost",seed=seed,normalized=True)
        matrix=np.array([[graph.in_degree(u),graph.out_degree(u),pr[u],bc[u],graph.out_degree(u)]
                         for u in graph])
        norm,e,w=entropy(matrix)
        rankings={name:np.argsort(-norm[:,j],kind="stable")+1 for j,name in enumerate(names)}
        scores={name:norm[:,j] for j,name in enumerate(names)}
        for name,value in (("equal_weight",norm.mean(1)),("entropy",norm@w)):
            scores[name]=value;rankings[name]=np.argsort(-value,kind="stable")+1
        reduced,_,wr=entropy(matrix[:,:4])
        scores["entropy_no_reach"]=reduced@wr
        rankings["entropy_no_reach"]=np.argsort(-scores["entropy_no_reach"],kind="stable")+1
        base,base_scores,_=rank_period(data.transactions,data.labels,data.num_users,period,np.random.default_rng(seed))
        rankings["MATLAB_MST"]=base;scores["MATLAB_MST"]=base_scores
        # 5-Feature Composite (Betweenness, Degree, Louvain Community Participation, Temporal Persistence, Diffusion)
        G_und=build_undirected_norm_graph(tx,data.num_users)
        bc_und=nx.betweenness_centrality(G_und,k=8 if smoke else 64,weight="cost",seed=seed,normalized=True)
        bc_arr=np.array([bc_und[u] for u in range(1,data.num_users+1)])
        deg_arr=np.array([G_und.degree(u) for u in range(1,data.num_users+1)],dtype=float)
        comm_arr=community_participation(G_und,data.num_users,seed=seed)
        temp_arr=np.mean([(in_deg_hist[j]>0).astype(float) for j in range(period)],axis=0)*np.log1p(in_deg_hist[period-1])
        kc_und=nx.core_number(G_und)
        diff_arr=np.array([pr[u] for u in range(1,data.num_users+1)])*np.array([np.log1p(kc_und[u]) for u in range(1,data.num_users+1)])
        mat5=np.column_stack([bc_arr,deg_arr,comm_arr,temp_arr,diff_arr])
        norm5,_,w5=entropy(mat5)
        scores["composite_5f_equal"]=norm5.mean(1);rankings["composite_5f_equal"]=np.argsort(-scores["composite_5f_equal"],kind="stable")+1
        scores["composite_5f_entropy"]=norm5@w5;rankings["composite_5f_entropy"]=np.argsort(-scores["composite_5f_entropy"],kind="stable")+1
        if period>=2:
            t_score=tgnn_p2 if period==2 else tgnn_p3
            scores["temporal_gcn_gru"]=t_score;rankings["temporal_gcn_gru"]=np.argsort(-t_score,kind="stable")+1
        write_rows(out/f"indicators_{period}.csv",[dict(UserID=u,**{name:matrix[u-1,j] for j,name in enumerate(names)},
                    **{name+"_normalized":norm[u-1,j] for j,name in enumerate(names)}) for u in graph])
        write_rows(out/f"weights_{period}.csv",[dict(indicator=name,entropy=float(e[j]),weight=float(w[j]),
                    ablation_weight=float(wr[j]) if j<4 else 0) for j,name in enumerate(names)])
        write_rows(out/f"rankings_{period}.csv",[dict(method=name,rank=i+1,UserID=int(u),score=float(scores[name][u-1]))
                    for name,rank in rankings.items() for i,u in enumerate(rank)])
        reference_positions=np.empty(data.num_users);reference_positions[data.sir-1]=np.arange(data.num_users)
        for name,rank in rankings.items():
            allmetrics.extend(dict(period=period,method=name,**m) for m in evaluate(rank,data.sir))
            positions=np.empty(data.num_users);positions[rank-1]=np.arange(data.num_users)
            correlations.append(dict(period=period,method=name,common_users=data.num_users,
                                      spearman=float(spearmanr(positions,reference_positions).statistic)))
        ranking_seconds=time.perf_counter()-t
        spreads.extend(dict(period=period,**r) for r in simulate(graph,rankings,seed,2 if smoke else 10))
        stop.set();worker.join()
        measurements.append(dict(period=period,construction_seconds=construction,ranking_seconds=ranking_seconds,
                                 total_seconds=time.perf_counter()-start,peak_process_rss_bytes=max(samples,default=psutil.Process().memory_info().rss),
                                 accounts=len(graph),edges=graph.number_of_edges(),reach_equals_outdegree=True))
        write_rows(out/"ranking_metrics.csv",allmetrics);write_rows(out/"spearman.csv",correlations)
        write_rows(out/"resources.csv",measurements);write_rows(out/"sir_trials.csv",spreads)
        print("Graph period",period,"complete",flush=True)
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for period,ax in enumerate(axes,1):
        for name in rankings:
            group=[r for r in allmetrics if r["period"]==period and r["method"]==name]
            ax.plot([r["k"] for r in group],[r["precision"] for r in group],label=name)
        ax.set(title=f"Period <= {period}",xlabel="K",ylabel="Precision@K")
    axes[-1].legend(fontsize=6);save(fig,out/"ranking_comparison.png")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data-dir",type=Path,default=DEFAULT_DATA)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    data=load_data(args.data_dir)
    mode="proposed_smoke" if args.smoke else "proposed_full"
    out=Path(__file__).resolve().parent/"outputs"/mode
    out.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp,threadpool_limits(2):
        stage=Path(temp)
        classification(data,stage,args.smoke,args.seed)
        graphs(data,stage,args.smoke,args.seed)
        from summarize_proposed import summarize
        summarize(stage)
        (stage/"config.json").write_text(json.dumps(dict(seed=args.seed,python=platform.python_version(),
            smoke=args.smoke,shap_output="CNN rumor probability",betweenness_pivots=8 if args.smoke else 64,
            label_counts=np.bincount(data.labels).tolist(),
            versions={name:version(name) for name in ("numpy","scipy","torch","scikit-learn","shap","networkx","psutil","pandas")},
            sir_beta=.1,sir_gamma=1,sir_trials=2 if args.smoke else 10,sir_seed_sizes=[10,50]),indent=2))
        saved=publish_results(stage,out,mode)
    print("Completed. Outputs:",saved,flush=True)


if __name__=="__main__":
    main()

