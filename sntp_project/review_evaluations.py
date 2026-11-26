"""Review existing full-data evaluations and measure missing phase-specific resources."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path, PureWindowsPath

import networkx as nx
import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits

from dataset import DEFAULT_DATA, load_data
from proposed_experiment import entropy
from ranking import rank_period


def fingerprint(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verified_snapshot(source, provenance, audit_dir):
    """Copy audited bytes into a fresh directory, recovering locked files from archives."""
    root = source.parent
    destination = root / ("review_inputs_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    destination.mkdir()
    archives = sorted((root / "runs").glob("proposed_full_*"), reverse=True)
    records = []
    for entry in provenance.itertuples():
        if entry.kind != "saved_run":
            continue
        name = PureWindowsPath(entry.path).name
        original = source / name
        try:
            contents = original.read_bytes()
            if hashlib.sha256(contents).hexdigest() != entry.sha256:
                raise ValueError(f"Saved result changed since the audit: {original}")
            selected = original
        except (PermissionError, FileNotFoundError):
            contents = None
            for candidate_dir in [*archives, audit_dir]:
                candidate = candidate_dir / name
                try:
                    candidate_bytes = candidate.read_bytes()
                except (PermissionError, FileNotFoundError):
                    continue
                if hashlib.sha256(candidate_bytes).hexdigest() == entry.sha256:
                    contents, selected = candidate_bytes, candidate
                    break
            if contents is None:
                raise PermissionError(f"Cannot read {original}; no readable archive matches its audited SHA-256.")
            print(f"Using verified archive for locked/unavailable file: {name}", flush=True)
        (destination / name).write_bytes(contents)
        records.append(dict(filename=name, read_from=str(selected), sha256=entry.sha256))
    pd.DataFrame(records).to_csv(destination / "snapshot_sources.csv", index=False)
    return destination


def measured(action):
    process = psutil.Process()
    baseline = process.memory_info().rss
    readings = [baseline]
    stop = threading.Event()
    def sample():
        while not stop.wait(.01):
            readings.append(process.memory_info().rss)
    worker = threading.Thread(target=sample, daemon=True)
    started = time.perf_counter()
    worker.start()
    try:
        result = action()
    finally:
        readings.append(process.memory_info().rss)
        stop.set()
        worker.join()
    peak = max(readings)
    return result, dict(runtime_seconds=time.perf_counter()-started, baseline_rss_bytes=baseline,
                        sampled_peak_rss_bytes=peak, sampled_peak_rss_mib=peak/2**20,
                        sampled_rss_increase_bytes=max(0,peak-baseline), samples=len(readings),
                        sampling_interval_seconds=.01,
                        memory_method="Absolute Python process RSS via psutil.memory_info().rss, sampled every 10 ms plus phase boundaries; can miss shorter spikes.",
                        runtime_method="time.perf_counter wall seconds; excludes dataset loading and result-file writing.")


def measure_period(data_dir, source, period, destination):
    data = load_data(data_dir)
    config = json.loads((source/"config.json").read_text())
    def construct():
        tx = data.transactions
        selected = tx[(tx[:,3]<=period)&(data.labels[tx[:,2]-1]==1)]
        graph = nx.DiGraph()
        graph.add_nodes_from(range(1,data.num_users+1))
        for actor,author,_,_,_ in selected:
            if actor != author:
                count = graph.get_edge_data(int(author),int(actor),{}).get("weight",0)
                graph.add_edge(int(author),int(actor),weight=count+1)
        return graph
    graph, construction = measured(construct)
    def rank():
        for _,_,values in graph.edges(data=True):
            values["cost"] = 1/values["weight"]
        pr = nx.pagerank(graph,alpha=.85,weight="weight")
        bc = nx.betweenness_centrality(graph,k=config["betweenness_pivots"],weight="cost",seed=config["seed"])
        names = ["in_degree","out_degree","pagerank","betweenness","reach"]
        matrix = np.array([[graph.in_degree(u),graph.out_degree(u),pr[u],bc[u],graph.out_degree(u)] for u in graph])
        norm,_,weights = entropy(matrix)
        scores = {name:norm[:,j] for j,name in enumerate(names)}
        scores["equal_weight"] = norm.mean(1)
        scores["entropy"] = norm@weights
        reduced,_,weight_reduced = entropy(matrix[:,:4])
        scores["entropy_no_reach"] = reduced@weight_reduced
        _,scores["MATLAB_MST"],_ = rank_period(data.transactions,data.labels,data.num_users,period,np.random.default_rng(config["seed"]))
        orders = {name:np.argsort(-values,kind="stable")+1 for name,values in scores.items()}
        return scores,orders
    with threadpool_limits(2):
        (scores,orders),ranking = measured(rank)
    saved = pd.read_csv(source/f"rankings_{period}.csv")
    for name,values in scores.items():
        subset = saved[saved.method==name]
        np.testing.assert_allclose(subset.sort_values("UserID").score,values,rtol=1e-8,atol=1e-10)
        assert set(orders[name])==set(range(1,data.num_users+1))
    rows = [dict(period=period,phase=phase,accounts=len(graph),directed_edges=graph.number_of_edges(),**metrics)
            for phase,metrics in (("graph_construction",construction),("all_nine_rankings",ranking))]
    pd.DataFrame(rows).to_csv(destination,index=False)


def latest_output(root, prefix, marker):
    candidates = sorted(root.glob(prefix+"*"), reverse=True)
    for directory in candidates:
        if (directory/marker).is_file():
            return directory
    raise FileNotFoundError(f"No completed {prefix} result with {marker}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=DEFAULT_DATA)
    parser.add_argument("--run-dir",type=Path,default=Path(__file__).resolve().parent/"outputs"/"proposed_full")
    parser.add_argument("--measure-period",type=int,choices=(1,2,3))
    parser.add_argument("--measurement-file",type=Path)
    args = parser.parse_args()
    if args.measure_period:
        measure_period(args.data_dir,args.run_dir,args.measure_period,args.measurement_file)
        return
    source = args.run_dir.resolve()
    root = source.parent
    audit_dir = latest_output(root,"evaluation_","evaluation_audit.json")
    audit = json.loads((audit_dir/"evaluation_audit.json").read_text())
    # The recorded source path belongs to the machine that produced the audit.
    # Content hashes below establish identity after cloning to another location.
    assert audit["passed"]
    provenance = pd.read_csv(audit_dir/"provenance.csv")
    original_source = source
    source = verified_snapshot(source, provenance, audit_dir)
    # The previously completed audit is trusted only after checking its source hashes.
    data = load_data(args.data_dir)
    for entry in provenance.itertuples():
        if entry.kind=="input_or_evaluator" and PureWindowsPath(entry.path).name in ("Covid_Twitter_Data.mat","transactions.csv"):
            assert fingerprint(args.data_dir/PureWindowsPath(entry.path).name)==entry.sha256
    classifier_dir = latest_output(root,"classifier_comparison_","verification.json")
    classifier_metadata = json.loads((classifier_dir/"verification.json").read_text())
    for name,expected in classifier_metadata["source_hashes"].items():
        assert fingerprint(source/name)==expected
    shap_dir = latest_output(root,"shap_examples_","verification.json")
    shap_metadata = json.loads((shap_dir/"verification.json").read_text())
    assert fingerprint(source/"cnn.pt")==shap_metadata["checkpoint_sha256"]
    assert fingerprint(source/"predictions.csv")==shap_metadata["prediction_sha256"]
    methods = ["MATLAB_MST","equal_weight","entropy"]
    config = json.loads((source/"config.json").read_text())
    assert config["sir_beta"]==.1 and config["sir_gamma"]==1 and config["sir_trials"]==10
    assert config["sir_seed_sizes"]==[10,50]
    trials = pd.read_csv(source/"sir_trials.csv")
    checked = pd.read_csv(audit_dir/"sir_trials_verified.csv")
    keys = ["period","method","k","trial"]
    pd.testing.assert_frame_equal(trials[keys+["infected"]].sort_values(keys).reset_index(drop=True),
                                  checked[keys+["infected"]].sort_values(keys).reset_index(drop=True))
    subset = trials[trials.method.isin(methods)].copy()
    for period in (1,2,3):
        for method in methods:
            for k in (10,50):
                values = subset[(subset.period==period)&(subset.method==method)&(subset.k==k)]
                assert set(values.trial)==set(range(10)) and len(values)==10
    out = root/("evaluation_completion_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir()
    subset["trial_seed"] = config["seed"]+subset.trial
    subset.to_csv(out/"simulated_spread_trials.csv",index=False)
    spread = subset.groupby(["period","method","k"]).infected.agg(["mean","std","count"]).reset_index()
    spread.to_csv(out/"simulated_spread_summary.csv",index=False)
    pd.read_csv(audit_dir/"ranking_metrics.csv").to_csv(out/"supplied_SIR_reference_agreement.csv",index=False)
    (out/"simulation_settings.json").write_text(json.dumps(dict(
        beta=.1,gamma=1,trials=10,trial_seeds=list(range(config["seed"],config["seed"]+10)),
        initial_accounts=[10,50],methods=methods,periods=[1,2,3],
        graph="Same true-rumor directed frequency-weighted TargetID->SourceID graph for every method within a period.",
        mechanism="One infectious step then recovery. Each edge of frequency w transmits with probability 1-(1-beta)^w. Each trial samples one live-edge graph shared by every method.",
        verification="Previous full audit regenerated trials exactly; current review checks saved source hashes and exact trial outcomes.",
        original_SIR_reference="Agreement is separate. Original simulator parameters were not supplied."),indent=2))
    for period in (1,2,3):
        destination = out/f"resources_period_{period}.csv"
        subprocess.run([sys.executable,str(Path(__file__).resolve()),"--data-dir",str(args.data_dir.resolve()),
                        "--run-dir",str(source),"--measure-period",str(period),
                        "--measurement-file",str(destination)],check=True)
        print(f"Measured missing phase-specific resources for period {period}.",flush=True)
    resources = pd.concat([pd.read_csv(out/f"resources_period_{p}.csv") for p in (1,2,3)],ignore_index=True)
    resources.to_csv(out/"measured_phase_resources.csv",index=False)
    rows = [
        ("Ranking Precision@K, Recall@K, F1@K","complete",audit_dir/"ranking_metrics.csv","Nine methods, six cutoffs, three cumulative periods; recall divides by 300."),
        ("Common-user Spearman correlation","complete",audit_dir/"spearman.csv","13,819 users; score ties resolved by ascending UserID."),
        ("Entropy differences and wins/ties/losses","complete",audit_dir/"entropy_differences.csv","Every cutoff; exploratory because no primary cutoff was prespecified."),
        ("Classifier metrics and confusion matrices","complete",classifier_dir/"classifier_comparison.csv","Same saved 70/15/15 split; includes fixed 3-neighbor KNN."),
        ("SHAP prediction examples","complete",shap_dir/"examples.csv","Training background; rumor probability; embedding dimensions."),
        ("SHAP similarity consistency","complete",source/"shap_consistency.csv","One nearest-embedding pair; cosine similarity and top-20 overlap."),
        ("False-negative SHAP example","blocked",shap_dir/"category_availability.csv","No false negatives in the saved CNN test predictions."),
        ("Matched independent SIR spread","complete",out/"simulated_spread_summary.csv","Saved verified trials reused; same graph and live-edge draws per trial for each method."),
        ("Graph construction and ranking runtime","complete",out/"measured_phase_resources.csv","New phase-specific wall seconds; original aggregate timing also exists in proposed_full/resources.csv."),
        ("Graph construction and ranking peak memory","complete",out/"measured_phase_resources.csv","Previously combined; missing phase-level sampled RSS measured now in fresh per-period processes."),
        ("Word-level SHAP","blocked",shap_dir/"verification.json","Original words and matching token/GloVe preprocessing unavailable."),
        ("Supplementary chronological split","blocked",source/"config.json","No exact message timestamps; PeriodID permits cumulative-window analysis."),
        ("Reproduction of original SIR simulator","blocked",out/"simulation_settings.json","Original simulation parameters/code unavailable. Separate assumed SIR evaluation is complete."),
    ]
    pd.DataFrame(rows,columns=["evaluation_item","status","result_path","evidence_or_limitation"]).to_csv(out/"evaluation_checklist.csv",index=False)
    (out/"review.json").write_text(json.dumps(dict(
        completed=True,python=platform.python_version(),original_saved_results_reused=True,
        newly_run="Only missing phase-specific construction/ranking runtime and sampled peak RSS.",
        original_run=str(original_source),verified_input_snapshot=str(source),
        already_verified_run=str(audit_dir),classifier_results=str(classifier_dir),shap_results=str(shap_dir),
        missing_after_review=0,blocked_items=4),indent=2))
    print(spread.to_string(index=False))
    print(resources[["period","phase","runtime_seconds","sampled_peak_rss_mib"]].to_string(index=False))
    print("Saved:",out)


if __name__=="__main__":
    main()

