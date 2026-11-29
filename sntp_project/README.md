# SNTP Reference Reproduction & Temporal-Graph Extension

## How to Run the Project

All commands below should be run from inside the `sntp_project` directory (`cd sntp_project`).

### 1. Environment & Dataset Setup
- **Dataset:** Ensure `Covid_Twitter_Data.mat` is located at `..\FakeNews_n_InfluentialNodesDetector-main\data\Covid_Twitter_Data.mat`.
- **Python Environment:** Use the project virtual environment (`.\.venv\Scripts\python.exe`, Python 3.13) or create a new one and install dependencies:

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Run Unit Tests
Verify the reference reproduction, hybrid pooling, entropy weighting, temporal GCN-GRU, 5-feature composite, and paired SIR simulation:

```powershell
& .\.venv\Scripts\python.exe -m unittest test_reference.py test_proposed.py -v
```

### 3. Run the Proposed Pipeline (Full & Smoke)
- **Smoke test** (fast verification on a 400-message subset, outputs to `outputs\proposed_smoke\`):

```powershell
& .\.venv\Scripts\python.exe .\proposed_experiment.py --data-dir ..\FakeNews_n_InfluentialNodesDetector-main\data --smoke
```

- **Full experiment** (stratified 70/15/15 split, 1D-CNN + 4 baselines, Permutation SHAP, Entropy, 5-Feature Composite, Temporal GCN-GRU, and paired SIR diffusion; outputs to `outputs\proposed_full\`):

```powershell
& .\.venv\Scripts\python.exe .\proposed_experiment.py --data-dir ..\FakeNews_n_InfluentialNodesDetector-main\data
```

- **Regenerate summary figures & audit checks:**

```powershell
& .\.venv\Scripts\python.exe .\summarize_proposed.py .\outputs\proposed_full
```

### 4. Run the Base-Paper 5-Fold Reproduction
Reproduce the original MATLAB 5-fold CV and undirected MST ranking (`outputs\full\` or `outputs\smoke\`):

```powershell
.\run_smoke.ps1
.\run_full.ps1
```

### 5. Rebuild the Presentation Slides
Regenerate `presentation.pptx` (18 slides) from the latest figures in `overleaf_paper\figures\`:

```powershell
& .\.venv\Scripts\python.exe .\build_presentation.py
```

### 6. Project Deliverables
- **Results:** `outputs\proposed_full\` (`classification_metrics.csv`, `ranking_metrics.csv`, `sir_summary.csv`, `*.png`)
- **Overleaf Paper:** `overleaf_paper\main.tex`, `overleaf_paper\references.bib`, `overleaf_paper\figures\`, and `overleaf_paper.zip`
- **Presentation:** `presentation.pptx`

---

## Full-data evaluation completeness review

From inside sntp_project, review existing verified outputs and measure the missing phase-specific resource usage with:

```powershell
& .\.venv\Scripts\python.exe .\review_evaluations.py --data-dir ..\FakeNews_n_InfluentialNodesDetector-main\data --run-dir .\outputs\proposed_full
```

The completed review writes a new outputs/evaluation_completion_TIMESTAMP folder. It checks previously verified run hashes, reuses the saved ranking/classifier/SHAP/SIR results, and executes only graph construction and all nine rankings to measure phase-level resources. Each period runs in a fresh Python process. The new measured_phase_resources.csv stores wall seconds, sampled absolute RSS in bytes and MiB, phase-start RSS and sampled increase, 10 ms sampling interval and measurement descriptions. The measurements exclude input loading and CSV writing. Peak RSS includes imported libraries and loaded data and may miss shorter memory spikes.

The review first creates an audited input copy in outputs/review_inputs_TIMESTAMP. If Windows denies reading an existing result file, it searches the saved run archives and prior audit copy for bytes with the exact audited SHA-256. snapshot_sources.csv records each file's source. Readable changed files still fail verification. This handles an open-file lock without accepting different result content or requiring file permissions to be changed.

evaluation_checklist.csv marks evaluation items complete or blocked and gives their result paths. simulated_spread_trials.csv and simulated_spread_summary.csv retain matched MST/equal/entropy trials separately from supplied_SIR_reference_agreement.csv. simulation_settings.json records beta=0.1, gamma=1, ten trials with seeds 42 through 51, and starting-set sizes 10 and 50. Existing classifiers and SHAP are not rerun. Word-level explanations, exact chronological tests and reproduction of the unknown original SIR settings remain limited by unavailable input fields. An FN explanation is unavailable when the saved CNN has no false negatives.

## Individual held-out SHAP examples

From inside sntp_project, export one explanation for each available TP/TN/FP/FN category with this command:

```powershell
& .\.venv\Scripts\python.exe .\export_shap_examples.py --data-dir ..\FakeNews_n_InfluentialNodesDetector-main\data --run-dir .\outputs\proposed_full --seed 42
```

The exporter verifies the trained CNN against saved test scores, checks that the background IDs belong to training data, and prefers valid existing SHAP explanations. It generates missing explanations with seeded permutation SHAP. Each execution writes a new outputs/shap_examples_TIMESTAMP folder containing examples.csv, category_availability.csv, full shap_values.csv, background IDs/vectors, verification.json and one plot per available category. Plot features are GloVe embedding dimensions, and the explained output is CNN rumor probability. The completed seed-42 export selected TP MessageID 5184, TN 13657 and FP 11725. There are no false negatives among the saved CNN test predictions, so no FN example is available. These three explanations reused verified SHAP values.

## Classifiers with fixed 3-neighbor KNN

The proposed experiment's validation search selected 5-neighbor KNN. To compare the requested fixed 3-neighbor model with the four verified saved classifiers, run this from inside sntp_project:

```powershell
& .\.venv\Scripts\python.exe .\evaluate_classifiers.py --data-dir ..\FakeNews_n_InfluentialNodesDetector-main\data --run-dir .\outputs\proposed_full
```

The command validates the shared saved seed-42 70/15/15 split, real labels and saved metrics, verifies CNN checkpoint probabilities, reuses CNN/LR/RF/polynomial-SVM test predictions and fits fixed k=3 using training data only. It creates a separate outputs/classifier_comparison_TIMESTAMP folder with classifier_comparison.csv, test_predictions.csv, the split, verification.json and a PNG plus CSV confusion matrix for each model. The prior five-fold and proposed experiment outputs remain separately identifiable. The completed comparison is outputs/classifier_comparison_20261126_221102_582840. CNN had the highest macro-F1, 0.99711749. Fixed 3-neighbor KNN accuracy was 0.85128205 and macro-F1 was 0.83972474. Full-precision measured scores are in the comparison CSV.

## Verify saved experiments and compare every cutoff

From inside sntp_project, this command reads the existing full proposed run and real data, verifies saved classification/SHAP outputs, reconstructs all graph indicators and rankings, checks paired SIR trials, and writes a new timestamped evaluation folder. It does not retrain classifiers.

```powershell
& .\.venv\Scripts\python.exe .\evaluate_saved.py --data-dir ..\FakeNews_n_InfluentialNodesDetector-main\data --run-dir .\outputs\proposed_full
```

The completed audit is in outputs/evaluation_20261126_213759_556081. evaluation_report.html contains every method and cutoff, entropy differences in percentage points, win/tie/loss counts, Spearman correlations, simulated spread, classification and audit limitations. The CSV equivalents are ranking_metrics.csv, entropy_differences.csv, entropy_win_tie_loss.csv, spearman.csv, sir_summary.csv and classification_metrics.csv. precision_all_methods.png, recall_all_methods.png and entropy_differences.png visualize ranking comparisons. New GloVe embedding-dimension SHAP plots are in shap_examples.png. All cutoffs are exploratory because the PDF and saved configuration specify no pre-run primary metric/cutoff.

resources.csv retains the original measured construction and combined ranking runtime and absolute sampled process peak RSS. audit_resources.csv records the new verification measurements separately. evaluation_audit.json and provenance.csv document checks and source hashes. Classifier preprocessing and model selection were checked in the source and saved selection records. The saved CNN checkpoint also reproduced its test probabilities. Classical fitted model objects were not saved, so their original training provenance cannot be independently reconstructed from serialized models.
+
## Literature-review proposed experiment

The implemented extension follows methodology V and evaluation V.E–F in Literature_Review (1).pdf. Its outputs are separate from the released five-fold experiment. Tested with Python 3.13.17 on CPU. Install requirements.txt using this project's .venv interpreter. SHAP, NetworkX, psutil and pandas are additional dependencies.

From inside sntp_project, run the proposed smoke test with one command.

~~~powershell
& .\.venv\Scripts\python.exe .\proposed_experiment.py --data-dir ..\FakeNews_n_InfluentialNodesDetector-main\data --smoke
~~~

Run the proposed full experiment with one command.

~~~powershell
& .\.venv\Scripts\python.exe .\proposed_experiment.py --data-dir ..\FakeNews_n_InfluentialNodesDetector-main\data
~~~

The original reproduction remains available through run_experiment.py and run_smoke.ps1 / run_full.ps1. Its full five-fold results are in outputs/full. The proposed results are in outputs/proposed_smoke and outputs/proposed_full. Every successful run also retains an archive under outputs/runs. The completion message gives the authoritative path when old files are locked. To audit or regenerate summary figures, run the following.

~~~powershell
& .\.venv\Scripts\python.exe .\summarize_proposed.py .\outputs\proposed_full
~~~

### Classification protocol

A fixed stratified seed-42 split allocates 10,010 messages for training, 2,145 for validation and 2,145 for testing in the full run. Smoke uses a 400-message stratified subset split in the same proportions. splits.csv saves original one-based MessageIDs. The baseline data contains 8,395 authentic and 5,905 rumor labels. The loader validates the released shapes, integer bounds and complete SIR permutation.

The CNN reuses the released three convolution blocks and independent unconstrained hybrid pooling scalars. It trains for at most eight epochs, selects the best validation macro-F1 checkpoint, and stops after two epochs without improvement. Training batches are shuffled each epoch and include the final partial batch. Adam settings follow the reproduction. These training choices implement validation selection in the literature-review experiment and differ from the released fixed four-epoch reproduction. cnn_validation.csv records validation scores and cnn.pt stores the selected weights.

All five classifiers share the same partitions. Two candidates per classical model are selected solely by validation macro-F1, with the first candidate winning ties. Logistic Regression searches C in [0.1, 1], Random Forest searches minimum leaf size in [1, 2] using 30 trees and 18 features per split, SVM searches C in [0.1, 1] with a cubic kernel (gamma=1, coef0=1), and KNN searches neighbors in [3, 5]. Logistic Regression and SVM use training-fitted StandardScaler. The selected models are evaluated once on the test set, without refitting on validation data. The original fixed 3-neighbor KNN remains in the five-fold reproduction. model_selection.csv records all candidates.

classification_metrics.csv contains accuracy, rumor precision/recall/F1, macro-F1, score-based ROC-AUC and four confusion counts. predictions.csv retains test MessageIDs and scores. confusion_matrices.png and roc.png visualize held-out results. Test predictions are never used to select models or epochs.

### SHAP scope

The released MAT file contains message vectors and labels, with no raw text, token IDs, word sequence or matching GloVe preprocessing. Explanations therefore identify embedding dimensions 1–300. Raw-text cleaning, word-level explanations and token padding cannot be reconstructed from these released vectors.

Permutation SHAP explains the CNN rumor probability with identity link. Eight seed-selected training examples form the saved background in background.csv and shap_background.npy. One test example per TP, TN, FP and FN category is sampled where available, plus the closest distinct test embedding to the first example. SHAP uses a seeded forward/reverse permutation and 601 evaluations per example. These are approximate Shapley estimates. shap_values.csv includes base values and signed contributions. shap_examples.png labels every feature as an embedding dimension.

shap_coverage.csv records missing prediction categories. shap_qualitative.csv records top dimensions and verifies additivity against the predicted probability. shap_consistency.csv reports Euclidean embedding distance, SHAP cosine similarity and top-20 dimension overlap for the first example and its nearest test neighbor. These measurements support qualitative inspection of a small sample. Numerical dimensions have no supplied semantic word mapping. A nearest embedding alone does not establish semantic similarity.

### Account graph and entropy score

Both graph methods filter by true rumor labels and cumulative PeriodID <= 1, <= 2 and <= 3. All 13,819 users are eligible, including isolated users. The original MATLAB main_script.m groups TargetID/SourceID and normalizes repost/reply counts by TargetID. data/README.txt identifies SourceID as the acting retweeter/replier and TargetID as the receiving/original author. The proposed graph uses TargetID -> SourceID as an explicit propagation convention. The released MATLAB graph is undirected.

The proposed directed graph aggregates reply and repost frequency into positive edge weights. Self-interactions are excluded from graph indicators and diffusion, while the reproduced MATLAB edge normalization retains their contribution to target totals. This is a documented graph-definition difference. In-degree and out-degree count distinct neighboring accounts. PageRank uses alpha=0.85 and frequency weights. Betweenness uses inverse frequency as path cost, with 64 seeded source pivots in the full experiment and eight in smoke. This is an approximation chosen for CPU feasibility. The original MST betweenness remains exact for its tree.

Observed reach is the number of distinct directly observed recipient accounts reachable through outgoing edges. It equals out-degree here. The main five-indicator experiment retains this duplication to expose its effect. entropy_no_reach removes the duplicate, and its weights are saved alongside the main weights.

Each indicator uses min-max normalization across the common user set. The entropy equations use epsilon=1e-12 in the column sums, logarithms and divergence normalization. Constant columns receive zero normalized values and zero effective weight. All-constant input produces all-zero influence scores. Equal weighting averages the five normalized indicators. Rankings sort descending score, with ascending one-based UserID breaking ties.

indicators_PERIOD.csv saves raw and normalized features. weights_PERIOD.csv saves entropy, main weights and ablation weights. rankings_PERIOD.csv saves full user orders and scores for the five individual indicators, equal weights, entropy weights, entropy without reach, and the reproduced MATLAB MST method.

### Ranking and diffusion evaluation

ranking_metrics.csv contains all methods, three windows and six K values from 50 to 300. Standard precision is hits/K, recall is hits/300, and F1 is 2*hits/(K+300). The MATLAB recall is six times standard recall, hits/50. Both conventions are retained in the CSV. spearman.csv correlates full ordinal positions over all 13,819 common user IDs with their supplied SIR order, including ascending-ID tie resolution.

sir_trials.csv contains a separate seeded SIR experiment. An infected account stays infectious for one discrete step and then recovers (gamma=1). Each edge of frequency w transmits with probability 1-(1-0.1)^w. Each trial samples one live-edge graph and uses it for every ranking method and both seed-set sizes (10 and 50), giving paired randomness. The trial runs until extinction. Full mode uses ten trials, smoke uses two. sir_summary.csv saves mean, standard deviation and trial count. sir_comparison.png visualizes spread for 50 initial accounts. These simulations use explicit new assumptions because the supplied ranking does not include the original SIR parameters or simulator.

resources.csv measures graph-construction seconds, combined indicator/ranking seconds, total seconds including simulation and output writing, and sampled absolute process peak RSS in bytes (20 ms sampling). Peak memory includes loaded data and the classifier model. It is a per-window process measurement rather than an allocation-only measurement. ranking_winners.csv lists methods tied for best Precision@300. ranking_comparison.png shows all Precision@K curves. verification.json records read-back checks and package versions.

### Scope and interpretation

Exact timestamps are absent, so chronological message splitting and time-respecting propagation reach are unavailable. PeriodID supports only the specified cumulative windows. SIR agreement and newly simulated spread are distinct evaluation criteria, and a method can win one and lose the other. All measured results are retained.

The released executable baselines are RF, polynomial SVM and 3-neighbor KNN, together with its proposed CNN and MST ranking. It does not implement the literature review's DHGAT, LOSS-GAT, residual multimodal attention, MGCL, CDLR, TSFN, M&M-RAG, MRTS, AttGCN-KS or the separate deepfake/text analytics systems. Those papers require other datasets or inputs and are surveyed methods. The released repository provides no executable additional published influence-ranking baselines. The individual indicators and equal-weight score are explicit comparisons added here.

Tests cover hybrid pooling, base graph rules, entropy constants/zero denominators and paired deterministic diffusion. Run test_reference.py and test_proposed.py. summarize_proposed.py checks split separation, classification metrics, full account coverage, entropy score reconstruction and SHAP additivity. This extension evaluates the literature-review proposal without assuming it will improve every metric.

The permutation explainer estimates contributions by forward and reverse feature permutations. Seeded pivot sampling estimates full-graph betweenness from selected source nodes. [SHAP documentation](https://shap.readthedocs.io/en/latest/generated/shap.PermutationExplainer.html), [NetworkX documentation](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.centrality.betweenness_centrality.html)

### Measured full-data results

Both proposed smoke and full CPU runs completed with seed 42. The selected CNN checkpoint was epoch 3. Test accuracy/F1 were CNN 0.997203/0.996622, Logistic Regression 0.795338/0.752397, RF 0.800000/0.759394, SVM 0.813520/0.770379 and KNN 0.847086/0.786458. Full metrics, including precision, recall, macro-F1 and ROC-AUC, are saved in outputs/proposed_full/classification_metrics.csv. The test split has 885 true positives, 1,254 true negatives, six false positives and no false negatives for the CNN. The SHAP category coverage records the absent false-negative category. The selected nearest-example pair had SHAP cosine similarity 0.6348 and top-20 dimension overlap 0.55, showing partial attribution agreement for this pair.

MST had the best supplied-reference Precision@300 in each period, at 0.116667, 0.126667 and 0.076667. Entropy's Precision@300 was zero in all three periods. With 50 initial accounts and ten paired trials, entropy had the largest simulated mean infected count in each period, at 923.9, 2612.5 and 5076.6. The duplicate-reach ablation and all other methods' losses and gains are retained. These results support different conclusions under reference agreement and the explicitly assumed new diffusion model. The supplied reference's original simulator settings are unavailable.


This project runs the two phases of the released MATLAB implementation on CPU. The inputs are the original `Covid_Twitter_Data.mat` and the five-column `transactions.csv` exported from its transaction table. Both are opened read-only. All generated files go under this project's `outputs` directory.

## Run on Windows

The project environment uses 64-bit Python 3.13.17. For a fresh installation, use a Python 3.13 interpreter to create it and install the pinned dependencies.

```powershell
py -3.13 -m venv .\sntp_project\.venv
& .\sntp_project\.venv\Scripts\python.exe -m pip install -r .\sntp_project\requirements.txt
```

Run these commands while the PowerShell prompt is inside the `sntp_project` directory. Your prompt already shows that directory.

This Windows installation blocks direct PowerShell script execution. Use these commands, which apply the bypass only to the launched child process and do not change your system policy:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_smoke.ps1
```

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_full.ps1
```

**Smoke test** (400 stratified messages, one CNN epoch, all four classifiers and all five folds, complete graph phase)

```powershell
& .\.venv\Scripts\python.exe .\run_experiment.py --data-dir ..\FakeNews_n_InfluentialNodesDetector-main\data --smoke
```

**Full experiment** (14,300 messages, four CNN epochs per fold, complete graph phase)

```powershell
& .\.venv\Scripts\python.exe .\run_experiment.py --data-dir ..\FakeNews_n_InfluentialNodesDetector-main\data
```

Use quotes around a data directory with spaces. The default seed is 42 and the default CPU thread count is two. The options are `--seed` and `--threads`. The same interpreter can run `./inspect_data.py --data-dir <directory>` to inspect the inputs or `./test_reference.py -v` to check the pooling, graph and metric conventions.

## Data and folds

The loader checks for 14,300 finite 300-element vectors, one binary label per row, a scalar user count, the full SIR ranking as a permutation of user IDs, 300 distinct valid reference IDs, and 267,798 numeric interaction rows. It checks header names, integer IDs, bounds, and the allowed period and interaction codes. CSV column order can vary. All output message and user IDs remain one-based. The graph looks up a message's label at `labels[MessageID - 1]`.

The four models share one shuffled, stratified five-fold partition of message rows. Each test message receives one out-of-fold prediction from each model. Training, standardization and all parameter updates use the training partition only. Hyperparameters and the epoch count are fixed. The released script passes the test fold to the CNN as validation data. This port evaluates it only after training. The release does not set a seed or ship its fold assignments.

## Classification

| Model | Port of the released settings |
|---|---|
| CNN | Raw 300-by-1 input. Same-padded convolutions with 16, 24 and 32 filters of widths 8, 5 and 3. Each block uses ReLU and hybrid pooling. The head flattens 32 × 38 activations, applies a 100-unit ReLU layer and produces two logits. Cross-entropy computes log-softmax during training. Inference uses softmax. |
| Random Forest | 30 bootstrapped classification trees, Gini splits, minimum leaf size one, 18 randomly sampled features per split (rounded up from the square root of 300). |
| SVM | Per-feature training mean and sample standard deviation, unit scale for constant features. Cubic polynomial kernel `(1 + x·z)^3` and box constraint one. |
| KNN | Three neighbors, raw feature vectors, Euclidean distance and uniform votes. |

Each pooling layer has its own learnable scalar `p` initialized to 0.5. The forward pass uses `p * average + (1 - p) * maximum` directly, so training can move `p` outside [0, 1]. Width and stride are both two. Output lengths are 150, 75 and 38. The final average includes a right-hand zero in its last window. The first convolution pads three positions on the left and four on the right. Adam uses a learning rate of 0.001, batches of 32, and weight decay of 0.0001 on weights and pooling scalars. Biases start at zero and filters and dense weights use Glorot initialization. The training order is shuffled once per fold and a trailing partial training batch is dropped. [MATLAB pooling](https://www.mathworks.com/help/deeplearning/ref/dlarray.avgpool.html) · [training options](https://www.mathworks.com/help/deeplearning/ref/trainingoptions.html) · [TreeBagger](https://www.mathworks.com/help/stats/treebagger.html) · [fitcsvm](https://www.mathworks.com/help/stats/fitcsvm.html)

Metrics pool the held-out predictions from all five folds. The positive class is the original rumor label 1, and 0 means authentic. The CSV contains accuracy, precision, recall, F1, confusion counts, MCC, the release's `CSI = precision + recall - 1`, and two AUCs. For the released ROC, both one-vs-rest curves use hard class predictions and their coordinates are pooled and independently sorted as in `visualizeResults/makeROC.m`. Score-based ROC uses the rumor probability or the SVM decision margin. Accuracy is saved as a fraction.

The CSV also preserves a corner case in the MATLAB helpers. For a model that predicts every message as authentic, standard precision, F1 and scikit-learn MCC are zero. MATLAB's `sens_spec.m` replaces undefined precision and F1 with one, while `csi_mcc.m` leaves its undefined MCC and CSI as NaN. The `released_precision`, `released_f1`, `released_mcc` and `released_csi` columns record those formulas. Library RNGs, numeric kernels, tree splits, nearest-neighbor ties and SVM solvers can produce different predictions from MATLAB.

## Influence ranking

For each cumulative period (1, 1–2, 1–3), the graph uses transactions whose **true** message label is 1. CNN predictions have no role in this phase. The CSV contains period codes, with no exact timestamps. The port groups ordered pairs of (target, source). For each target, it computes repost (Type 1) and reply (Type 2) totals separately. An edge's weight is half the sum of its share of that target's reposts and its share of that target's replies. Each denominator is at least one. The traversal cost is `1 / (weight + 1e-9)`. Reciprocal pairs remain parallel edges in the undirected graph. Self-loops contribute to the totals and are ineligible for the tree.

The MATLAB default runs Prim's algorithm from user 1 and grows a single tree in that connected component. This port retains every original user ID in the output, assigning zero to users outside the root tree. On a positive-cost tree there is one shortest path between each connected pair. For each vertex, the code counts unordered pairs in different branches after removing that vertex. This gives exact, unnormalized weighted betweenness in linear time once the tree is known. Equal centrality scores sort by ascending user ID. Among equal-cost eligible edges the port chooses the smallest ordered pair of undirected endpoints. MathWorks documents no tie rule guaranteeing the same tree, so tied costs can change top-K membership across implementations. If filtering yields zero transactions, the release's random-permutation fallback uses a seeded NumPy generator here. [MATLAB minspantree](https://www.mathworks.com/help/matlab/ref/graph.minspantree.html) · [MATLAB centrality](https://www.mathworks.com/help/matlab/ref/graph.centrality.html)

The six cutoffs are 50, 100, 150, 200, 250 and 300. Let `h` be the intersection count with the first 300 supplied SIR IDs. Precision is `h/K`, standard recall is `h/300`, and standard F1 is `2h/(K+300)`. The release multiplies recall by `300/50 = 6`, giving `h/50`, which can exceed one. Its harmonic mean is `2h/(K+50)` when there are hits. The CSV includes both metric conventions. A zero-hit row has zero standard F1 and undefined released F1, as in the MATLAB expression.

## Saved results

Each successful run writes to `outputs/smoke/` or `outputs/full/`. Rerunning a mode replaces its generated files after training and reporting finish.

Every run is also retained in `outputs/runs/`. If Windows, OneDrive, VS Code, or an image viewer has an older output file open, the experiment finishes and reports the timestamped folder in `outputs/runs/` that contains the complete new result set.

| File | Contents |
|---|---|
| `run.csv` | Mode, seed, versions, threads, folds, epochs and sample counts |
| `predictions.csv` | One row per evaluated message with original ID, label, fold and each model's prediction and rumor score |
| `classification_metrics.csv` | Four pooled out-of-fold summaries |
| `rankings.csv` | All users in rank order, their one-based IDs and betweenness for each period |
| `graph_diagnostics.csv` | Retained transactions, ordered pairs, distinct costs, root-tree sizes, edge and zero-score counts |
| `ranking_metrics.csv` | All 18 period/cutoff combinations with hits, standard metrics and released recall and F1 |
| `classification.png`, `confusion_matrices.png`, `roc.png` | Held-out classification comparisons, class counts and percentages, and the two ROC conventions |
| `ranking.png` | Standard and released graph metrics across all periods and cutoffs |
