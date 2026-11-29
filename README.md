# Aircraft Engine Remaining Useful Life Prediction — Vanilla RNN vs. LSTM

Comparative sequence regression using NASA C-MAPSS FD001, implemented in PyTorch.

[Open the experiment in Google Colab](https://colab.research.google.com/drive/1wlabDuFlpKBwU3vV_2hBjW1RuHVG0PEA)

> Results in this README are grounded in the supplied 44-page notebook export dated November 29, 2026. Final held-out test results are supplemented by the completed five-seed evaluation screenshot supplied separately. Individual test-seed scores and complete validation training logs are not available in these materials.

## 1. Introduction

Predictive maintenance aims to identify equipment degradation before functional failure. Remaining Useful Life (RUL) estimation formulates this objective as a regression problem: estimate the number of operating cycles remaining before an engine reaches failure, given historical sensor measurements.

This project compares a conventional recurrent neural network (Vanilla RNN) with a Long Short-Term Memory (LSTM) network to investigate whether gated temporal memory provides an advantage in multivariate degradation modelling, and whether that advantage justifies additional computational complexity.

The experiment controls input features, data partitions, sequence length, hidden dimensions, loss function, optimization and evaluation protocols. Equal hidden dimensions do not imply equal parameter counts; the comparison therefore evaluates architectures under a shared configuration rather than a parameter-matched budget.

## 2. Case Description

### 2.1 Problem formulation

For engine `i` observed at cycle `t`, let `x(i,t)` be its 14-dimensional processed sensor vector. A sequence-to-one model receives the most recent `L` observations and estimates a scalar RUL in cycles:

$$X_{i,t}=[x_{i,t-L+1},\ldots,x_{i,t}]\in\mathbb{R}^{L\times14},\qquad \hat y_{i,t}=f_\theta(X_{i,t}).$$

For complete run-to-failure trajectories, the raw target is `failure_cycle - current_cycle`. Training and validation targets are capped at 125 cycles:

$$y_{i,t}=\min(125,T_i-t).$$

The cap reduces the demand to distinguish very high remaining lifetimes during early operation, when degradation signatures may be weak. It produces a piecewise-constant/linear target; it is a modelling assumption rather than a physical failure threshold. Raw labels are retained for separate evaluation, and test endpoint labels are not capped by the window generator.

### 2.2 Experimental objectives

- Compare simple recurrent dynamics against gated memory under common input and training settings.
- Evaluate historical windows of 30, 40 and 50 cycles using validation only.
- Assess sensitivity to random initialization and training order through five seeds.
- Evaluate prediction error, computational cost and asymmetric maintenance-related error penalties.

### 2.3 Workflow

```mermaid
flowchart TD
    A[FD001 Excel workbook] --> B[Wide-to-long transformation and integrity checks]
    B --> C[Engine-level train / validation split and separate test set]
    C --> D[Training-only EDA and feature relevance]
    D --> E[14 selected sensors]
    E --> F[Causal per-engine reference subtraction]
    F --> G[EMA smoothing]
    G --> H[Training-fitted standardization]
    H --> I[Sliding windows and capped training targets]
    I --> J[Vanilla RNN]
    I --> K[LSTM]
    J --> L[Validation-only common window selection]
    K --> L
    L --> M[Repeated training: five seeds]
    M --> N[Validation analysis]
    N --> O[Held-out endpoint evaluation: 100 unseen engines]
```

## 3. Data Description

### 3.1 Dataset and structure

The NASA C-MAPSS FD001 benchmark contains simulated turbofan engine degradation trajectories. The experiment consumes a reformatted workbook named `NASA_FD001_sensor_by_cycle.xlsx` rather than the original space-delimited files. It uses three required sheets: `Train sensors`, `Test sensors`, and `Engine index` (the workbook also contains a `README` sheet).

| Property | Original training partition | Official test partition |
|---|---:|---:|
| Engines | 100 | 100 |
| Engine-cycle observations | 20,631 | 13,096 |
| Transformed columns | 27 | 26 |
| Observed lifetime/history range | 128–362 cycles | 31–303 cycles |
| Missing values after transformation | 0 | 0 |
| Duplicate engine-cycle keys | 0 | 0 |

Each observation contains engine ID, cycle, three operating settings and 21 sensors. The training partition additionally contains RUL. Test endpoint ground truth is obtained from the engine index and matched by engine ID. Training engines run to failure; test histories stop before or at an observation endpoint whose RUL is supplied separately.

### 3.2 Data transformation and partitioning

The wide workbook is melted into `(engine ID, cycle, dimension, value)` records, missing measurement cells outside observed histories are removed, source keys are checked for duplicates, and dimensions are pivoted into columns. Records are sorted by engine and cycle and expected fields are validated.

| Partition | Engines | Observations |
|---|---:|---:|
| Training | 80 | 16,561 |
| Validation | 20 | 4,070 |
| Official test | 100 | 13,096 |

The original training engines are split with `test_size=0.2` and `random_state=42`. Splitting by engine before constructing windows prevents overlapping histories from the same engine entering both training and validation. Official test engines remain a separate partition; numeric engine IDs are local to their respective splits.

### 3.3 Exploratory data analysis and feature selection

Feature relevance is evaluated using training engines and capped labels. The analysis combines complementary evidence rather than applying an automatic deletion threshold.

| Method | Design rationale |
|---|---|
| Lifetime and target distributions | Understand trajectory variability and the concentration of capped labels at 125. |
| Temporal sensor plots | Identify evolving, noisy and constant signals across engines. |
| Descriptive statistics | Identify constant or low-variability inputs using unique counts, variance and range. |
| Pearson and Spearman correlation | Capture linear and monotonic relationships; absolute values allow both positive and negative degradation trends. |
| Mutual information | Detect statistical dependence beyond linear correlation (`n_neighbors=5`). |
| Engine-level temporal Spearman correlation | Examine monotonicity with cycle, directional consistency and variation across engines. |
| Auxiliary Random Forest and grouped permutation | Assess predictive relevance of historical summaries on separate internal engine groups. |

The auxiliary Random Forest uses 30-cycle current value, rolling mean and historical change for each of 17 nonconstant inputs, resulting in 51 derived features. It is trained on 60 engines and evaluated on 20 other engines within the main training partition. Configuration: 100 trees, maximum depth 12, minimum leaf size 5, seed 42. Grouped permutation jointly shuffles the derived columns associated with each original sensor or setting; five repeats are used. This tests the contribution of a feature's representations as a group, rather than treating correlated summaries as separate sensors.

The auxiliary evaluation yields MAE 15.3834, RMSE 20.1390 and R² 0.7682. These are feature-analysis results, **not** a directly comparable held-out benchmark against the recurrent models.

Seven variables are constant: Setting 3 and sensors 01, 05, 10, 16, 18 and 19. Setting 1, Setting 2 and Sensor 06 are also excluded by the documented manual decision, supported by weak associations and temporal evidence. Sensor 06 has two unique values and mutual information 0.0093; Settings 1 and 2 have estimated mutual information 0.0000. Sensor 11 has the highest combined absolute correlation score (0.7416) and mutual information (0.4950) among the candidates.

**Retained features:** sensors `02, 03, 04, 07, 08, 09, 11, 12, 13, 14, 15, 17, 20, 21`.

Feature relevance is specific to FD001 and does not establish physical causality. Correlation and permutation importance may be influenced by redundant sensors; the selected subset is not proven globally optimal.

### 3.4 Causal preprocessing

The preprocessing order is reference subtraction, exponential moving average, then standardization.

**Per-engine reference subtraction.** For each feature, subtract the mean of the first 15 available observations. During cycles 1–14, use the expanding mean through the current cycle; from cycle 15 onward, hold the reference fixed.

$$b_{i,t}=\frac{1}{\min(t,15)}\sum_{k=1}^{\min(t,15)}x_{i,k},\qquad d_{i,t}=x_{i,t}-b_{i,t}.$$

This emphasizes departures from the engine's own initial condition without using future observations. It may also remove useful absolute-level differences or incorporate degradation already present in the reference period.

**Exponential moving average (EMA).** Apply a causal smoother independently per engine and sensor, using `alpha=0.3` and `adjust=False`:

$$m_t=0.3d_t+0.7m_{t-1},\qquad m_1=d_1.$$

EMA reduces short-term noise while retaining longer-term changes. Its trade-off is lag and possible suppression of abrupt changes. The value 0.3 is a fixed experiment setting, not an independently optimized result.

**Standardization.** Fit `StandardScaler` exclusively on processed training rows and reuse its feature means and standard deviations for validation and test:

$$z_t=\frac{m_t-\mu_{train}}{\sigma_{train}}.$$

Standardization prevents differences in sensor units and magnitude from dominating numerical optimization. Neither future engine measurements nor validation/test distribution statistics are needed for these transformations.

### 3.5 Sequence construction

Windows are generated separately within each engine. The target belongs to the final cycle of each input sequence. All candidate lengths use the same eligible endpoints, beginning at cycle 30. For short histories, the earliest available standardized row is repeated on the left until the required length is reached. The same convention is applied in training and evaluation.

| Candidate window | Training tensor | Synthetic validation endpoint tensor |
|---|---|---|
| 30 | `(14241, 30, 14)` | `(20, 30, 14)` |
| 40 | `(14241, 40, 14)` | `(20, 40, 14)` |
| 50 | `(14241, 50, 14)` | `(20, 50, 14)` |

The all-window validation set has 3,490 windows (4,070 observations minus 29 initial cycles per engine). Left padding preserves common evaluation coverage, including test engines with fewer than 50 cycles, although repeated observations are not genuine extra history. No window crosses an engine boundary. Overlapping windows are statistically dependent; 14,241 training windows do not represent 14,241 independent engines.

## 4. Model Architecture and Training Methodology

### 4.1 Vanilla RNN and LSTM

Both models use one unidirectional recurrent layer, 14 input features, 64 hidden units, batch-first tensors and a linear scalar regression head. The last recurrent output `out[:, -1, :]` is passed to `Linear(64, 1)`. There is no output activation in the displayed model definitions.

```text
Input (B, 50, 14)
        |
        +--> nn.RNN(14, 64, nonlinearity='tanh', batch_first=True)
        |          -> (B, 50, 64) -> final timestep (B, 64) -> Linear(64, 1)
        |
        +--> nn.LSTM(14, 64, batch_first=True)
                   -> (B, 50, 64) -> final timestep (B, 64) -> Linear(64, 1)
```

The vanilla RNN recursively updates its hidden state:

$$h_t=\tanh(W_{ih}x_t+b_{ih}+W_{hh}h_{t-1}+b_{hh}),\qquad \hat y=W_oh_L+b_o.$$

This provides a compact temporal baseline but repeated nonlinear state transitions can make learning long-range dependencies difficult through vanishing or exploding gradients.

LSTM introduces input, forget and output gates and a persistent cell state. In compact notation, with separate gate weights and combined biases:

$$i_t=\sigma(W_i[x_t;h_{t-1}]+b_i),\quad f_t=\sigma(W_f[x_t;h_{t-1}]+b_f),$$

$$o_t=\sigma(W_o[x_t;h_{t-1}]+b_o),\quad g_t=\tanh(W_g[x_t;h_{t-1}]+b_g),$$

$$c_t=f_t\odot c_{t-1}+i_t\odot g_t,\qquad h_t=o_t\odot\tanh(c_t).$$

The additive cell-state update provides a pathway for preserving relevant information across cycles. It mitigates, but does not eliminate, long-range learning difficulties.

| Architecture | Recurrent parameters | Regression head | Total |
|---|---:|---:|---:|
| Vanilla RNN | 5,120 | 65 | 5,185 |
| LSTM | 20,480 | 65 | 20,545 |

For input dimension `D=14` and hidden size `H=64`, PyTorch's two bias vectors give RNN recurrent parameters `H(D+H+2)` and LSTM recurrent parameters `4H(D+H+2)`. LSTM has approximately 3.96 times as many total parameters. A single layer and shared hidden size keep the experiment interpretable, but capacity and gating effects cannot be isolated without a parameter-matched experiment.

### 4.2 Hyperparameters

| Setting | Value | Rationale |
|---|---|---|
| Window candidates | 30, 40, 50 | Explore different temporal contexts with common eligible endpoints |
| Selected common window | 50 | Lowest mean capped pseudo-endpoint validation RMSE |
| Hidden size / layers | 64 / 1 | Common, compact recurrent configuration |
| Batch size | 64 | Mini-batch optimization |
| Optimizer | Adam | Adaptive gradient-based parameter updates |
| Learning rate | 0.001 | Fixed shared learning rate |
| Loss | MSE | Penalize large deviations in RUL regression |
| Maximum epochs | 150 | Upper training budget |
| Early stopping patience | 25 | Limit training after validation loss stops improving |
| Minimum improvement | 0 | Retain the lowest observed validation loss |
| Gradient clipping | Global norm 1.0 | Control exploding gradients during BPTT |
| Seeds | 42, 43, 44, 45, 46 | Assess sensitivity to initialization and batch order |
| Observed execution device | CPU | Runtime selected automatically; CUDA supported when available |

These are fixed design settings unless explicitly selected through the documented validation search. They are not claimed to be independently optimal.

### 4.3 Optimization and model selection

The network is trained using backpropagation through time (BPTT) and Adam to minimize:

$$\mathcal L(\theta)=\frac{1}{B}\sum_{j=1}^{B}(\hat y_j-y_j)^2.$$

Each mini-batch performs forward propagation, MSE calculation, gradient reset/backpropagation, global-norm gradient clipping and optimizer update. Training windows are shuffled, validation windows are not. The notebook records losses, gradient norms and epoch durations. Early stopping monitors all-window validation MSE and restores the best checkpoint.

Window selection uses a separate validation summary: one fixed randomly truncated endpoint per validation engine, drawn from cycle 30 through the last observed cycle using seed 42. These pseudo-endpoints typically represent nonzero RUL, unlike the actual run-to-failure endpoint where every target is zero. Their cutoffs remain fixed across window candidates. The mean capped pseudo-endpoint RMSE of the two architectures determines a common window length. Seed-42 checkpoints for the selected length are reused and four more seeds are trained per architecture.

## 5. Performance Analysis

### 5.1 Evaluation metrics and protocols

Let `e = predicted RUL - actual RUL`. Positive error is overestimation of remaining life.

| Metric | Interpretation |
|---|---|
| MAE | Mean absolute prediction error in cycles; lower is better |
| MSE | Mean squared error in cycles squared; lower is better |
| RMSE | Square root of MSE; emphasizes larger errors in cycle units |
| R² | Explained variation relative to the target mean; may be negative |
| NASA Score | Asymmetric exponential penalty; overestimation is penalized more heavily |
| Mean error | Signed prediction bias |
| Overestimation rate | Percentage of predictions exceeding the actual RUL |

The notebook implements the NASA score as:

$$S=\sum_j\begin{cases}\exp(-e_j/13)-1,&e_j<0,\\\exp(e_j/10)-1,&e_j\ge0.\end{cases}$$

This reflects the greater potential risk of predicting more remaining life than is actually available. Compare scores only on the same evaluation population. The score is a benchmark metric, not a certified safety criterion.

Validation is reported for all windows (capped targets), synthetic endpoints (capped and raw targets), and true run-to-failure endpoints (zero targets). Official test evaluation uses one final observed window per engine and its raw endpoint RUL; completed aggregate metrics are reported in Section 5.5. The capped training target may introduce bias for true RUL values above 125.

### 5.2 Sequence-length search (seed 42)

| Window | Model | All-window RMSE | Capped pseudo RMSE | Raw pseudo RMSE | Failure-end RMSE |
|---:|---|---:|---:|---:|---:|
| 30 | RNN | 17.1016 | 22.7385 | 32.0602 | 9.7505 |
| 30 | LSTM | 17.5065 | 21.9801 | 33.2445 | 11.1556 |
| 40 | RNN | 16.8970 | 22.7168 | 31.9274 | 10.4677 |
| 40 | LSTM | 16.4954 | 21.8377 | 31.1160 | 9.5300 |
| 50 | RNN | 17.1183 | 21.9382 | 31.6268 | 9.0207 |
| 50 | LSTM | 15.3367 | 22.3954 | 30.6171 | 9.0258 |

| Window | Mean capped pseudo-endpoint RMSE |
|---:|---:|
| 30 | 22.3593 |
| 40 | 22.2773 |
| 50 | **22.1668** |

The shared 50-cycle window minimizes the selection criterion, calculated as the arithmetic mean of the two model RMSE values. The differences are small, and individual architectures prefer different lengths under this criterion. The result supports the chosen common comparison setting, not universal optimality of 50 cycles.

### 5.3 Repeated-seed results at length 50

The following values are best all-window validation MSE and CPU training times transcribed from the visible training logs. The final LSTM seed-46 log is cut off in the PDF.

| Seed | RNN best MSE | LSTM best MSE | RNN time (s) | LSTM time (s) |
|---:|---:|---:|---:|---:|
| 42 | 293.0354 | 235.2139 | 162.47 | 295.92 |
| 43 | 284.1676 | 253.6570 | 147.18 | 265.38 |
| 44 | 282.5851 | 239.6188 | 149.80 | 322.51 |
| 45 | 280.1462 | 240.7818 | 145.90 | 284.41 |
| 46 | 285.5903 | Not visible | 156.64 | Not visible |

For the four matched seeds with complete logs, the mean of per-run validation RMSE values is approximately 16.881 cycles (RNN) versus 15.565 cycles (LSTM), calculated by taking the square root of each best MSE before averaging. Sample standard deviations are approximately 0.166 and 0.253 cycles respectively. This is a partial descriptive comparison, not the final five-seed result or a statistical significance test.

### 5.4 Interpretation and trade-offs

At seed 42 and length 50, LSTM reduces all-window validation RMSE from 17.1183 to 15.3367 (approximately 10.4%), but RNN achieves lower capped pseudo-endpoint RMSE (21.9382 versus 22.3954). LSTM is therefore not uniformly superior across protocols. The raw endpoint errors are larger than capped endpoint errors, which is consistent with the difficulty of predicting high RUL after training on capped targets; this observation alone does not isolate the cap's causal effect.

The LSTM has 3.96 times the parameters and takes about 1.82 times the CPU training time at seed 42. Its lower all-window errors are consistent with the potential advantages of gated temporal modelling, but the experiment does not isolate gating from additional capacity. Training time is hardware- and execution-dependent and is not an inference-latency benchmark.

### 5.5 Final held-out test evaluation (100 unseen engines)

The final evaluation uses the locked 50-cycle window and all five checkpoints per architecture, without tuning on test labels. Each of the 100 official test engines contributes exactly one prediction at its last observed cycle. Targets are the **uncapped** endpoint RUL from the workbook's Engine index. Short histories are left-padded using the earliest available processed observation. Report each seed separately and aggregate metrics as mean ± sample standard deviation across seeds; this is not an ensemble prediction.

The completed evaluation reports **7 padded test engines out of 100**. All values below are mean ± standard deviation across five random seeds (42–46), not ensemble scores. Bold indicates the more favorable mean for each metric; signed bias is compared by distance from zero.

| Metric | Vanilla RNN | LSTM |
|---|---:|---:|
| MAE (cycles) ↓ | 13.5238 ± 0.5052 | **13.2710 ± 0.5909** |
| RMSE (cycles) ↓ | 18.0463 ± 0.8989 | **17.4886 ± 0.6062** |
| R² ↑ | 0.8110 ± 0.0186 | **0.8227 ± 0.0123** |
| NASA Score ↓ | **617.6542 ± 131.3621** | 711.9479 ± 117.0127 |
| Mean error (cycles; closer to zero) | -2.1814 ± 0.9111 | **-0.2252 ± 1.2005** |
| Overestimation rate (%) ↓ | **42.2 ± 3.0332** | 48.4 ± 2.9665 |
| Capped RMSE (cycles) ↓ | 16.7950 ± 1.1107 | **16.6177 ± 0.7076** |

#### Interpretation of final test performance

- **Predictive accuracy:** LSTM reduces mean RMSE by 0.5577 cycles (3.09%) and MAE by 0.2528 cycles (1.87%) relative to Vanilla RNN. Its mean R² increases by 0.0117, indicating better squared-error performance relative to the target-mean baseline.
- **Consistency:** LSTM has lower across-seed standard deviations for RMSE, R² and capped RMSE, although not for every metric. These are descriptive results, not confidence intervals or evidence of statistical significance.
- **Asymmetric maintenance risk:** Vanilla RNN achieves a 13.24% lower NASA Score relative to LSTM and a 6.2 percentage-point lower overestimation rate. Its more negative mean error indicates a tendency toward conservative RUL estimates. LSTM is nearly unbiased on average, but near-zero bias does not guarantee fewer costly overestimates.
- **Model selection:** LSTM is preferable if symmetric prediction accuracy is the primary objective. Vanilla RNN is a competitive alternative if asymmetric error penalties and computational cost are prioritized. Neither model is validated for operational maintenance decisions.

The screenshot does not report MSE or individual seed results. Mean and standard deviation of MSE are therefore not presented as observed values. The auxiliary Random Forest R² of 0.7682 belongs to a separate feature-analysis protocol and is not directly comparable with these official test scores.

#### Coefficient of determination (R²)

$$R^2=1-\frac{\sum_{i=1}^{n}(y_i-\hat y_i)^2}{\sum_{i=1}^{n}(y_i-\bar y)^2}.$$

R² measures squared-error improvement relative to a constant prediction equal to the observed target mean. A value of 1 indicates perfect predictions, 0 indicates equal squared error to that reference, and a negative value indicates worse performance. R² is not classification accuracy. At run-to-failure endpoints all validation targets are zero, making R² mathematically undefined; report it on nonconstant targets instead. On the same test targets, lower RMSE implies higher R² for individual runs.

#### Reproduce and display the final evaluation

Run this cell after the five-seed training loop has populated `run_weights`. It restores existing checkpoints rather than retraining, uses the notebook's preprocessing and metric functions, and exports the complete per-seed and aggregate tables. No prediction clipping is added.

```python
import pandas as pd
import numpy as np

final_test = make_windows(
    revised_frames[2], REVISED_FEATURES, SELECTED_LENGTH, mode="last"
)
assert len(final_test[0]) == 100
assert final_test[2]["engine_id"].is_unique
assert set(final_test[2]["engine_id"]) == set(test_rul["engine_id"])

rows = []
for name, model_class in MODEL_CLASSES.items():
    for seed in SEEDS:
        model = model_class(
            len(REVISED_FEATURES), HIDDEN_SIZE, NUM_LAYERS
        ).to(DEVICE)
        model.load_state_dict(run_weights[(name, seed)])
        pred, target = predict_model(model, loader_from(final_test))
        metrics = evaluate_predictions(
            np.asarray(target).reshape(-1),
            np.asarray(pred).reshape(-1), name
        )
        rows.append({**metrics, "Seed": seed})

final_results = pd.DataFrame(rows)
metric_cols = ["MAE", "MSE", "RMSE", "R2", "NASA_Score",
               "Mean_Error", "Overestimation_Rate"]
final_summary = final_results.groupby("Model")[metric_cols].agg(["mean", "std"])
display(final_results.round(4))
display(final_summary.round(4))
final_results.to_csv("final_test_results.csv", index=False)
final_summary.to_csv("final_test_summary.csv")
```

The optional reproduction cell above was documented from the PDF-era implementation and has not been independently executed against the completed notebook. The reported results are transcribed from the final screenshot. Do not select a checkpoint using test scores.

### 5.6 Limitations and next steps

- Only FD001 simulated degradation is investigated; no operational fleet validation is demonstrated.
- Validation uses 20 engines and one fixed pseudo-endpoint per engine; the selected length may be sensitive to this sample.
- Repeated seeds use the same engine split, so variation across splits is not measured.
- Reference subtraction, EMA, feature removal and capping are combined; their separate contributions require ablation experiments.
- Equal hidden dimensions do not control parameter count; parameter-matched RNN/LSTM comparisons would help isolate memory architecture effects.
- The regression head is unconstrained; negative predictions are possible in principle. Any output clipping policy must be explicitly evaluated.
- The final test aggregate is available, but individual seed-level test predictions and completed learning curves are not supplied. Statistical significance, per-engine error patterns and deployment readiness cannot be established from the aggregate alone.

## 6. Reproduction

Use the linked Colab notebook (`NASA_RNN_LSTM_Final.ipynb`) or download it and run it in a local Jupyter environment. The following installation command lists the principal dependencies used in the experiment, not a verified lockfile:

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn torch openpyxl tqdm
```

Place `NASA_FD001_sensor_by_cycle.xlsx` in the working directory or `data/`, or set the `NASA_DATA_PATH` environment variable to its location. Colab can prompt for workbook upload if none of the configured paths exists. Run notebook cells sequentially from configuration through EDA, preprocessing, model definition, training and evaluation. Keep the official test labels outside feature selection and hyperparameter selection. A fresh run may differ slightly with software versions or hardware; the PDF does not expose a pinned environment.

## 7. Conclusion

On 100 unseen NASA C-MAPSS FD001 engines, LSTM achieved better average predictive accuracy than Vanilla RNN, with RMSE of 17.4886 versus 18.0463 cycles and R² of 0.8227 versus 0.8110 across five seeds. However, Vanilla RNN achieved a lower NASA Score (617.6542 versus 711.9479) and overestimation rate (42.2% versus 48.4%), while requiring fewer parameters and less training time. These findings demonstrate a trade-off between predictive accuracy, asymmetric maintenance-related error penalties and computational efficiency. LSTM is the stronger model for symmetric regression metrics in this experiment, whereas Vanilla RNN remains a competitive alternative when conservative predictions and computational cost are prioritized.

## References and implementation context

- NASA C-MAPSS FD001 turbofan degradation benchmark (dataset used in the notebook).
- PyTorch recurrent modules: `nn.RNN`, `nn.LSTM`, `nn.Linear`, `nn.MSELoss` and `torch.optim.Adam`.
- scikit-learn: `StandardScaler`, `mutual_info_regression`, `RandomForestRegressor` and regression metrics.
- Source of final held-out results: completed evaluation screenshot supplied November 29, 2026 (five-seed mean and standard deviation; seven padded engines).
- Source of methodology and validation results: supplied `rnn_lstm.pdf`, pp. 1–44; architecture pp. 36–38, preprocessing pp. 33–36, training and visible results pp. 39–44.
