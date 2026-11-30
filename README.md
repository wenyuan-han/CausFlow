# CausFlow

## SCM-constrained Disentanglement and Conditional Flow Matching for Single-Cell Drug Perturbation Prediction

## Overview

CausFlow integrates structural causal model (SCM)-constrained representation learning with conditional flow matching (CFM) for structured single-cell transcriptome reconstruction and drug-response prediction.

The framework combines:

- **SCM-constrained representation learning:** predefined, dataset-specific directed acyclic graphs (DAGs) provide structural priors for latent-factor propagation.
- **Conditional flow matching:** a conditional velocity field is learned for continuous transcriptomic generation.
- **Task-specific evaluation:** transcriptome reconstruction and source-conditioned drug-response prediction are evaluated separately, with distinct inputs and data partitions.

The predefined DAGs encode modeling assumptions rather than experimentally established biological causal mechanisms.

## Model Architecture

<div align="center">

![CausFlow Architecture](img/Overall_architecture_of_CausFlow.png)

**Figure 1. Overall architecture of CausFlow.**

</div>

CausFlow encodes observed gene expression into structured latent representations and propagates latent factors through a predefined structural operator. The resulting representations condition the learned velocity field.

The framework has two task-specific configurations:

| Configuration | Initial state | Conditioning inputs | Output |
| --- | --- | --- | --- |
| Concept-combination reconstruction | Gaussian noise | Observed expression encoded into structured latent factors and relevant biological annotations | Reconstructed expression |
| Source-conditioned drug-response prediction | Untreated source-cell expression | Untreated source cells and requested drug, dose, and cell-line labels | Predicted treated-cell expression |

These configurations address different tasks. Reconstruction of an observed target profile is not evidence of prediction of an unobserved perturbation response.

## Datasets

| Dataset | Evaluation task | Input genes |
| --- | --- | ---: |
| Immune Atlas | Concept-combination reconstruction | 1,000 |
| MERFISH-Brain | Concept-combination reconstruction | 374 |
| Spatiotemporal Liver | Concept-combination reconstruction | 1,000 |
| Limb Development | Concept-combination reconstruction | 1,000 |
| ICI-Response | Concept-combination reconstruction | 1,000 |
| sci-Plex3 | Source-conditioned drug-response prediction | 5,000 |

The five reconstruction benchmarks are trained and evaluated separately. They do not constitute cross-dataset transfer experiments.

For MERFISH-Brain, all 374 measured genes are retained. For the sci-Plex3 benchmark, 5,000 highly variable genes are selected from the core training pool. Dataset-specific preprocessing, split definitions, and structural graph configurations are described in the manuscript and supplementary materials.

## Evaluation Protocols

### 1. Concept-combination reconstruction

- **In-distribution (ID):** test cells are drawn from biological concept combinations observed during training.
- **Out-of-distribution (OOD):** selected concept combinations are excluded from training.
- In both settings, observed test-cell expression is supplied to the encoder and generation starts from Gaussian noise.

Concept-combination OOD reconstruction measures reconstruction under held-out combinations; it is not a drug-response prediction protocol.

### 2. Source-conditioned drug-response prediction

A retrospective sci-Plex3 benchmark evaluates eight drugs across A549, K562, and MCF7 cell lines.

| Setting | Evaluated dose | Conditions | Drug identities |
| --- | ---: | ---: | --- |
| ID | 1 μM | 24 | Observed during training |
| Dose-OOD | 10 μM | 24 | Observed during training |

Cells belonging to the evaluated 10 μM conditions are excluded from core training, while lower-dose observations of the same drugs remain available.

Training uses untreated source cells, treated training cells, and condition labels. At inference, the model receives untreated cells from the training pool and the requested drug, dose, and cell-line labels. Held-out treated-cell expression is not an inference input. The generated profiles are compared with experimentally observed treatment profiles.

The current implementation uses categorical drug embeddings and does not directly support prediction for entirely unseen drug identities.

## Structural Modeling and Training

The structural prior is specified by a fixed, dataset-specific DAG. Latent-factor replacement is followed by propagation through the structural operator. The absence of a direct edge is not interpreted as marginal independence.

The principal structural constraint is introduced through the predefined propagation operator. The SCM structural residual measures consistency with the structural equations and is not interpreted as evidence of causal identification or independent predictive improvement.

Training objectives and hyperparameters are task-specific:

- The reconstruction objective includes flow matching, concept prediction, residual-factor regularization, KL regularization, the SCM structural residual, and velocity sparsity.
- Source-conditioned drug-response prediction uses its separate training objective and source-to-target flow formulation. The reported prediction configuration uses 40 Euler integration steps.

See the manuscript (Sections 2.4–2.7) and supplemental methods for the complete objectives, loss weights, architectural settings, and inference procedures.

## Metrics and Baselines

### Reconstruction

Reconstruction evaluation includes Pearson correlation (PCC), mean squared error (MSE), adjusted Rand index (ARI), normalized mutual information (NMI), and MarkerScore.

### Drug-response prediction

The sci-Plex3 evaluation includes:

- R² of expression means and variances.
- Wasserstein-1 (W1) distance, including evaluation on the top 50 response genes (DEG50).
- Pearson correlation and RMSE of expression changes relative to matched training controls.
- Recall@K and SignedRecall@K.

Comparisons include CPA predictive sampling, scGen-LowerDose, No-change, and same-dose or nearest-lower-dose training-derived reference methods, as appropriate to the evaluation setting.

## Ablation and Statistical Analysis

Matched MERFISH-Brain reconstruction ablations assess the contribution of model components using five independent training seeds (0–4).

Matched sci-Plex3 generator comparisons assess Frozen-CFM, Frozen-DDIM, and Frozen-NonFlow under shared frozen conditioning and equal generator parameter counts.

Reconstruction comparisons use paired Wilcoxon signed-rank tests and Benjamini–Hochberg false discovery rate correction. The sci-Plex3 analyses use drug-level paired comparisons, 10,000 bootstrap resamples, two-sided exact sign-flip tests, and Benjamini–Hochberg correction.

The reconstruction and drug-response experiments assess complementary aspects of the framework; they do not establish an SCM–CFM interaction effect or biological causal identification.

## Selected Results

Under the reported sci-Plex3 dose-OOD protocol:

| Metric | CausFlow |
| --- | ---: |
| DEG50 W1 (lower is better) | 0.06934 |
| Variance R² (higher is better) | 0.86061 |
| Recall@50 (higher is better) | 23.89% |
| Response PCC (higher is better) | 0.37860 |

CausFlow reduced DEG50 W1 by 36.97% relative to CPA predictive sampling (FDR-adjusted q = 0.02344). In the matched generator comparison, Frozen-CFM reduced DEG50 W1 by 38.12% and 30.55% relative to Frozen-DDIM and Frozen-NonFlow, respectively (both q = 0.01875).

Performance varies across metrics and reference methods. scGen-LowerDose achieved higher response PCC and Recall@50, and the nearest-lower-dose reference achieved lower distributional error in the reported comparison. Full results and uncertainty estimates are provided in the manuscript and supplementary materials.

## Scope and Limitations

CausFlow is evaluated for population-level transcriptomic reconstruction and drug-response prediction for observed drug identities at observed or held-out doses. The results do not establish individual-cell counterfactual accuracy, the biological validity of the predefined DAGs, cross-dataset transfer, or generalization to entirely unseen drug identities.

## Code and Data Availability

- [Data repository (Google Drive)](https://drive.google.com/drive/folders/1kBnC7z5DrFzdgGEGcC4HVMjZIxH72LgU?usp=drive_link)
- [CausFlow code repository (GitHub)](https://github.com/wenyuan-han/CausFlow)

The manuscript and supplementary materials describe the experimental protocols and dataset-specific settings.

<!-- Before publication: verify the data link and repository contents; add the actual Zenodo version DOI, archived release, environment setup, data preparation, and reproducible commands corresponding to the released scripts. Replace the architecture image with the final manuscript version if needed. -->

## Citation

CausFlow: SCM-constrained Disentanglement and Conditional Flow Matching for Single-Cell Drug Perturbation Prediction.

<!-- Add the verified author list, publication details, and citation when available. -->
