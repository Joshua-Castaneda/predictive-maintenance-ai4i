# AI-Agent Log

## Overview

- **Agent used:** Claude, the Claude Code agent.
- **Development period:** October 22 – December 8, 2026.
- **Prompts:** See [`prompts.md`](prompts.md). Eleven selected technical and research prompts are organized chronologically by project phase and edited for clarity.
- **Version control:** Every commit made by the agent carries a `Co-Authored-By: Claude` line, allowing its contributions to be identified through the Git history.

The AI coding agent was used as a development and research assistant throughout the project. Its responsibilities included exploring potential analytical approaches, implementing machine learning techniques, generating supporting visualizations, explaining technical concepts, and assisting with documentation.

I directed the project's objectives, reviewed methodological decisions, evaluated the generated outputs, identified inconsistencies, and determined which approaches and results to retain.

## Division of Responsibilities

| Component | My Role | AI Agent's Role |
|---|---|---|
| Topic selection | Selected predictive maintenance and established the project direction | Suggested potential topics, datasets, and evaluation approaches |
| Research objectives | Defined the project scope and reviewed its practical significance | Assisted in refining the research objectives and methodology |
| Data understanding | Reviewed dataset characteristics, questioned data sufficiency, and verified reported statistics | Generated exploratory analysis and explained dataset variables |
| Preprocessing | Reviewed feature selection, class imbalance, and potential data leakage | Implemented data cleaning, feature transformations, and preprocessing pipelines |
| Model development | Reviewed the modeling framework and determined which methodological approaches to retain | Implemented the classification models, imbalance strategies, cross-validation, and threshold optimization |
| Model evaluation | Interpreted results, questioned model selection, and evaluated methodological limitations | Generated performance metrics, confusion matrices, and bootstrap confidence intervals |
| Model interpretation | Reviewed findings and assessed their practical significance | Implemented SHAP analysis and supporting visualizations |
| Reproducibility | Established reproducibility requirements and reviewed consistency | Configured dependencies, random seeds, validation checks, and execution scripts |
| Documentation | Reviewed technical explanations, findings, and conclusions | Assisted with drafting and organizing project documentation |

## What the Agent Produced

| Component | Agent Contribution |
|---|---|
| Research and planning | Initial topic suggestions, dataset explanations, and methodological recommendations |
| Source code | Implementation of `src/` and `run_all.py`, including data acquisition, exploratory analysis, preprocessing, Task A/B/C models, SHAP analysis, and figure generation |
| Environment | Pinned `requirements.txt`, `requirements-lock.txt`, and `.python-version` |
| Documentation | Assistance with `README.md`, `data/README.md`, `report/REPORT.md`, and the AI-agent log |
| Evaluation outputs | Performance tables, confusion matrices, cross-validation results, bootstrap confidence intervals, and model interpretation figures |
| Google Colab | `notebooks/Predictive_Maintenance_AI4I.ipynb`, containing the complete analytical pipeline |

The agent also assisted with presentation materials. This log primarily documents the technical and research aspects of the project.

## Methodological Decisions I Reviewed and Retained

### Model comparison and evaluation

I retained the experimental framework comparing three classification models across three class imbalance strategies. This provided a more comprehensive evaluation than training a single model or relying on a single approach to class imbalance.

The framework includes:

- Stratified cross-validation to preserve the proportion of machine failures across folds.
- Classification threshold optimization using out-of-fold predictions.
- Model selection based exclusively on cross-validation performance.
- Final evaluation using the held-out test set.
- Bootstrap confidence intervals to quantify uncertainty in the reported performance metrics.

### Failure-type classification

I retained the approach of treating each failure type as a separate binary classification problem with repeated cross-validation.

The limited number of observations associated with certain failure types makes reliable evaluation more difficult. Repeated cross-validation provides additional information about performance variability, although it does not eliminate the limitations of the small sample sizes.

### Synthetic data generation

I considered generating additional synthetic observations to address the limited number of machine failures.

However, because the AI4I 2020 dataset is already synthetic, generating additional observations using similar assumptions could reinforce existing patterns and produce misleading improvements in model performance.

I decided not to include an independently generated synthetic dataset in the primary analysis. Instead, this was identified as a potential direction for future research.

### Final model selection

Although XGBoost achieved slightly better performance on the held-out test set, I retained the model originally selected through cross-validation.

Changing the selected model after examining the test results would compromise the independence of the test set and introduce selection bias.

This decision prioritized methodological validity over reporting the highest observed test-set performance.

### Reporting the recall objective

The project's recall objective was achieved during cross-validation, with a recall of 0.80, but was narrowly missed on the held-out test set, with a recall of 0.78.

I retained both results in the final analysis rather than presenting only the more favorable cross-validation outcome. This distinction is important for accurately communicating model performance and generalization.

## Quality Assurance and Corrections

The agent's outputs were reviewed rather than accepted without verification. The review process included checking the original dataset, inspecting numerical results, examining methodological decisions, rendering figures, running code-quality checks, and testing reproducibility.

| Issue Identified | Verification Method | Resolution |
|---|---|---|
| Preliminary target values could be interpreted as completed experimental results | Review of the proposed research methodology and materials | Distinguished planned objectives from actual experimental findings |
| Incorrect product-type distribution of 50% L, 30% M, and 20% H | Independently counting observations in the dataset | Corrected the distribution throughout the project to 60% L, 30% M, and 10% H |
| Initial dataset statistics were based on unverified information because the UCI website was temporarily inaccessible | Downloading the original dataset and recalculating its statistics | Confirmed the reported statistics and implemented SHA-256 checksum verification |
| A hidden byte-order mark in the CSV affected the first column name | Inspection of the raw dataset | Updated CSV ingestion to use `encoding="utf-8-sig"` |
| Original column names contained characters incompatible with XGBoost | Review of library requirements | Standardized all column names using snake_case |
| Individual failure-type indicators introduced potential target leakage in Task A | Review of the relationship between input variables and the prediction target | Excluded all five failure-type indicators from Task A model inputs |
| Figure annotations overlapped titles, legends obstructed data, and some labels displayed incorrectly | Visual inspection of rendered figures | Corrected figure layouts, annotations, legends, and numerical formatting |
| A SHAP figure title suggested that only high power increased failure risk | Comparison of the figure's interpretation against the actual SHAP results | Revised the explanation to reflect that both very low and very high power were associated with increased predicted failure risk |
| An unused import remained in the source code | Static code analysis using `ruff` | Removed the unused import |
| SHAP beeswarm figures changed slightly between executions | Reproducibility testing from a fresh repository clone | Seeded the random jitter used in SHAP visualizations |
| The dependency lock file included a Linux-specific XGBoost GPU package | Review of installation compatibility on Windows | Applied a platform-specific dependency condition |

## My Contributions to the Project

My involvement extended beyond requesting code generation. Throughout the project, I contributed to defining the research problem, evaluating proposed approaches, reviewing the implementation, and interpreting the findings.

My primary contributions included:

- Selecting predictive maintenance as the research topic and establishing the project's scope.
- Defining the practical objective of identifying machine failures using operational data.
- Questioning whether the limited number of failure observations was sufficient for reliable model development.
- Evaluating the potential benefits and risks of generating additional synthetic data.
- Reviewing the effects of class imbalance and the limitations of accuracy as an evaluation metric.
- Reviewing the methodology for potential data leakage.
- Verifying dataset statistics against the original source data.
- Evaluating the appropriateness of stratified cross-validation, threshold optimization, and bootstrap confidence intervals.
- Reviewing generated figures and identifying misleading or inaccurate interpretations.
- Retaining the cross-validation-selected model rather than selecting a model based on test-set performance.
- Ensuring that the reported conclusions acknowledged both the results and limitations of the analysis.
- Establishing requirements for consistent and reproducible execution of the analytical pipeline.

## Reproducibility

Reproducibility was an important requirement throughout the development process. The project was designed so that another researcher could independently execute the analytical pipeline and obtain consistent results.

The implementation includes:

- Fixed random seeds.
- Pinned Python dependencies.
- Relative file paths.
- Dataset integrity verification using SHA-256.
- A single execution entry point through `run_all.py`.
- Saved performance metrics, figures, and analytical outputs.
- Platform-specific dependency handling.
- A standalone Google Colab notebook.

The Google Colab notebook was verified to reproduce the repository's reported metrics, tables, and figures without requiring the original local development environment.

## What I Learned About Working With an AI Coding Agent

This project demonstrated that an AI coding agent can accelerate technical implementation, but its outputs still require methodological oversight, independent verification, and critical evaluation.

The agent was particularly useful for implementing analytical pipelines, troubleshooting technical issues, generating visualizations, and explaining unfamiliar machine learning techniques. However, it could also produce inaccurate dataset statistics, misleading interpretations, and implementation details that required correction.

The effectiveness of the collaboration depended on clearly communicating requirements, questioning assumptions, reviewing generated outputs, and making informed decisions rather than automatically accepting the agent's recommendations.

The project reinforced the importance of understanding the underlying methodology independently of the tools used to implement it.

Additional reflections on the use of the AI coding agent are provided in Section 5 of [`report/REPORT.md`](../report/REPORT.md).
