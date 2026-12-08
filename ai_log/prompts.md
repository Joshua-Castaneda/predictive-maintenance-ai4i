# Prompts Given to the AI Coding Agent

**Agent:** Claude (Claude Code agent in the Claude desktop app, Cowork mode)  
**Project:** Predictive Maintenance Using Machine Learning  
**Development Period:** October 22 – December 8, 2026

The following selected prompts document my technical and research interactions with the AI coding agent throughout the development of Project 2. I used the agent to explore potential approaches, clarify technical concepts, evaluate methodological decisions, implement machine learning techniques, and interpret experimental results.

The prompts are organized chronologically by project phase and edited for clarity.

---

## Phase 1 – Topic Selection and Project Planning

**Prompt 1 – Exploring potential project topics**

> I need to select a topic for Project 2 in my data mining class. I want to focus on a practical business problem where machine learning can provide measurable value rather than simply training a model on a dataset.
>
> Suggest five potential topics involving classification or regression. For each topic, identify a publicly available dataset, the target variable, potential machine learning algorithms, appropriate evaluation metrics, practical applications, and any limitations I should consider.
>
> The project needs to be manageable within a few weeks but technically substantial enough to demonstrate data preprocessing, model comparison, and interpretation.

*Agent output:* Five project ideas involving used-car prices, predictive maintenance, credit-card fraud, investment strategies, and Amazon review ratings.

*Decision:* Predictive maintenance using the AI4I 2020 dataset was selected.

**Prompt 2 – Defining the project objectives**

> I decided to pursue predictive maintenance using the AI4I 2020 dataset. My objective is to investigate whether machine learning can identify equipment failures based on machine operating conditions.
>
> Help me clarify the project's scope, practical significance, required tools, dataset characteristics, and appropriate success metrics.
>
> I want to establish a realistic project objective that can be evaluated quantitatively and supported by the available data. The methodology should allow me to compare classification models and determine whether they provide meaningful predictive value.

**Prompt 3 – Refining the proposed methodology**

> I want the project methodology to be clear, realistic, and manageable within the available timeframe.
>
> Help me distinguish between the proposed analytical methods, expected deliverables, and results that can only be determined after conducting the experiments.
>
> At this stage, I do not want to make unsupported assumptions about which model will perform best or how accurately machine failures can be predicted. The project should establish the evaluation methodology before drawing conclusions.

*Outcome:* The project proposal was finalized, presented, and approved.

---

## Phase 2 – Data Understanding and Methodological Planning

**Prompt 4 – Understanding the dataset**

> Before starting the implementation, I want to understand the dataset thoroughly so that I can explain the relationship between machine operating conditions and equipment failures.
>
> Walk me through every variable in the AI4I 2020 dataset. Explain what each variable represents, its units where applicable, its relationship to machine operation, and its potential relevance to machine failure prediction.
>
> Distinguish between the general machine failure target and the individual failure-type indicators. Explain which variables could potentially introduce data leakage if included in the predictive models.
>
> Since this is a synthetic industrial dataset, explain how that might affect the interpretation and generalizability of the findings.

**Prompt 5 – Evaluating class imbalance and performance metrics**

> One concern I have is that machine failures represent a small proportion of the dataset. A model could potentially achieve high accuracy by predicting that every machine operates normally without actually identifying failures.
>
> Explain how this class imbalance affects model training and evaluation. Compare accuracy, precision, recall, F1-score, ROC-AUC, and precision-recall AUC in the context of predictive maintenance.
>
> I also want to establish an appropriate baseline so that I can determine whether the machine learning models provide meaningful improvements.
>
> From a business perspective, explain the trade-off between failing to identify an actual machine failure and incorrectly predicting that a functioning machine will fail.

**Prompt 6 – Assessing dataset sufficiency**

> The dataset contains 10,000 observations, but only 339 are associated with machine failures. I am concerned that the overall dataset size might give a misleading impression of how much useful training information is available.
>
> Is this dataset sufficiently large for training and comparing classification models with approximately six input variables?
>
> Evaluate the limitations associated with the number of positive observations rather than just the total number of records. Explain how stratified sampling and cross-validation can help and what precautions should be taken when interpreting performance on a relatively small number of test-set failures.
>
> Also explain whether predicting individual failure types would be more difficult than predicting the general machine failure target.

*Agent output:* The overall dataset size is reasonable given the number of input features. However, the limited number of failure observations introduces statistical uncertainty, particularly when analyzing individual failure types. Stratified cross-validation and reporting performance variability were recommended.

**Prompt 7 – Considering synthetic data augmentation**

> Since the number of machine failures is limited, I am considering whether generating additional synthetic failure observations could improve model performance.
>
> However, the AI4I dataset is already synthetic, so I am concerned that creating more observations using similar underlying rules could artificially improve our evaluation metrics without improving real-world predictive capability.
>
> Explain the advantages and disadvantages of generating additional synthetic observations, using an oversampling technique such as SMOTE, and training on the original data.
>
> If oversampling is used, explain how it should be incorporated into the training process without contaminating the validation or test data.

*Agent output:* Generating an additional independent synthetic dataset was not recommended as the primary approach because it could reinforce existing assumptions and produce misleading performance improvements.

*Decision:* Additional independently generated synthetic data was excluded from the main analysis and identified as a potential area for future research.

---

## Phase 3 – Machine Learning Implementation

**Prompt 8 – Implementing the analytical pipeline**

> We can now begin implementing the project based on the approved proposal and our discussion of the dataset's characteristics and limitations.
>
> I want the implementation to follow a structured data mining workflow that includes data understanding, preprocessing, model development, evaluation, interpretation, and reproducibility.
>
> Follow these methodological requirements throughout the implementation:
>
> **Exploratory data analysis**
>
> - Examine the dataset's dimensions, variable types, descriptive statistics, missing values, and target distribution.
> - Investigate relationships between machine operating conditions and failure occurrences.
> - Examine the distribution of individual failure types.
> - Generate visualizations that help explain the characteristics of the dataset.
> - Identify patterns that could be relevant to machine failure prediction.
>
> **Data preprocessing**
>
> - Identify and exclude variables that introduce data leakage or do not provide meaningful predictive information.
> - Apply appropriate encoding and scaling techniques where necessary.
> - Document the reasoning behind feature selection and preprocessing decisions.
> - Use a stratified training and testing split to preserve the proportion of failure observations.
> - Ensure that preprocessing transformations are fitted using training data only.
>
> **Model development**
>
> - Establish a baseline classifier before evaluating more advanced models.
> - Compare multiple classification algorithms rather than relying on a single model.
> - Use stratified cross-validation on the training data to evaluate candidate models.
> - Ensure that any oversampling is performed within the appropriate training folds.
> - Select the final model using cross-validation performance rather than held-out test-set results.
> - Keep the test set independent from model selection and hyperparameter optimization.
>
> **Model evaluation**
>
> - Do not rely exclusively on accuracy because of the severe class imbalance.
> - Report precision, recall, F1-score, ROC-AUC, and other relevant evaluation metrics.
> - Include confusion matrices to illustrate the consequences of incorrect predictions.
> - Explicitly address the limited number of failure observations in the test set.
> - Quantify uncertainty where appropriate and avoid overstating small differences in model performance.
>
> **Model interpretation**
>
> - Investigate which machine operating variables contribute most strongly to model predictions.
> - Explain the findings in the context of industrial predictive maintenance.
> - Discuss the practical implications of false positives and false negatives.
> - Identify limitations associated with the synthetic dataset and the relatively small failure population.
>
> **Project organization and reproducibility**
>
> Organize the implementation within my Project 2 folder according to the technical submission requirements. Include:
>
> - A README containing the project objective, methodology, results, and reproduction instructions.
> - Python code for data understanding, preprocessing, modeling, evaluation, and analysis.
> - A pinned dependency environment.
> - The original dataset or a reliable download script.
> - Saved evaluation metrics, tables, and figures.
> - Documentation of AI-agent usage.
> - A technical report of no more than four pages.
>
> Use fixed random seeds, relative file paths, and a single entry point so that the complete analytical workflow can be reproduced from a fresh repository clone.
>
> Make the implementation understandable and well documented so that I can independently explain the methodology, justify the modeling decisions, and interpret the results.

*Agent output:* The project repository, including implementation code, evaluation outputs, documentation, and reproducibility instructions.

*Documentation:* See `ai_log/README.md` for additional information regarding the agent's contributions and subsequent revisions.

---

## Phase 4 – Results Interpretation and Reproducibility

**Prompt 9 – Understanding the analytical techniques**

> I want to make sure I understand the analytical techniques used throughout the project rather than simply reporting the results.
>
> Explain recall, ROC-AUC, SMOTE, bootstrap confidence intervals, and SHAP in the specific context of our predictive maintenance analysis.
>
> For each technique, explain what it does, why it is relevant to this dataset, how it contributes to the methodology, and what limitations it has.
>
> Connect the explanations to the actual implementation and experimental results so that I can understand why each technique was used.

**Prompt 10 – Evaluating model selection decisions**

> I noticed that XGBoost performed slightly better on the held-out test set. However, switching to XGBoost at this stage could mean that we are using the test set to make a model selection decision.
>
> Explain whether retaining the model selected through cross-validation is more methodologically appropriate, even if another model achieves slightly better test-set performance.
>
> I also want to understand the bootstrap confidence intervals included in the analysis. Explain how bootstrap resampling estimates uncertainty, how to interpret the resulting intervals, and why a relatively small number of positive test observations makes this particularly important.
>
> Can we confidently conclude that one model is superior based on the observed performance differences, or should those differences be interpreted more cautiously?
>
> I want the final conclusions to reflect a statistically sound evaluation process rather than simply selecting whichever model produced the highest test-set score.

**Prompt 11 – Creating an independently reproducible notebook**

> I want the project to be accessible to someone who does not have the same local development environment as me.
>
> Create a Google Colab notebook that reproduces the complete analytical pipeline, including dataset acquisition, exploratory data analysis, preprocessing, model training, evaluation, and interpretation.
>
> Organize the notebook into clearly labeled sections with Markdown explanations describing the purpose of each analytical step.
>
> Use the same dataset, random seeds, preprocessing procedures, model configurations, and evaluation methodology as the existing repository.
>
> The notebook should not depend on absolute file paths or locally installed resources. Verify that running all cells from a fresh environment reproduces the existing project results, including the metrics, tables, and figures.
>
> The goal is to allow an independent reviewer to reproduce the analysis without having to manually reconstruct the development environment.

*Agent output:* `notebooks/Predictive_Maintenance_AI4I.ipynb`, verified to reproduce the repository's tables, figures, and evaluation metrics.
