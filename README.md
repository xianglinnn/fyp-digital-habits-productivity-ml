# Investigating the Influence of Digital Habits on Individual Productivity Using Machine Learning Models

An end-to-end data science project exploring the relationships between digital habits, individual productivity and behavioural patterns through machine learning, interactive analytics and a decision support system.

**Final Year Project | BSc (Hons) Computer Science with a specialism in Data Analytics**  
Asia Pacific University of Technology & Innovation (APU), Malaysia

**Author:** Hong Xiang Lin · [LinkedIn](https://www.linkedin.com/in/hong-xiang-lin/) · [GitHub](https://github.com/xianglinnn)

## Project Overview

Digital activities such as social media usage, frequent notifications and screen time are increasingly integrated into daily life. This project investigates how digital habits and related behavioural and wellbeing variables are associated with individual productivity.

The project combines supervised learning, unsupervised learning, interactive data visualisation and an Intelligent Decision Support System (IDSS). It follows the Cross-Industry Standard Process for Data Mining (CRISP-DM), from problem understanding and data preparation to modelling, evaluation and prototype deployment.

## Key Results

The tuned XGBoost classifier achieved the strongest predictive performance in the final classification experiments:

| Evaluation metric | Test-set result |
| --- | ---: |
| Accuracy | 87.88% |
| Weighted F1-score | 87.86% |
| Weighted multiclass ROC-AUC | 97.01% |

These results represent model performance on the simulated study dataset, not demonstrated performance on real-world populations.

The K-Means clustering analysis identified two exploratory behavioural profiles, distinguished primarily by break frequency. The silhouette score of **0.0702** indicates weak cluster separation; these profiles are exploratory rather than robust population segments.

## Research Objectives

- Explore relationships between digital habits, wellbeing-related variables and individual productivity.
- Develop and evaluate machine learning models for productivity-level classification.
- Identify exploratory behavioural profiles using clustering.
- Examine model feature importance and the contribution of behavioural and non-behavioural predictors.
- Present findings through a Power BI dashboard and an interactive Streamlit IDSS.

## Dataset

The project uses the **Social Media vs Productivity** dataset sourced from Kaggle, consisting of 30,000 records and 19 original attributes.

The simulated dataset includes demographic information, social media usage, notifications, work and sleep habits, stress, burnout, job satisfaction and productivity scores.

The classification target represents productivity levels (Low, Medium and High). The models use prepared and engineered features, including measures relating to digital load and daily balance.

The expected source dataset filename is `social_media_vs_productivity.csv`. If the file is not included in this repository, obtain it from its original Kaggle listing and place it in the project root before running the notebook. The original dataset and any redistributed record-level derivatives remain subject to the dataset's applicable terms and license.

### Dataset Attribution and License

- **Dataset:** Social Media vs Productivity
- **Creator:** Mahdi Mashayekhi
- **Source:** [Kaggle](https://www.kaggle.com/datasets/mahdimashayekhi/social-media-vs-productivity)
- **License:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)

The dataset is used for academic research and non-commercial
portfolio purposes.

Modifications were made during data preprocessing,
transformation and feature engineering.

The original dataset and its adapted versions are distributed
under the CC BY-NC-SA 4.0 license.

## Methodology

| CRISP-DM phase | Project activities |
| --- | --- |
| Business Understanding | Define the research problem, objectives and analytical scope. |
| Data Understanding | Explore the dataset, distributions and relationships between variables. |
| Data Preparation | Clean and transform data, engineer features and prepare modelling inputs. |
| Modelling | Compare classification algorithms, tune models and conduct K-Means clustering experiments. |
| Evaluation | Assess predictive performance, model robustness, feature importance and cluster quality. |
| Deployment | Present results through Power BI and implement the Streamlit IDSS prototype. |

### Classification

The classification experiments included:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- Tuned XGBoost

Models were assessed using classification metrics including accuracy, weighted F1-score, multiclass ROC-AUC and confusion matrices. Additional train/validation/test split experiments were conducted to examine performance stability.

### Behavioural Clustering

K-Means clustering was evaluated using the elbow method and silhouette analysis. The selected two-cluster solution was characterised mainly by lower versus higher break frequency, but the low silhouette score limits confidence in the distinctness of these groups.

### Model Interpretation and Robustness

The analysis examined feature importance and compared the full-feature model against a reduced behavioural-feature model. Perceived productivity and job satisfaction were influential predictors in the full model. Removing these variables reduced predictive performance.

This comparison highlights the importance of predictor availability and potential conceptual overlap with the target when interpreting the model. Feature importance describes predictive contribution within the fitted model; it does not establish causation.

## Project Deliverables

### Power BI Dashboard

The dashboard presents findings in four modules:

- **Executive Overview** — overall productivity and digital habit insights.
- **Behavioural Clusters** — exploratory behavioural profiles and comparisons.
- **Productivity Prediction** — classification performance and predictive insights.
- **Digital Wellbeing / SDG 3** — wellbeing-related findings and their interpretation.

Open `productivity_dashboard.pbix` in Power BI Desktop. If prompted, update the data source paths to point to the corresponding local project files.

#### Executive Overview

![Power BI Executive Overview](screenshots/powerbi-executive-overview.png)

#### Behavioural Clusters

![Power BI Behavioural Clusters](screenshots/powerbi-behavioural-clusters.png)

#### Productivity Prediction

![Power BI Productivity Prediction](screenshots/powerbi-productivity-prediction.png)

#### Digital Wellbeing / SDG 3

![Power BI Digital Wellbeing](screenshots/powerbi-digital-wellbeing.png)

### Streamlit Intelligent Decision Support System

The IDSS is an interactive prototype that provides:

- Real-time productivity-level prediction and class probabilities.
- Interpretation of user inputs and behavioural patterns.
- Rule-based guidance.
- What-if scenario analysis.
- Downloadable results in CSV format.

#### Real-Time Productivity Prediction

![Streamlit Productivity Prediction](screenshots/streamlit-prediction.png)

#### What-If Scenario Analysis

![Streamlit What-If Analysis](screenshots/streamlit-what-if-analysis.png)

### Research Visualisations

The `FYP Output/` folder contains exported research charts, including confusion matrices, productivity-level distributions, clustering evaluation plots, feature importance charts, model comparisons and robustness analysis.

#### XGBoost Confusion Matrix

![XGBoost Confusion Matrix](FYP%20Output/XGBoost%20Confusion%20Matrix.png)

#### Feature Importance — Tuned XGBoost

![Top 15 Feature Importance](FYP%20Output/Top%2015%20Feature%20Importance%20-%20Tuned%20XGBoost%20Model.png)

#### Full-Feature vs Behaviour-Only Model Performance

![Model Performance Comparison](FYP%20Output/Full%20Feature%20Model%20vs%20Behaviour-Only%20Model%20Performance.png)

## Technology Stack

| Area | Tools |
| --- | --- |
| Programming and analysis | Python, pandas, NumPy |
| Machine learning | scikit-learn, XGBoost |
| Visualisation | Matplotlib, Plotly, Power BI |
| Application development | Streamlit |
| Model artefacts | joblib, pickle-based artefacts |
| Spreadsheet support | openpyxl |
| Research environment | Jupyter Notebook, CRISP-DM |

## Repository Structure

```text
fyp-digital-habits-productivity-ml/
├── model_development.ipynb
├── app.py
├── productivity_dashboard.pbix
├── requirements.txt
├── README.md
├── .gitignore
├── final_tuned_xgboost_model.pkl
├── model_features.pkl
├── raw_default_feature_values.pkl
├── streamlit_input_features.pkl
├── label_encoder.pkl
├── classification_scaler.pkl
├── default_feature_values.pkl
├── preprocessing_bundle.pkl
├── social_media_vs_productivity.csv
├── digital_habits_dashboard_dataset.csv
├── feature_importance_tuned_xgboost.csv
├── split_experiment_results.csv
├── top_15_feature_interpretation.csv
└── FYP Output/
```

This structure shows the expected local project files. The original dataset, record-level dashboard data and Power BI file may be omitted from the public repository if redistribution is not permitted.

## Getting Started

### 1. Install the dependencies

Clone or download the repository and open a terminal in the project directory. On Windows:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Use a Python version compatible with the packages specified in `requirements.txt`. The serialized model artefacts may require the same dependency versions used during training.

### 2. Run the Streamlit application

Ensure that the required runtime artefacts listed below remain in the project root, then execute:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed in the terminal.

The application uses pre-trained artefacts; retraining the model is not necessary solely to launch the application. Only load serialized model files from trusted sources.

### 3. Run the Jupyter Notebook

To reproduce the analysis, ensure the required dataset and supporting files are available in the project root.

If Jupyter Notebook is not already installed:

```powershell
.venv\Scripts\python.exe -m pip install notebook
```

Launch Jupyter:

```powershell
.venv\Scripts\python.exe -m notebook
```

Open `model_development.ipynb`, select the project environment if needed and run the cells in order. Review the notebook's export cells before rerunning them, as they may overwrite generated artefacts or results.

### Required Runtime Artefacts

The Streamlit application requires the following files:

- `final_tuned_xgboost_model.pkl`
- `model_features.pkl`
- `raw_default_feature_values.pkl`
- `streamlit_input_features.pkl`
- `label_encoder.pkl`
- `classification_scaler.pkl`
- `default_feature_values.pkl`
- `preprocessing_bundle.pkl`

Keep the runtime artefacts together with the application unless the application's file-loading paths are updated.

### Supporting Data and Results

| File | Purpose |
| --- | --- |
| `social_media_vs_productivity.csv` | Original study dataset. |
| `digital_habits_dashboard_dataset.csv` | Prepared dataset for dashboard analysis. |
| `feature_importance_tuned_xgboost.csv` | Feature importance results for the tuned model. |
| `split_experiment_results.csv` | Results from alternative data split experiments. |
| `top_15_feature_interpretation.csv` | Interpretation of the top-ranked features. |

## Research Limitations and Responsible Use

- The dataset is simulated and may not reflect real-world digital behaviour or productivity.
- The findings show predictive associations, not causal effects.
- The weak separation between behavioural clusters limits their use as distinct population profiles.
- The predictive contribution of perceived productivity and job satisfaction should be interpreted carefully, including their conceptual overlap with the target and availability at prediction time.
- The reduced behavioural-feature model achieved lower performance than the full-feature model.
- Further validation on independent, representative real-world data is needed before practical deployment.

This project is an academic research prototype. Its predictions and rule-based guidance are not intended for medical, clinical or employment decisions, nor should they be interpreted as causal conclusions.

## Acknowledgements

This project was completed at Asia Pacific University of Technology & Innovation (APU), Malaysia, under the supervision of Dr. Murugananthan Velayutham.

The original dataset is credited to the creator of the Social Media vs Productivity dataset on Kaggle. Dataset redistribution, project publication and reuse are subject to applicable permissions.

## Author

**Hong Xiang Lin**  
BSc (Hons) Computer Science with a specialism in Data Analytics

[LinkedIn](https://www.linkedin.com/in/hong-xiang-lin/) · [GitHub](https://github.com/xianglinnn)
