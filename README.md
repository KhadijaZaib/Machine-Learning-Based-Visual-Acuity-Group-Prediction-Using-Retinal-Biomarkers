# Machine Learning-Based Visual Acuity Group Prediction Using Retinal Biomarkers

A machine learning-based classification system for predicting Visual Acuity (VA) groups using retinal biomarkers and patient demographic features. The project includes data preprocessing, exploratory data analysis, five classification models, group-based cross-validation, performance comparison, final model evaluation, and a Streamlit-based prediction interface.

## 1. Project Overview

Age-related Macular Degeneration (AMD) is a retinal condition that can affect visual function. This project explores the application of machine learning techniques to classify visual acuity groups using retinal biomarker measurements and patient demographic information.

The system evaluates five machine learning classification algorithms and selects the best-performing model based on Macro F1-Score.

The selected Random Forest classifier is integrated into a Streamlit application for interactive visual acuity group prediction.

## 2. Project Objectives

- Analyze patient demographic information and retinal biomarkers.
- Perform data preprocessing and exploratory data analysis.
- Implement five machine learning classification algorithms.
- Evaluate models using grouped cross-validation.
- Compare model performance using multiple classification metrics.
- Select the best-performing model.
- Evaluate the selected model on an independent test dataset.
- Develop a graphical user interface for predictions.

## 3. Input Features

The final model uses 14 input features:

**Patient Demographic and Clinical Information**
- Days Since Baseline
- Eye
- First Treated Eye
- Gender
- Ethnicity
- Age Group

**Retinal Biomarkers**
- Neurosensory
- Retinal Pigment Epithelium (RPE)
- Intraretinal Fluid (IRF)
- Subretinal Fluid (SRF)
- Subretinal Hyperreflective Material (SHRM)
- Drusenoid PED
- Serous PED
- Fibrovascular PED

## 4. Target Variable

The target variable is `grouped_VA`, consisting of four visual acuity groups:

| Class | Visual Acuity Group |
|---|---|
| 1 | 0–35 |
| 2 | 36–52 |
| 3 | 53–69 |
| 4 | ≥70 |

## 5. Machine Learning Models

Five classification algorithms were implemented:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree
4. Random Forest
5. Support Vector Machine (SVM)

## 6. Model Validation and Selection

Group-based five-fold cross-validation was used during model evaluation.

Patient IDs were used for grouping to prevent observations belonging to the same patient from appearing in both training and validation folds.

Models were compared using:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-Score

Random Forest was selected based on its highest Macro F1-Score among the evaluated models.

## 7. Model Comparison Results

| Model | Accuracy (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) |
|---|---:|---:|---:|---:|
| Random Forest | 56.99 | 46.50 | 45.02 | 43.86 |
| SVM | 56.71 | 46.85 | 42.71 | 41.37 |
| KNN | 48.77 | 40.49 | 40.80 | 40.58 |
| Decision Tree | 47.19 | 39.77 | 40.01 | 39.85 |
| Logistic Regression | 56.11 | 46.14 | 40.65 | 38.38 |

## 8. Final Model Test Performance

The selected Random Forest model was evaluated on a separate held-out test dataset.

| Evaluation Metric | Test Performance |
|---|---:|
| Accuracy | 55.66% |
| Macro Precision | 44.96% |
| Macro Recall | 44.91% |
| Macro F1-Score | 43.43% |

The final test evaluation was performed after model selection and checkpoint saving.

## 9. Graphical User Interface

A Streamlit-based application was developed to provide an interactive prediction interface.

The application allows users to:

- Enter patient demographic information.
- Enter retinal biomarker measurements.
- Generate predicted visual acuity groups.
- View class-wise model-estimated probabilities.
- Reset patient inputs.

The application uses the trained Random Forest model stored in the model checkpoint.

## 10. Technologies Used

- Python 3.12.10
- Pandas
- NumPy
- SciPy
- Scikit-learn 1.6.1
- Joblib 1.6.0
- Streamlit
- Matplotlib / Seaborn
- Git and GitHub
- Git Large File Storage (Git LFS)

## 11. Repository Structure

```text
Machine-Learning-Based-Visual-Acuity-Group-Prediction-Using-Retinal-Biomarkers/
│
├── ML_AMDPROJECT.ipynb
├── app.py
├── requirements.txt
├── Best_Model_Checkpoint.joblib
├── README.md
├── .gitignore
└── .gitattributes
```

## 12. Installation and Execution

### Step 1: Clone the repository

```bash
git clone https://github.com/KhadijaZaib/Machine-Learning-Based-Visual-Acuity-Group-Prediction-Using-Retinal-Biomarkers.git
```

### Step 2: Navigate to the project directory

```bash
cd Machine-Learning-Based-Visual-Acuity-Group-Prediction-Using-Retinal-Biomarkers
```

### Step 3: Install Git LFS

Install Git LFS and initialize it:

```bash
git lfs install
git lfs pull
```

### Step 4: Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the application

```bash
python -m streamlit run app.py
```

Open the local application in your browser:

```text
http://localhost:8501
```

## 13. Limitations

- The model demonstrates moderate classification performance on the held-out test dataset.
- Performance varies across visual acuity classes.
- The application is intended for academic and research purposes.
- Predictions should not be interpreted as clinical diagnoses or used as a substitute for professional ophthalmic assessment.

## 14. Conclusion

This project demonstrates a machine learning-based approach for predicting visual acuity groups using retinal biomarkers and patient demographic features.

Among the five evaluated classification algorithms, Random Forest achieved the highest Macro F1-Score during cross-validation and was selected for final testing and integration into the Streamlit application.

The developed application provides an interactive interface for exploring model-based visual acuity group predictions.

---

**Project:** Machine Learning-Based Visual Acuity Group Prediction Using Retinal Biomarkers

**Repository:** KhadijaZaib / Machine-Learning-Based-Visual-Acuity-Group-Prediction-Using-Retinal-Biomarkers

**Purpose:** Academic and Research Project
