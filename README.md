# Customer Churn Prediction for a Telecommunications Company

## Project Goal

The primary objective of this project is to develop a robust machine learning model to predict customer churn for a telecommunications company. The project focuses not only on achieving high predictive accuracy but also on methodically addressing the challenges posed by imbalanced datasets, justifying the choice of evaluation metrics based on business needs, and comparing the performance of various algorithms. The final output is a strategic analysis that explains how the model serves key business objectives, such as proactively identifying at-risk customers to reduce retention costs.

---

## Methodology

The project follows a structured, step-by-step machine learning workflow:

### 1. Problem Framing & Success Metrics
- **Business Problem:** Translated the business need (reducing customer loss) into a machine learning problem (binary classification).
- **Cost of Errors:** Analyzed the costs of False Positives vs. False Negatives, concluding that failing to identify a churner (a False Negative) is the most costly error.
- **Success Metrics:** Based on the cost analysis, **Recall** was chosen as the primary success metric to minimize False Negatives. Precision was selected as a secondary metric to control costs. The F1-Score and Precision-Recall (PR) Curve were designated as the main tools for evaluating the balance between these metrics.

### 2. Exploratory Data Analysis (EDA)
- **Data Loading & Cleaning:** Loaded the Telco Customer Churn dataset, handled data type inconsistencies (e.g., `TotalCharges`), and addressed missing values.
- **Class Imbalance:** Visualized the target variable (`Churn`) and confirmed a significant class imbalance (73.5% non-churn vs. 26.5% churn).
- **Data Visualization:** Analyzed the relationships between numerical and categorical features and the churn rate, identifying key initial indicators of churn such as short tenure, high monthly charges, month-to-month contracts, and fiber optic internet service.

### 3. Feature Engineering & Preprocessing
- **Feature Creation:** Engineered new, insightful features like `tenure_group` and `monthly_over_tenure_ratio` to capture more complex patterns.
- **Data Transformation:** Converted all categorical features into a numerical format using Label Encoding and One-Hot Encoding.
- **Train-Test Split:** Split the data into training (80%) and testing (20%) sets using a stratified split to maintain the original churn ratio in both sets.
- **Scaling:** Scaled numerical features using `StandardScaler` to prepare the data for algorithms like Logistic Regression. The scaler was fitted *only* on the training data to prevent data leakage.

### 4. Handling Class Imbalance
- **SMOTE (Synthetic Minority Over-sampling Technique):** Applied SMOTE to the **training data only** to correct the class imbalance. This technique generates synthetic samples for the minority class (churners), allowing the model to learn its characteristics more effectively without the risk of overfitting associated with simple oversampling.

### 5. Model Training & Comparison
- **Baseline Model:** A Logistic Regression model was trained on the original, imbalanced data to establish a performance baseline. It achieved a poor Recall of 0.55 for the churn class.
- **Advanced Models:** Three models were trained on the balanced (SMOTE) training data:
    1.  Logistic Regression
    2.  Random Forest Classifier
    3.  Gradient Boosting Classifier
- **Evaluation:** All models were evaluated on the unseen test set. The models trained on SMOTE data showed a dramatic improvement in Recall. The **Gradient Boosting model** was selected as the final model due to its superior and more stable performance on the Precision-Recall Curve (AUC-PR = 0.65).

### 6. Results & Interpretation
- **Final Model Performance:**
    - **Recall: 0.79** (The model successfully identifies 79% of customers who will actually churn).
    - **Precision: 0.52** (When the model predicts a customer will churn, it is correct 52% of the time).
- **Feature Importance:** Analysis of the model's feature importances revealed the top drivers of churn:
    1.  **Contract Type (Month-to-month)**
    2.  **Tenure**
    3.  **Internet Service (Fiber optic)**
- **Business Recommendations:** Based on the model's insights, actionable business strategies were proposed, such as creating targeted incentive programs for month-to-month customers and implementing a proactive onboarding process for new fiber optic subscribers.

---

## How to Run This Project

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    ```
2.  **Install dependencies:**
    Ensure you have Python 3.x installed. The primary libraries used are pandas, scikit-learn, seaborn, matplotlib, and imbalanced-learn. You can install them via pip:
    ```bash
    pip install pandas scikit-learn seaborn matplotlib imbalanced-learn jupyter
    ```
3.  **Download the Data:**
    Download the "Telco Customer Churn" dataset from Kaggle: [https://www.kaggle.com/datasets/blastchar/telco-customer-churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
    Place the `WA_Fn-UseC_-Telco-Customer-Churn.csv` file in the root directory of the project.
    *(Note: The `.gitignore` file is configured to prevent this CSV file from being committed to the repository).*
4.  **Run the Jupyter Notebook:**
    Launch Jupyter Notebook and open the `Customer_Churn_Analysis.ipynb` file to see the complete, step-by-step analysis and model development process. The notebook has been tested and runs from start to finish without errors.
    ```bash
    jupyter notebook Customer_Churn_Analysis.ipynb
    ```
