# 🛰️ Near-Earth Objects Hazard Prediction System using Artificial Neural Network (ANN)

## 📌 Project Description

The **Near-Earth Objects (NEO) Hazard Prediction System** is a Deep Learning binary classification project that uses an **Artificial Neural Network (ANN)** to predict whether a Near-Earth Object is **Hazardous or Non-Hazardous** based on its physical and orbital characteristics.

The project involves data analysis, preprocessing, feature engineering, handling class imbalance, ANN model development, model improvement, Optuna hyperparameter optimization, model evaluation, and deployment using Streamlit.

### Why is it useful?

Near-Earth Objects need to be monitored because some objects may potentially pose a risk to Earth.

This project demonstrates how Artificial Neural Networks can be applied to classify potentially hazardous objects and support their identification and monitoring.

---

# 🚀 Live Demo

The final Optuna-based ANN model is integrated into a Streamlit web application.

**Live Application:**

(https://annneohazardoudpredictionproject-annproject123.streamlit.app/)

---

## 🎯 Project Objective

The main objective of this project is to develop an Artificial Neural Network model that can classify Near-Earth Objects into two categories:

- **Hazardous**
- **Non-Hazardous**

The project also aims to:

- Analyze the NEO dataset.
- Perform Exploratory Data Analysis (EDA).
- Perform data preprocessing.
- Handle class imbalance.
- Perform feature engineering.
- Apply numerical feature scaling and categorical encoding.
- Develop a basic ANN model.
- Improve the ANN architecture.
- Perform hyperparameter optimization using Optuna.
- Compare model performance.
- Select the best-performing ANN model.
- Deploy the final model using Streamlit.

---

## 🛠️ Technologies Used

- **Python**
- **Pandas**
- **NumPy**
- **Scikit-learn**
- **TensorFlow**
- **Keras**
- **Optuna**
- **Artificial Neural Network (ANN)**
- **Google Colab**
- **Visual Studio Code**
- **Streamlit**
- **GitHub**
- **Joblib**

---

# 📊 Dataset

The project uses a Near-Earth Object dataset containing information about the physical and orbital characteristics of asteroids.

The target variable used for prediction is:

```text
hazardous
```

The target variable contains two classes:

- `True` → Hazardous
- `False` → Non-Hazardous

### Important Dataset Features

- `est_diameter_min` – Estimated minimum diameter.
- `est_diameter_max` – Estimated maximum diameter.
- `relative_velocity` – Relative velocity of the object.
- `miss_distance` – Distance between the object and Earth.
- `absolute_magnitude` – Absolute magnitude of the object.
- `orbiting_body` – Orbiting body information.
- `sentry_object` – Sentry object indicator.

The columns `id` and `name` were removed because they were not required for model training.

---

## 🔍 Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the dataset and identify important patterns.

The EDA process included:

- Checking dataset shape.
- Checking data types.
- Identifying missing values.
- Checking duplicate values.
- Understanding statistical information.
- Analyzing the target variable.
- Studying feature distributions.
- Exploring relationships between features.
- Understanding class imbalance.

---

## 🧹 Data Preprocessing

The following preprocessing steps were performed:

- Removal of unnecessary columns.
- Separating input features and target variable.
- Checking missing values.
- Handling class imbalance.
- Train-test splitting.
- Numerical feature scaling.
- Categorical feature encoding.
- Feature engineering.
- Preparing transformed data for ANN model training.

### Feature Transformation

**StandardScaler** was used for numerical feature transformation.

**OrdinalEncoder** was used for categorical feature encoding.

A Scikit-learn preprocessing object was saved separately using Joblib so that the same preprocessing could be reused during application deployment.

---

# ⚖️ Handling Class Imbalance

The original dataset was imbalanced, with a significantly larger number of Non-Hazardous objects compared with Hazardous objects.

### Original Class Distribution

| Class | Number of Records |
|---|---:|
| Non-Hazardous | 65,596 |
| Hazardous | 7,072 |

### Downsampling Approach

To reduce the effect of class imbalance:

- All 7,072 Hazardous observations were retained.
- 45,000 Non-Hazardous observations were randomly selected.
- The resulting dataset was shuffled before model training.

### Final Dataset Distribution

| Class | Number of Records |
|---|---:|
| Non-Hazardous | 45,000 |
| Hazardous | 7,072 |
| **Total** | **52,072** |

A random state of 42 was used for reproducibility.

---

## 🎯 Feature Engineering

Feature engineering was performed to create additional meaningful features from the available NEO measurements.

### 1. Average Diameter

```python
avg_diameter = (est_diameter_min + est_diameter_max) / 2
```

### 2. Diameter Range

```python
diameter_range = est_diameter_max - est_diameter_min
```

### 3. Proximity Score

```python
proximity_score = 1 / (miss_distance + 1)
```

### 4. Size Velocity

```python
size_velocity = avg_diameter * relative_velocity
```

### 5. Diameter Ratio

```python
diameter_ratio = est_diameter_max / (est_diameter_min + 1e-10)
```

### 6. Size Miss Distance

```python
size_miss_distance = avg_diameter / (miss_distance + 1)
```

These engineered features were used to prepare the final input features for the ANN model.

---

# 🔄 Overall ANN Workflow

```text
Data Collection
       ↓
Exploratory Data Analysis
       ↓
Data Preprocessing
       ↓
Handling Class Imbalance
       ↓
Train/Test Split
       ↓
Feature Scaling and Encoding
       ↓
Feature Engineering
       ↓
Basic ANN Development
       ↓
Improved ANN Development
       ↓
Optuna Hyperparameter Optimization
       ↓
Best ANN Model Selection
       ↓
Model Evaluation
       ↓
Saving the Trained Model
       ↓
Streamlit Integration
       ↓
Application Deployment
```

---

# 🧠 ANN Model Development

Three ANN experiments were performed to understand the effect of different neural network architectures and optimization techniques on model performance.

The three models are:

1. Basic ANN
2. Improved ANN
3. Best Optuna ANN

## 1. Basic ANN Model

A basic Artificial Neural Network was developed as the initial model for binary classification.

### ANN Architecture

```text
Input Layer
     ↓
Dense Layer (64 Neurons, ReLU)
     ↓
Dense Layer (32 Neurons, ReLU)
     ↓
Dense Layer (16 Neurons, ReLU)
     ↓
Output Layer (1 Neuron, Sigmoid)
```

### Model Configuration

- Optimizer: SGD
- Loss Function: Binary Crossentropy
- Hidden Layer Activation: ReLU
- Output Activation: Sigmoid
- Epochs: 15

The basic ANN was used as the baseline model for further improvements.

## 2. Improved ANN Model

The basic ANN architecture was further experimented with by introducing additional techniques to improve training and generalization.

### Improved ANN Architecture

```text
Input Layer
     ↓
Dense Layer (64 Neurons, ReLU)
     ↓
Batch Normalization
     ↓
Dropout (0.3)
     ↓
Dense Layer (32 Neurons, ReLU)
     ↓
Batch Normalization
     ↓
Dropout (0.2)
     ↓
Dense Layer (16 Neurons, ReLU)
     ↓
Output Layer (1 Neuron, Sigmoid)
```

### Model Configuration

- Optimizer: Adam
- Learning Rate: 0.001
- Loss Function: Binary Crossentropy
- Batch Normalization
- Dropout Regularization
- Early Stopping with patience of 5
- Maximum Epochs: 30
- Batch Size: 32

## 3. Best Optuna ANN Model

Optuna was used for hyperparameter optimization to identify a suitable configuration for the ANN model.

The optimization process explored different combinations of:

- Number of hidden layers.
- Number of neurons.
- Activation functions.
- Optimizers.
- Learning rates.
- Batch sizes.
- Dropout rates.
- Regularization parameters.

### Optuna Optimization Workflow

```text
Define Hyperparameter Search Space
             ↓
Generate Trial
             ↓
Build ANN Architecture
             ↓
Train ANN Model
             ↓
Evaluate Trial Performance
             ↓
Compare Different Trials
             ↓
Select Best Trial
             ↓
Retrieve Best Parameters
             ↓
Build Final ANN Model
             ↓
Evaluate on Test Dataset
```

### Best Hyperparameters

The best hyperparameter combination selected by Optuna was used to build the final ANN model.

The final trained model was saved as:

```text
best_neo_ann_model.keras
```

The saved model was integrated into the Streamlit application.

---

# 📊 ANN Model Performance Comparison

The three ANN experiments were evaluated to understand the effect of architecture improvements and hyperparameter optimization.

### Basic ANN vs Improved ANN

| Evaluation Metric | Basic ANN | Improved ANN |
|---|---:|---:|
| Accuracy | 85.02% | 84.29% |
| Hazardous Precision | 0.74 | 0.73 |
| Hazardous Recall | 0.13 | 0.07 |
| Hazardous F1-Score | 0.23 | 0.12 |
| Loss | 0.3239 | 0.2809 |

The improved ANN achieved a lower loss, while the basic ANN obtained a better hazardous-class F1-score.

### Overall ANN Comparison

| Evaluation Metric | Basic ANN | Improved ANN | Best Optuna ANN |
|---|---:|---:|---:|
| Accuracy | 85.02% | 84.29% | 85.15% |
| Hazardous F1-Score | 0.23 | 0.12 | 0.4643 |

The Best Optuna ANN achieved the strongest recorded hazardous-class F1-score among these experiments.

**Note:** The final Optuna model results shown here should be confirmed against the final Optuna test evaluation. The comparison is meaningful when all three models use the same test dataset and evaluation procedure.

---

# 🏆 Final Best ANN Model

After experimenting with different ANN architectures and performing hyperparameter optimization using Optuna, the **Best Optuna ANN Model** was selected as the final model for deployment.

### Final Model

**Artificial Neural Network (ANN)**

### Hyperparameter Optimization

**Optuna**

### Framework

**TensorFlow / Keras**

### Test Accuracy

**85.15%**

### Hazardous Class F1-Score

**0.4643**

### Saved Model

```text
best_neo_ann_model.keras
```

The final trained ANN model was saved in Keras format and used in the Streamlit application.

---

# 📈 Model Evaluation

The final ANN model was evaluated using the test dataset.

The following evaluation metrics were considered:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report
- Loss

Accuracy measures the overall percentage of correct predictions.

Precision measures how many objects predicted as hazardous were actually hazardous.

Recall measures how many actual hazardous objects were correctly identified.

F1-score balances precision and recall and is particularly important for evaluating the hazardous class in an imbalanced classification problem.

---

# 🌐 Streamlit Deployment

The final Best Optuna ANN model was integrated into a **Streamlit web application**.

The application provides an interactive interface where users can enter Near-Earth Object measurements and generate hazard predictions.

**Live Application:**

https://annneohazardoudpredictionproject-annproject123.streamlit.app/

## 📸 Application Screenshots

### 🛰️ 1. ANN Prediction Dashboard

The dashboard provides an overview of the Near-Earth Object Hazard Prediction System and introduces the application.

![Dashboard Screenshot 1](screenshots/Dashboard1.png)

![Dashboard Screenshot 2](screenshots/Dashboard2.png)

### 🔍 2. Single NEO Prediction

Users can enter the physical and orbital characteristics of a Near-Earth Object to generate an individual prediction.

![Single Prediction Screenshot](screenshots/Single_prediction.png)


### 🔮 3. Prediction Result

The application displays the predicted hazard category along with the hazardous probability.

![Prediction Result Screenshot 1](Screenshots/prediction_result_1.png)

![Prediction Result Screenshot 2](Screenshots/prediction_result_2.png)

### 📂 4. Batch Prediction

Users can upload a CSV file containing multiple Near-Earth Object records and generate predictions for multiple objects.

![Batch Prediction Screenshot 1](screenshots/Batch_prediction1.png)

![Batch Prediction Screenshot 2](screenshots/Batch_prediction2.png)

![Batch Prediction Screenshot 3](screenshots/Batch_prediction3.png)

### 📊 5. Analytics

The analytics section displays prediction-related metrics and visualizations based on batch prediction results.

![Analytics Screenshot 1](screenshots/Analytics1.png)

![Analytics Screenshot 2](screenshots/Analytics2.png)

### 📌 6. About Project

This section provides information about the project, its objectives, workflow, and technologies.

![About Project Screenshot 1](screenshots/About_project1.png)

![About Project Screenshot 2](screenshots/About_project2.png)

![About Project Screenshot 3](screenshots/About_project3.png)

---

# 🔮 Prediction Workflow

The deployed Streamlit application follows this process:

```text
User Enters NEO Information
          ↓
Input Data Preprocessing
          ↓
Feature Scaling and Encoding
          ↓
Feature Engineering
          ↓
Trained Optuna ANN Model
          ↓
Hazard Probability Prediction
          ↓
Classification
          ↓
Hazardous / Non-Hazardous
```

---

# 📁 Project Structure

```text
ann_neo_hazardous_prediction/
│
├── app.py
├── best_neo_ann_model.keras
├── ann_preprocessor.pkl
├── create_preprocessor.py
├── check_data.py
├── requirements.txt
├── .gitignore
├── README.md
│
└── Screenshots/
    ├── dashboard_1.png
    ├── dashboard_2.png
    ├── single_prediction_1.png
    ├── single_prediction_2.png
    ├── prediction_result_1.png
    ├── prediction_result_2.png
    ├── batch_prediction_1.png
    ├── batch_prediction_2.png
    ├── batch_prediction_3.png
    ├── analytics_1.png
    ├── analytics_2.png
    ├── about_project_1.png
    └── about_project_2.png
```

### File Description

| File | Description |
|---|---|
| `app.py` | Streamlit application for NEO hazard prediction |
| `best_neo_ann_model.keras` | Saved final Optuna ANN model |
| `ann_preprocessor.pkl` | Saved preprocessing object |
| `create_preprocessor.py` | Script used to create and save the preprocessing object |
| `check_data.py` | Script used for checking dataset information |
| `requirements.txt` | Required Python libraries |
| `.gitignore` | Specifies files excluded from GitHub |
| `README.md` | Project documentation |
| `Screenshots/` | Contains application screenshots |

The original dataset and intermediate transformed CSV files are excluded from the GitHub repository.

---

# 💻 How to Run the Project Locally

## 1. Clone the Repository

```bash
git clone https://github.com/shreyagoudarigela-maker/ann_neo_hazardoud_prediction_project.git
```

## 2. Open the Project Folder

```bash
cd ann_neo_hazardoud_prediction_project
```

## 3. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

## 4. Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

## 5. Install Required Libraries

```bash
pip install -r requirements.txt
```

## 6. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

# 📌 Key Features

- Near-Earth Object hazard classification.
- Exploratory Data Analysis.
- Data preprocessing.
- Class imbalance handling through downsampling.
- Numerical feature scaling.
- Categorical feature encoding.
- Feature engineering.
- Basic ANN model development.
- Improved ANN model development.
- Batch Normalization and Dropout.
- Optuna hyperparameter optimization.
- Best ANN model selection.
- Model performance comparison.
- Accuracy and F1-score evaluation.
- Saving the trained ANN model.
- Saving the preprocessing pipeline.
- Single-object prediction.
- Batch prediction using CSV files.
- Prediction probability display.
- Interactive analytics dashboard.
- Streamlit web application deployment.

---

# 🎓 Project Information

### Project Type

**Deep Learning Classification Project**

### Problem Type

**Binary Classification**

### Target Variable

```text
hazardous
```

### Target Classes

```text
True  → Hazardous
False → Non-Hazardous
```

### Models Developed

```text
1. Basic ANN
2. Improved ANN
3. Best Optuna ANN
```

### Final Model

```text
Artificial Neural Network (ANN)
```

### Hyperparameter Optimization

```text
Optuna
```

### Framework

```text
TensorFlow / Keras
```

### Test Accuracy

```text
85.15%
```

### Hazardous Class F1-Score

```text
0.4643
```

### Deployment

```text
Streamlit Community Cloud
```

---

## 🚀 Future Improvements

- Improve hazardous-object classification performance.
- Experiment with different ANN architectures.
- Tune the number of hidden layers and neurons.
- Experiment with different activation functions and optimizers.
- Improve the precision and recall of the hazardous class.
- Explore advanced techniques for handling class imbalance.
- Include additional Near-Earth Object features.
- Continuously update the model using newer NEO data.
- Improve the application with additional visualizations and prediction insights.
- Explore more advanced hyperparameter optimization techniques.

---

# 📜 Conclusion

The **Near-Earth Objects Hazard Prediction System using Artificial Neural Network** demonstrates the application of Deep Learning for classifying Near-Earth Objects as hazardous or non-hazardous.

The project involved **EDA, data preprocessing, handling class imbalance, feature engineering, numerical scaling, categorical encoding, ANN model development, model improvement, Optuna hyperparameter optimization, and model evaluation**.

Three ANN experiments were conducted: Basic ANN, Improved ANN, and Best Optuna ANN.

The experiments helped understand the effect of different architectures, optimization techniques, and hyperparameter combinations on model performance.

The final Best Optuna ANN model achieved a test accuracy of **85.15%** and a hazardous-class F1-score of **0.4643**.

The trained model was saved and integrated into a **Streamlit web application**, allowing users to perform individual predictions, upload CSV files for batch predictions, and view prediction analytics.

This project provides practical experience in combining Deep Learning, hyperparameter optimization, model evaluation, and web application deployment into an end-to-end prediction system.

---

# 👩‍💻 Author

**Shreya**

B.Tech in Computer Science and Engineering  
Specialization: Artificial Intelligence and Machine Learning

**LinkedIn:** https://www.linkedin.com/in/shreya-arigela

**GitHub:** https://github.com/shreyagoudarigela-maker/ann_neo_hazardoud_prediction_project.git
