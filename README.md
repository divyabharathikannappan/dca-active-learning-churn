# dca-active-learning-churn
# Divide-and-Conquer Active Learning for Churn Classification

This repository contains the implementation, experiments, and report for  
**DS8001 – Design of Algorithms and Programming for Massive Data**  
at Toronto Metropolitan University.

The project evaluates **Divide-and-Conquer Active Learning (DCA)** and compares it
against two widely used baselines:

- **Random Sampling**
- **Uncertainty Sampling (Entropy-based)**

Experiments are conducted on an open **Churn Prediction** dataset, and multiple
visualizations are used to analyze the effectiveness of each strategy.

---

## 🚀 Project Summary

Active Learning reduces labeling cost by selecting the most informative samples.
However, **uncertainty sampling can fail early** due to unreliable model confidence.

To address this, the project implements:

### ✔ **Divide-and-Conquer Active Learning (DCA)**
A partition-based sampling strategy that:

- Splits the feature space using a **variance-driven partition tree**  
- Identifies **uncertain regions**  
- Selects representative samples from high-uncertainty regions  

DCA provides **broader exploratory coverage** than uncertainty sampling alone.

---

## 📊 Results Summary

After 150 active learning iterations:

| Method                | Final Accuracy |
|----------------------|----------------|
| Random Sampling      | **0.8020**     |
| DCA (Proposed)       | **0.8120**     |
| Uncertainty Sampling | **0.8285**     |

### Key Findings

- **Uncertainty Sampling performs best**, as expected.
- **DCA consistently outperforms Random Sampling**, validating the region-based strategy.
- **Uncertainty trend plots** show that DCA explores *uncertain regions* rather than single uncertain points.
- **PCA visualization** reveals meaningful geometric partitions created by DCA.

---

## 🖼 Visualizations

### **Learning Curves**
![Learning Curves](learning_curves.png)

### **Smoothed Learning Curves**
![Smoothed Learning Curves](learning_curves_smoothed.png)

### **Accuracy Improvement Over Random Sampling**
![Accuracy Gain](accuracy_gain.png)

### **Uncertainty Trend**
![Uncertainty Trend](uncertainty_trend.png)

### **DCA Partition Regions (PCA Projection)**
![DCA Partitions](dca_partitions.png)

---

## 🧠 Methods Implemented

### **1. Random Sampling**
Uniformly selects unlabeled samples.

### **2. Uncertainty Sampling**
Queries samples with highest predictive entropy from logistic regression.

### **3. Divide-and-Conquer Active Learning (DCA)**
- Builds a **partition tree** based on feature variance  
- Computes region-level uncertainty  
- Queries samples from the most uncertain regions  

---

## 📁 Repository Structure

├── main.py # Main experiment pipeline
├── dca_active_learning.py # DCA region-based sampling implementation
├── partition_tree.py # Partition tree construction
├── uncertainty_sampling.py # Entropy-based uncertainty sampling
├── random_sampling.py # Baseline random sampler
├── churn_preprocessed.csv # Processed dataset
├── learning_curves.png # Generated visualization
├── learning_curves_smoothed.png # Generated visualization
├── accuracy_gain.png # Generated visualization
├── uncertainty_trend.png # Generated visualization
├── dca_partitions.png # Generated visualization


---

## ⚙️ Installation

### 1. Clone the repository
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

pip install -r requirements.txt

### 2. Create environment
pip install -r requirements.txt

### 3. Run the experiment

python main.py --dataset_path churn_preprocessed.csv

This will:
Train the model incrementally
Apply all three AL strategies
Generate and save all visualizations

### 📄 Dataset
The dataset used is Churn_Modelling.csv, available publicly on Kaggle.
The version in this repository is a preprocessed CSV ready for experimentation.

### 🧪 Technologies Used

Python 3.x
NumPy
Pandas
Scikit-Learn
Matplotlib
Seaborn
Logistic Regression
PCA for visualization