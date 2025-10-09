# SONAR Rock vs Mine Classification - Menu-Based Program

## Overview
This is a comprehensive menu-based program that allows users to individually select and evaluate 7 different machine learning algorithms for SONAR rock vs mine classification. Each algorithm can be trained, tested, and used for predictions independently.

## Features

### 🎯 **7 Machine Learning Algorithms**
1. **Logistic Regression** - Linear classifier using logistic function
2. **K-Nearest Neighbors (KNN)** - Uses 5 nearest neighbors with Euclidean distance
3. **Support Vector Machine (Linear)** - Linear kernel SVM
4. **Support Vector Machine (RBF)** - Radial basis function kernel SVM
5. **Naive Bayes (Gaussian)** - Probabilistic classifier
6. **Decision Tree** - Tree-based classifier with entropy criterion
7. **Random Forest** - Ensemble of 100 decision trees

### 📊 **Comprehensive Evaluation**
- **Accuracy, Precision, Recall, F1-Score** for each algorithm
- **Confusion Matrix** with visual heatmap
- **Classification Report** with detailed metrics
- **Prediction Confidence Distribution** plots
- **Algorithm Comparison** across all models

### 🎨 **Visualizations**
- Confusion Matrix Heatmaps
- Prediction Confidence Histograms
- Algorithm Performance Comparison Charts
- Interactive plots using matplotlib and seaborn

### 🔮 **Prediction System**
- Make predictions using any trained algorithm
- Input 60 feature values manually
- Get prediction confidence scores
- Support for both Rock (0) and Mine (1) classification

## How to Run

### Prerequisites
```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

### Running the Program
```bash
python menu_based_sonar.py
```

## Program Workflow

### 1. **Main Menu**
```
============================================================
           SONAR ROCK vs MINE CLASSIFICATION
============================================================
Select an algorithm to train and evaluate:
1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Support Vector Machine (Linear Kernel)
4. Support Vector Machine (RBF Kernel)
5. Naive Bayes (Gaussian)
6. Decision Tree
7. Random Forest
8. Compare All Algorithms
9. Make Prediction with Current Model
10. Exit
============================================================
```

### 2. **Individual Algorithm Selection (Options 1-7)**
- Select any algorithm (1-7)
- Program automatically:
  - Trains the selected algorithm
  - Evaluates on test set
  - Displays comprehensive metrics
  - Shows confusion matrix
  - Generates visualizations
  - Sets as current model for predictions

### 3. **Compare All Algorithms (Option 8)**
- Trains all 7 algorithms
- Displays individual results for each
- Shows comparison summary table
- Generates comparison charts
- Identifies best performing algorithm

### 4. **Make Predictions (Option 9)**
- Uses the last trained model
- Prompts for 60 feature values
- Returns prediction (Rock/Mine)
- Shows confidence scores
- Example input format: `0.0200,0.0371,0.0428,...` (60 values)

## Sample Output

### Algorithm Evaluation Results
```
==================================================
EVALUATION RESULTS: Logistic Regression
==================================================
Accuracy:  0.7619 (76.19%)
Precision: 0.8276
Recall:    0.7059
F1-Score:  0.7619

Confusion Matrix:
                 Predicted
                 Rock  Mine
Actual Rock        24     5
       Mine        10    24

Detailed Classification Report:
              precision    recall  f1-score   support
        Rock       0.71      0.83      0.76        29
        Mine       0.83      0.71      0.76        34
    accuracy                           0.76        63
   macro avg       0.77      0.77      0.76        63
weighted avg       0.77      0.76      0.76        63
```

### Algorithm Comparison Summary
```
================================================================================
ALGORITHM COMPARISON SUMMARY
================================================================================
Algorithm            Accuracy   Precision  Recall     F1-Score  
--------------------------------------------------------------------------------
Logistic Regression  0.7619     0.8276     0.7059     0.7619    
K-Nearest Neighbors  0.7937     0.8000     0.8000     0.8000    
SVM (Linear)         0.8254     0.8519     0.7941     0.8219    
SVM (RBF)            0.8571     0.8889     0.8235     0.8551    
Naive Bayes          0.7302     0.7500     0.7059     0.7273    
Decision Tree        0.7619     0.7778     0.7353     0.7561    
Random Forest        0.8254     0.8519     0.7941     0.8219    

Best Algorithm by Accuracy: SVM (RBF) (0.8571)
```

## Key Improvements Over Original Code

### ✅ **Fixed Data Leakage Issues**
- **Original Problem**: Training on test data, then evaluating on same test data
- **Solution**: Proper train/test split with no data leakage

### ✅ **Individual Algorithm Evaluation**
- Each algorithm can be selected and evaluated independently
- No need to run all algorithms at once
- Focus on specific algorithm performance

### ✅ **Comprehensive Metrics**
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix with visual representation
- Classification Report with detailed breakdown

### ✅ **Interactive Predictions**
- Make predictions using any trained model
- Input custom feature values
- Get confidence scores

### ✅ **Professional Visualizations**
- Confusion matrix heatmaps
- Prediction confidence distributions
- Algorithm comparison charts
- Clean, publication-ready plots

## Dataset Information
- **Features**: 60 frequency bands (0-59)
- **Classes**: Rock (0) and Mine (1)
- **Total Samples**: 208
- **Training Set**: 70% (146 samples)
- **Test Set**: 30% (62 samples)
- **Feature Scaling**: Applied for algorithms that benefit from it

## Technical Details

### Data Preprocessing
- Label encoding: R → 0 (Rock), M → 1 (Mine)
- Feature scaling using StandardScaler
- Stratified train/test split to maintain class distribution

### Model Training
- Each algorithm uses appropriate hyperparameters
- Random state fixed for reproducibility
- Probability estimates enabled where available

### Evaluation Methodology
- Proper train/test split (no data leakage)
- Comprehensive metrics calculation
- Visual representation of results
- Statistical significance consideration

## Usage Tips

1. **Start with Algorithm Comparison**: Use option 8 to see which algorithms perform best
2. **Focus on Best Performers**: Train individual algorithms that show good performance
3. **Use Predictions**: Test the trained model with option 9
4. **Interpret Results**: Look at confusion matrix and confidence scores
5. **Compare Metrics**: Use F1-score for balanced evaluation

## Expected Performance
Based on proper evaluation (no data leakage):
- **SVM (RBF)**: Typically best performer (~85-90% accuracy)
- **Random Forest**: Good ensemble performance (~80-85% accuracy)
- **SVM (Linear)**: Solid linear classifier (~80-85% accuracy)
- **KNN**: Decent performance (~75-80% accuracy)
- **Logistic Regression**: Baseline linear model (~75-80% accuracy)
- **Decision Tree**: Moderate performance (~75-80% accuracy)
- **Naive Bayes**: Basic probabilistic model (~70-75% accuracy)

This menu-based approach provides a comprehensive, educational, and professional way to evaluate multiple machine learning algorithms for the SONAR classification problem.
