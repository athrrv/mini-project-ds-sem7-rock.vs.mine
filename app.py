from flask import Flask, render_template, request, jsonify, send_file
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.preprocessing import StandardScaler
import warnings
import os
warnings.filterwarnings('ignore')

app = Flask(__name__)

class SonarWebClassifier:
    def __init__(self):
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.current_model = None
        self.current_model_name = None
        self.load_data()
        
    def load_data(self):
        """Load and preprocess the SONAR dataset"""
        df = pd.read_csv("Sonar_data.csv", header=None)
        df[60] = df[60].map({"R": 0, "M": 1})
        X = df.drop(columns=60, axis=1)
        y = df[60]
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
    
    def train_model(self, algorithm_name):
        """Train the specified algorithm"""
        if algorithm_name == "logistic_regression":
            self.current_model = LogisticRegression(random_state=42, max_iter=1000)
            self.current_model.fit(self.X_train_scaled, self.y_train)
            self.current_model_name = "Logistic Regression"
            
        elif algorithm_name == "knn":
            self.current_model = KNeighborsClassifier(n_neighbors=5, metric='minkowski', p=2)
            self.current_model.fit(self.X_train_scaled, self.y_train)
            self.current_model_name = "K-Nearest Neighbors"
            
        elif algorithm_name == "svm_linear":
            self.current_model = SVC(kernel='linear', random_state=42, probability=True)
            self.current_model.fit(self.X_train_scaled, self.y_train)
            self.current_model_name = "SVM (Linear)"
            
        elif algorithm_name == "svm_rbf":
            self.current_model = SVC(kernel='rbf', random_state=42, probability=True)
            self.current_model.fit(self.X_train_scaled, self.y_train)
            self.current_model_name = "SVM (RBF)"
            
        elif algorithm_name == "naive_bayes":
            self.current_model = GaussianNB()
            self.current_model.fit(self.X_train_scaled, self.y_train)
            self.current_model_name = "Naive Bayes"
            
        elif algorithm_name == "decision_tree":
            self.current_model = DecisionTreeClassifier(criterion='entropy', random_state=42)
            self.current_model.fit(self.X_train, self.y_train)
            self.current_model_name = "Decision Tree"
            
        elif algorithm_name == "random_forest":
            self.current_model = RandomForestClassifier(n_estimators=100, criterion='entropy', random_state=42)
            self.current_model.fit(self.X_train, self.y_train)
            self.current_model_name = "Random Forest"
        
        return self.evaluate_model()
    
    def evaluate_model(self):
        """Evaluate the current model and return results"""
        if self.current_model is None:
            return None
        
        # Make predictions
        if self.current_model_name in ["Decision Tree", "Random Forest"]:
            y_pred = self.current_model.predict(self.X_test)
            y_pred_proba = self.current_model.predict_proba(self.X_test)[:, 1] if hasattr(self.current_model, 'predict_proba') else None
        else:
            y_pred = self.current_model.predict(self.X_test_scaled)
            y_pred_proba = self.current_model.predict_proba(self.X_test_scaled)[:, 1] if hasattr(self.current_model, 'predict_proba') else None
        
        # Calculate metrics
        accuracy = accuracy_score(self.y_test, y_pred)
        precision = precision_score(self.y_test, y_pred)
        recall = recall_score(self.y_test, y_pred)
        f1 = f1_score(self.y_test, y_pred)
        
        # Confusion Matrix
        cm = confusion_matrix(self.y_test, y_pred)
        
        # Classification Report
        report = classification_report(self.y_test, y_pred, target_names=['Rock', 'Mine'], output_dict=True)
        
        # Generate plots
        cm_plot = self.plot_confusion_matrix(cm)
        confidence_plot = self.plot_prediction_confidence(y_pred_proba) if y_pred_proba is not None else None
        
        return {
            'model_name': self.current_model_name,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm.tolist(),
            'classification_report': report,
            'confusion_matrix_plot': cm_plot,
            'confidence_plot': confidence_plot
        }
    
    def plot_confusion_matrix(self, cm):
        """Generate confusion matrix plot"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Rock', 'Mine'], 
                   yticklabels=['Rock', 'Mine'])
        plt.title(f'Confusion Matrix - {self.current_model_name}')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        
        # Convert plot to base64 string
        img = io.BytesIO()
        plt.savefig(img, format='png', dpi=150, bbox_inches='tight')
        img.seek(0)
        plot_url = base64.b64encode(img.getvalue()).decode()
        plt.close()
        
        return plot_url
    
    def plot_prediction_confidence(self, y_pred_proba):
        """Generate prediction confidence plot"""
        plt.figure(figsize=(10, 6))
        
        rock_probs = y_pred_proba[self.y_test == 0]
        mine_probs = y_pred_proba[self.y_test == 1]
        
        plt.hist(rock_probs, bins=20, alpha=0.7, label='True Rock', color='blue')
        plt.hist(mine_probs, bins=20, alpha=0.7, label='True Mine', color='red')
        plt.axvline(x=0.5, color='black', linestyle='--', label='Decision Threshold')
        plt.xlabel('Predicted Probability (Mine)')
        plt.ylabel('Frequency')
        plt.title(f'Prediction Confidence Distribution - {self.current_model_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Convert plot to base64 string
        img = io.BytesIO()
        plt.savefig(img, format='png', dpi=150, bbox_inches='tight')
        img.seek(0)
        plot_url = base64.b64encode(img.getvalue()).decode()
        plt.close()
        
        return plot_url
    
    def compare_all_algorithms(self):
        """Compare all algorithms"""
        algorithms = [
            ("logistic_regression", "Logistic Regression"),
            ("knn", "K-Nearest Neighbors"),
            ("svm_linear", "SVM (Linear)"),
            ("svm_rbf", "SVM (RBF)"),
            ("naive_bayes", "Naive Bayes"),
            ("decision_tree", "Decision Tree"),
            ("random_forest", "Random Forest")
        ]
        
        results = []
        for algo_id, algo_name in algorithms:
            self.train_model(algo_id)
            result = self.evaluate_model()
            results.append({
                'name': algo_name,
                'accuracy': result['accuracy'],
                'precision': result['precision'],
                'recall': result['recall'],
                'f1': result['f1']
            })
        
        return results
    
    def predict_single(self, features):
        """Make prediction for single sample"""
        if self.current_model is None:
            return None
        
        features_array = np.array(features).reshape(1, -1)
        
        if self.current_model_name in ["Decision Tree", "Random Forest"]:
            prediction = self.current_model.predict(features_array)
            probability = self.current_model.predict_proba(features_array)[0] if hasattr(self.current_model, 'predict_proba') else None
        else:
            features_scaled = self.scaler.transform(features_array)
            prediction = self.current_model.predict(features_scaled)
            probability = self.current_model.predict_proba(features_scaled)[0] if hasattr(self.current_model, 'predict_proba') else None
        
        result = "MINE" if prediction[0] == 1 else "ROCK"
        
        return {
            'prediction': result,
            'confidence': {
                'rock': float(probability[0]) if probability is not None else None,
                'mine': float(probability[1]) if probability is not None else None
            }
        }
    
    def predict_batch(self, df):
        """Make predictions for batch data"""
        if self.current_model is None:
            return None
        
        if self.current_model_name in ["Decision Tree", "Random Forest"]:
            predictions = self.current_model.predict(df.values)
            probabilities = self.current_model.predict_proba(df.values) if hasattr(self.current_model, 'predict_proba') else None
        else:
            df_scaled = self.scaler.transform(df.values)
            predictions = self.current_model.predict(df_scaled)
            probabilities = self.current_model.predict_proba(df_scaled) if hasattr(self.current_model, 'predict_proba') else None
        
        results = []
        for i, pred in enumerate(predictions):
            result = "MINE" if pred == 1 else "ROCK"
            confidence = {
                'rock': float(probabilities[i][0]) if probabilities is not None else None,
                'mine': float(probabilities[i][1]) if probabilities is not None else None
            }
            results.append({
                'prediction': result,
                'confidence': confidence
            })
        
        return results

# Initialize classifier
classifier = SonarWebClassifier()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/train', methods=['POST'])
def train_algorithm():
    data = request.get_json()
    algorithm = data.get('algorithm')
    
    try:
        result = classifier.train_model(algorithm)
        return jsonify({'success': True, 'result': result})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/compare', methods=['POST'])
def compare_algorithms():
    try:
        results = classifier.compare_all_algorithms()
        return jsonify({'success': True, 'results': results})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    features = data.get('features')
    
    if len(features) != 60:
        return jsonify({'success': False, 'error': 'Expected 60 features'})
    
    try:
        result = classifier.predict_single(features)
        return jsonify({'success': True, 'result': result})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    try:
        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'})
        
        # Read CSV file
        df = pd.read_csv(file, header=None)
        
        if df.shape[1] != 60:
            return jsonify({'success': False, 'error': f'Expected 60 features, got {df.shape[1]}'})
        
        results = classifier.predict_batch(df)
        
        # Create results DataFrame
        result_df = df.copy()
        result_df['prediction'] = [r['prediction'] for r in results]
        result_df['confidence_rock'] = [r['confidence']['rock'] for r in results]
        result_df['confidence_mine'] = [r['confidence']['mine'] for r in results]
        
        # Save results to CSV
        output = io.StringIO()
        result_df.to_csv(output, index=False)
        output.seek(0)
        
        return jsonify({
            'success': True, 
            'results': results,
            'csv_data': output.getvalue()
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/dataset_info')
def dataset_info():
    return jsonify({
        'train_samples': len(classifier.X_train),
        'test_samples': len(classifier.X_test),
        'features': classifier.X_train.shape[1],
        'classes': ['Rock (0)', 'Mine (1)']
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)