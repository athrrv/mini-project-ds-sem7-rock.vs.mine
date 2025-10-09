import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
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
warnings.filterwarnings('ignore')

class SonarClassifier:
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
        print("Loading SONAR dataset...")
        df = pd.read_csv("Sonar_data.csv", header=None)
        
        # Convert labels: R -> 0 (Rock), M -> 1 (Mine)
        df[60] = df[60].map({"R": 0, "M": 1})
        
        # Separate features and target
        X = df.drop(columns=60, axis=1)
        y = df[60]
        
        # Split data properly (70% train, 30% test)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"Dataset loaded successfully!")
        print(f"Training set: {self.X_train.shape[0]} samples")
        print(f"Test set: {self.X_test.shape[0]} samples")
        print(f"Features: {self.X_train.shape[1]}")
        print(f"Classes: Rock (0) and Mine (1)")
        print("-" * 50)
    
    def get_algorithm_menu(self):
        """Display algorithm selection menu"""
        print("\n" + "="*60)
        print("           SONAR ROCK vs MINE CLASSIFICATION")
        print("="*60)
        print("Select an algorithm to train and evaluate:")
        print("1. Logistic Regression")
        print("2. K-Nearest Neighbors (KNN)")
        print("3. Support Vector Machine (Linear Kernel)")
        print("4. Support Vector Machine (RBF Kernel)")
        print("5. Naive Bayes (Gaussian)")
        print("6. Decision Tree")
        print("7. Random Forest")
        print("8. Compare All Algorithms")
        print("9. Make Prediction with Current Model")
        print("10. Exit")
        print("="*60)
        
    def train_logistic_regression(self):
        """Train Logistic Regression model"""
        print("\nTraining Logistic Regression...")
        self.current_model = LogisticRegression(random_state=42, max_iter=1000)
        self.current_model.fit(self.X_train_scaled, self.y_train)
        self.current_model_name = "Logistic Regression"
        return self.current_model
    
    def train_knn(self):
        """Train KNN model"""
        print("\nTraining K-Nearest Neighbors...")
        self.current_model = KNeighborsClassifier(n_neighbors=5, metric='minkowski', p=2)
        self.current_model.fit(self.X_train_scaled, self.y_train)
        self.current_model_name = "K-Nearest Neighbors"
        return self.current_model
    
    def train_svm_linear(self):
        """Train SVM with Linear kernel"""
        print("\nTraining SVM (Linear Kernel)...")
        self.current_model = SVC(kernel='linear', random_state=42, probability=True)
        self.current_model.fit(self.X_train_scaled, self.y_train)
        self.current_model_name = "SVM (Linear)"
        return self.current_model
    
    def train_svm_rbf(self):
        """Train SVM with RBF kernel"""
        print("\nTraining SVM (RBF Kernel)...")
        self.current_model = SVC(kernel='rbf', random_state=42, probability=True)
        self.current_model.fit(self.X_train_scaled, self.y_train)
        self.current_model_name = "SVM (RBF)"
        return self.current_model
    
    def train_naive_bayes(self):
        """Train Naive Bayes model"""
        print("\nTraining Naive Bayes...")
        self.current_model = GaussianNB()
        self.current_model.fit(self.X_train_scaled, self.y_train)
        self.current_model_name = "Naive Bayes"
        return self.current_model
    
    def train_decision_tree(self):
        """Train Decision Tree model"""
        print("\nTraining Decision Tree...")
        self.current_model = DecisionTreeClassifier(criterion='entropy', random_state=42)
        self.current_model.fit(self.X_train, self.y_train)  # No scaling for tree
        self.current_model_name = "Decision Tree"
        return self.current_model
    
    def train_random_forest(self):
        """Train Random Forest model"""
        print("\nTraining Random Forest...")
        self.current_model = RandomForestClassifier(n_estimators=100, criterion='entropy', random_state=42)
        self.current_model.fit(self.X_train, self.y_train)  # No scaling for ensemble
        self.current_model_name = "Random Forest"
        return self.current_model
    
    def evaluate_model(self, model, model_name):
        """Evaluate model and display results"""
        print(f"\n{'='*50}")
        print(f"EVALUATION RESULTS: {model_name}")
        print(f"{'='*50}")
        
        # Make predictions
        if model_name in ["Decision Tree", "Random Forest"]:
            # Tree-based models don't need scaling
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        else:
            # Other models need scaling
            y_pred = model.predict(self.X_test_scaled)
            y_pred_proba = model.predict_proba(self.X_test_scaled)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        accuracy = accuracy_score(self.y_test, y_pred)
        precision = precision_score(self.y_test, y_pred)
        recall = recall_score(self.y_test, y_pred)
        f1 = f1_score(self.y_test, y_pred)
        
        # Display metrics
        print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        
        # Confusion Matrix
        cm = confusion_matrix(self.y_test, y_pred)
        print(f"\nConfusion Matrix:")
        print(f"                 Predicted")
        print(f"                 Rock  Mine")
        print(f"Actual Rock      {cm[0,0]:4d}  {cm[0,1]:4d}")
        print(f"       Mine      {cm[1,0]:4d}  {cm[1,1]:4d}")
        
        # Classification Report
        print(f"\nDetailed Classification Report:")
        print(classification_report(self.y_test, y_pred, target_names=['Rock', 'Mine']))
        
        # Visualizations
        self.plot_confusion_matrix(cm, model_name)
        if y_pred_proba is not None:
            self.plot_prediction_confidence(y_pred_proba, model_name)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm
        }
    
    def plot_confusion_matrix(self, cm, model_name):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Rock', 'Mine'], 
                   yticklabels=['Rock', 'Mine'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        plt.show()
    
    def plot_prediction_confidence(self, y_pred_proba, model_name):
        """Plot prediction confidence distribution"""
        plt.figure(figsize=(10, 6))
        
        # Separate probabilities by true class
        rock_probs = y_pred_proba[self.y_test == 0]
        mine_probs = y_pred_proba[self.y_test == 1]
        
        plt.hist(rock_probs, bins=20, alpha=0.7, label='True Rock', color='blue')
        plt.hist(mine_probs, bins=20, alpha=0.7, label='True Mine', color='red')
        plt.axvline(x=0.5, color='black', linestyle='--', label='Decision Threshold')
        plt.xlabel('Predicted Probability (Mine)')
        plt.ylabel('Frequency')
        plt.title(f'Prediction Confidence Distribution - {model_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def compare_all_algorithms(self):
        """Compare all algorithms and display results"""
        print("\n" + "="*60)
        print("COMPARING ALL ALGORITHMS")
        print("="*60)
        
        algorithms = [
            ("Logistic Regression", self.train_logistic_regression),
            ("K-Nearest Neighbors", self.train_knn),
            ("SVM (Linear)", self.train_svm_linear),
            ("SVM (RBF)", self.train_svm_rbf),
            ("Naive Bayes", self.train_naive_bayes),
            ("Decision Tree", self.train_decision_tree),
            ("Random Forest", self.train_random_forest)
        ]
        
        results = {}
        
        for name, train_func in algorithms:
            print(f"\nTraining {name}...")
            model = train_func()
            results[name] = self.evaluate_model(model, name)
        
        # Summary comparison
        print("\n" + "="*80)
        print("ALGORITHM COMPARISON SUMMARY")
        print("="*80)
        print(f"{'Algorithm':<20} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10}")
        print("-" * 80)
        
        for name, metrics in results.items():
            print(f"{name:<20} {metrics['accuracy']:<10.4f} {metrics['precision']:<10.4f} "
                  f"{metrics['recall']:<10.4f} {metrics['f1']:<10.4f}")
        
        # Find best algorithm
        best_accuracy = max(results.items(), key=lambda x: x[1]['accuracy'])
        print(f"\nBest Algorithm by Accuracy: {best_accuracy[0]} ({best_accuracy[1]['accuracy']:.4f})")
        
        # Plot comparison
        self.plot_algorithm_comparison(results)
    
    def plot_algorithm_comparison(self, results):
        """Plot comparison of all algorithms"""
        algorithms = list(results.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.ravel()
        
        for i, metric in enumerate(metrics):
            values = [results[alg][metric] for alg in algorithms]
            axes[i].bar(algorithms, values, color=plt.cm.Set3(np.linspace(0, 1, len(algorithms))))
            axes[i].set_title(f'{metric.title()} Comparison')
            axes[i].set_ylabel(metric.title())
            axes[i].tick_params(axis='x', rotation=45)
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def make_prediction(self):
        """Make prediction using current model"""
        if self.current_model is None:
            print("\nNo model selected! Please train a model first.")
            return
        
        print(f"\nMaking prediction using {self.current_model_name}...")
        print("Enter 60 feature values (separated by commas):")
        print("Example: 0.0200,0.0371,0.0428,... (60 values total)")
        
        try:
            user_input = input("Features: ")
            features = [float(x.strip()) for x in user_input.split(',')]
            
            if len(features) != 60:
                print(f"Error: Expected 60 features, got {len(features)}")
                return
            
            # Convert to numpy array and reshape
            features_array = np.array(features).reshape(1, -1)
            
            # Make prediction
            if self.current_model_name in ["Decision Tree", "Random Forest"]:
                prediction = self.current_model.predict(features_array)
                probability = self.current_model.predict_proba(features_array)[0] if hasattr(self.current_model, 'predict_proba') else None
            else:
                features_scaled = self.scaler.transform(features_array)
                prediction = self.current_model.predict(features_scaled)
                probability = self.current_model.predict_proba(features_scaled)[0] if hasattr(self.current_model, 'predict_proba') else None
            
            # Display result
            result = "MINE" if prediction[0] == 1 else "ROCK"
            print(f"\nPrediction: {result}")
            
            if probability is not None:
                print(f"Confidence: Rock={probability[0]:.4f}, Mine={probability[1]:.4f}")
            
        except ValueError:
            print("Error: Please enter valid numeric values separated by commas.")
        except Exception as e:
            print(f"Error making prediction: {e}")
    
    def run(self):
        """Main program loop"""
        while True:
            self.get_algorithm_menu()
            
            try:
                choice = int(input("\nEnter your choice (1-10): "))
                
                if choice == 1:
                    model = self.train_logistic_regression()
                    self.evaluate_model(model, self.current_model_name)
                    
                elif choice == 2:
                    model = self.train_knn()
                    self.evaluate_model(model, self.current_model_name)
                    
                elif choice == 3:
                    model = self.train_svm_linear()
                    self.evaluate_model(model, self.current_model_name)
                    
                elif choice == 4:
                    model = self.train_svm_rbf()
                    self.evaluate_model(model, self.current_model_name)
                    
                elif choice == 5:
                    model = self.train_naive_bayes()
                    self.evaluate_model(model, self.current_model_name)
                    
                elif choice == 6:
                    model = self.train_decision_tree()
                    self.evaluate_model(model, self.current_model_name)
                    
                elif choice == 7:
                    model = self.train_random_forest()
                    self.evaluate_model(model, self.current_model_name)
                    
                elif choice == 8:
                    self.compare_all_algorithms()
                    
                elif choice == 9:
                    self.make_prediction()
                    
                elif choice == 10:
                    print("\nThank you for using SONAR Classification System!")
                    break
                    
                else:
                    print("\nInvalid choice! Please enter a number between 1-10.")
                    
            except ValueError:
                print("\nInvalid input! Please enter a valid number.")
            except Exception as e:
                print(f"\nAn error occurred: {e}")
            
            input("\nPress Enter to continue...")

if __name__ == "__main__":
    classifier = SonarClassifier()
    classifier.run()
