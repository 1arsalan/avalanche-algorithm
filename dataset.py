# large_scale_classification.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, auc
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')
import time
import joblib
import os

class LargeScaleClassifier:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def generate_large_dataset(self, n_samples=500000, n_features=50, save_path='large_dataset.csv'):
        """Generate a synthetic large dataset (multiple GBs)"""
        print(f"Generating large dataset with {n_samples} samples and {n_features} features...")
        
        # Generate features
        X = np.random.randn(n_samples, n_features)
        
        # Generate target with some non-linear patterns
        y = (X[:, 0] + X[:, 1]**2 + np.sin(X[:, 2]) + np.random.randn(n_samples)*0.1 > 0).astype(int)
        
        # Create DataFrame
        columns = [f'feature_{i}' for i in range(n_features)]
        df = pd.DataFrame(X, columns=columns)
        df['target'] = y
        
        # Save in chunks to handle memory
        chunk_size = 100000
        for i in range(0, len(df), chunk_size):
            mode = 'w' if i == 0 else 'a'
            header = True if i == 0 else False
            df.iloc[i:i+chunk_size].to_csv(save_path, mode=mode, header=header, index=False)
            
        file_size = os.path.getsize(save_path) / (1024**3)  # Size in GB
        print(f"Dataset saved. Size: {file_size:.2f} GB")
        return save_path
    
    def load_large_dataset(self, file_path):
        """Load large dataset in chunks"""
        print(f"Loading dataset from {file_path}...")
        chunks = pd.read_csv(file_path, chunksize=50000)
        data_chunks = []
        
        for chunk in chunks:
            data_chunks.append(chunk)
            
        df = pd.concat(data_chunks, ignore_index=True)
        print(f"Dataset loaded: {df.shape[0]} samples, {df.shape[1]} features")
        return df
    
    def preprocess_data(self, df):
        """Preprocess the data"""
        print("Preprocessing data...")
        
        # Handle missing values
        df = df.fillna(df.mean())
        
        # Separate features and target
        X = df.drop('target', axis=1)
        y = df['target']
        
        # Encode target if needed
        y = self.label_encoder.fit_transform(y)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        print(f"Preprocessing complete. Feature shape: {X_scaled.shape}")
        return X_scaled, y
    
    def train_model(self, X_train, y_train):
        """Train classification model"""
        print("Training Random Forest Classifier...")
        start_time = time.time()
        
        # Initialize model
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_split=10,
            random_state=42,
            n_jobs=-1  # Use all CPU cores
        )
        
        # Train model
        self.model.fit(X_train, y_train)
        
        training_time = time.time() - start_time
        print(f"Training completed in {training_time:.2f} seconds")
        return training_time
    
    def evaluate_model(self, X_test, y_test):
        """Evaluate model performance"""
        print("Evaluating model...")
        
        # Predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)
        conf_matrix = confusion_matrix(y_test, y_pred)
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, X_test, y_test, cv=5)
        
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': conf_matrix,
            'cv_scores': cv_scores,
            'y_pred_proba': y_pred_proba
        }
    
    def plot_results(self, results, X_test, y_test):
        """Generate comprehensive visualization plots"""
        fig = plt.figure(figsize=(20, 15))
        
        # 1. Confusion Matrix
        plt.subplot(2, 3, 1)
        sns.heatmap(results['confusion_matrix'], annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        # 2. Feature Importance
        plt.subplot(2, 3, 2)
        feature_importance = pd.DataFrame({
            'feature': [f'F{i}' for i in range(X_test.shape[1])],
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False).head(20)
        
        plt.barh(range(len(feature_importance)), feature_importance['importance'])
        plt.yticks(range(len(feature_importance)), feature_importance['feature'])
        plt.title('Top 20 Feature Importance', fontsize=14, fontweight='bold')
        plt.xlabel('Importance Score')
        plt.gca().invert_yaxis()
        
        # 3. ROC Curve
        plt.subplot(2, 3, 3)
        fpr, tpr, _ = roc_curve(y_test, results['y_pred_proba'])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right")
        
        # 4. Accuracy Score
        plt.subplot(2, 3, 4)
        plt.bar(['Accuracy'], [results['accuracy']], color=['green'], width=0.5)
        plt.ylim([0, 1])
        plt.ylabel('Score')
        plt.title(f'Model Accuracy: {results["accuracy"]:.4f}', fontsize=14, fontweight='bold')
        for i, v in enumerate([results['accuracy']]):
            plt.text(i, v + 0.02, f'{v:.4f}', ha='center', fontsize=12)
        
        # 5. Cross-validation Scores
        plt.subplot(2, 3, 5)
        plt.boxplot(results['cv_scores'])
        plt.title('Cross-Validation Scores', fontsize=14, fontweight='bold')
        plt.ylabel('Accuracy Score')
        plt.xticks([1], ['CV Scores'])
        plt.grid(True, alpha=0.3)
        
        # 6. Training vs Testing Distribution
        plt.subplot(2, 3, 6)
        unique, counts = np.unique(y_test, return_counts=True)
        plt.pie(counts, labels=[f'Class {u}' for u in unique], autopct='%1.1f%%', startangle=90)
        plt.title('Class Distribution in Test Set', fontsize=14, fontweight='bold')
        
        plt.suptitle('Large-Scale Classification Results', fontsize=18, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig('classification_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("\n📊 Results saved as 'classification_results.png'")
        
    def save_model(self, model_path='model.pkl'):
        """Save trained model"""
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder
        }, model_path)
        print(f"Model saved as {model_path}")

# Main execution
if __name__ == "__main__":
    # Initialize classifier
    classifier = LargeScaleClassifier()
    
    # 1. Collect dataset (generate ~1GB dataset)
    print("="*60)
    print("STEP 1: Collecting Dataset")
    print("="*60)
    dataset_path = classifier.generate_large_dataset(n_samples=500000, n_features=50)
    
    # 2. Read the dataset
    print("\n" + "="*60)
    print("STEP 2: Reading Dataset")
    print("="*60)
    df = classifier.load_large_dataset(dataset_path)
    
    # 3. Preprocess
    print("\n" + "="*60)
    print("STEP 3: Preprocessing Data")
    print("="*60)
    X, y = classifier.preprocess_data(df)
    
    # 4. Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Testing set size: {X_test.shape[0]} samples")
    
    # 5. Train model
    print("\n" + "="*60)
    print("STEP 4: Training Classification Model")
    print("="*60)
    training_time = classifier.train_model(X_train, y_train)
    
    # 6. Evaluate model
    print("\n" + "="*60)
    print("STEP 5: Model Evaluation")
    print("="*60)
    results = classifier.evaluate_model(X_test, y_test)
    
    # Print results
    print(f"\n✅ Model Accuracy: {results['accuracy']:.4f}")
    print(f"\n📋 Classification Report:\n{results['classification_report']}")
    print(f"\n📊 Cross-validation Scores: {results['cv_scores']}")
    print(f"Mean CV Score: {results['cv_scores'].mean():.4f} (+/- {results['cv_scores'].std() * 2:.4f})")
    
    # 7. Plot results
    print("\n" + "="*60)
    print("STEP 6: Generating Results Graphs")
    print("="*60)
    classifier.plot_results(results, X_test, y_test)
    
    # 8. Save model
    classifier.save_model()
    
    print("\n" + "="*60)
    print("✅ PROJECT COMPLETED SUCCESSFULLY!")
    print("="*60)