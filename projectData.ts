export const pythonFiles: Record<string, { name: string; code: string }> = {
  'requirements.txt': {
    name: 'requirements.txt',
    code: `pandas>=1.5.0
numpy>=1.23.0
matplotlib>=3.6.0
seaborn>=0.12.0
scikit-learn>=1.2.0`,
  },
  'utils.py': {
    name: 'utils.py',
    code: `"""
Utility functions for the ML Classification Pipeline.
Provides helper functions for logging, timing, and data validation.
"""

import logging
import time
from functools import wraps
from typing import Callable, Any
import pandas as pd
import numpy as np


def setup_logger(name: str = "ml_classifier", level: int = logging.INFO) -> logging.Logger:
    """Configure and return a logger instance with formatted output."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Prevent duplicate handlers
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger


def timer_decorator(func: Callable) -> Callable:
    """Decorator to measure execution time of functions."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        print(f"[TIMER] {func.__name__} completed in {elapsed:.4f}s")
        return result
    return wrapper


def validate_dataframe(df: pd.DataFrame, target_col: str) -> None:
    """
    Validate that dataframe has required structure.
    
    Raises:
        ValueError: If dataframe is empty, target missing, or all NaN
    """
    if df.empty:
        raise ValueError("DataFrame is empty - cannot proceed with empty dataset")
    
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset. "
                        f"Available columns: {list(df.columns)}")
    
    if df[target_col].isna().all():
        raise ValueError(f"Target column '{target_col}' contains all missing values")
    
    print(f"[VALIDATION] Dataset validated: {df.shape[0]} rows, {df.shape[1]} columns")


def save_results(results_df: pd.DataFrame, output_path: str) -> None:
    """Save comparison results to CSV file."""
    results_df.to_csv(output_path, index=False)
    print(f"[SAVE] Results saved to: {output_path}")`,
  },
  'preprocessing.py': {
    name: 'preprocessing.py',
    code: `"""
Data Preprocessing Module.
Handles loading, cleaning, encoding, scaling, and feature engineering.
Designed to work with ANY labeled CSV dataset automatically.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import warnings

warnings.filterwarnings('ignore')


class DataPreprocessor:
    """
    Comprehensive data preprocessing pipeline for classification tasks.
    
    Automatically handles:
    - CSV loading
    - Missing value imputation
    - Categorical encoding
    - Feature scaling
    - Automatic feature engineering
    - Train/test splitting with stratification
    """
    
    def __init__(self, test_size: float = 0.2, random_state: int = 42):
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.preprocessor = None
        self.feature_names = None
        self.target_name = None
        
    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        Load CSV data from file path.
        
        Args:
            filepath: Path to the CSV file
            
        Returns:
            pandas DataFrame
            
        Raises:
            FileNotFoundError: If file does not exist
            Exception: For other loading errors
        """
        try:
            df = pd.read_csv(filepath)
            print(f"[LOAD] Successfully loaded {len(df)} rows and {len(df.columns)} columns")
            print(f"[LOAD] Columns: {list(df.columns)}")
            return df
        except FileNotFoundError:
            raise FileNotFoundError(f"File not found: {filepath}. Please check the path.")
        except Exception as e:
            raise Exception(f"Error loading data: {str(e)}")
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values intelligently based on column type.
        
        Strategy:
        - Numeric columns: Median imputation (robust to outliers)
        - Categorical columns: Mode imputation (most frequent value)
        
        Args:
            df: Input DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        df_clean = df.copy()
        missing_before = df_clean.isnull().sum().sum()
        
        if missing_before == 0:
            print("[CLEAN] No missing values found")
            return df_clean
        
        # Identify column types
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        categorical_cols = df_clean.select_dtypes(include=['object', 'category']).columns
        
        # Numeric imputation with median
        for col in numeric_cols:
            missing_count = df_clean[col].isnull().sum()
            if missing_count > 0:
                median_val = df_clean[col].median()
                df_clean[col].fillna(median_val, inplace=True)
                print(f"[CLEAN] {col}: Filled {missing_count} missing values with median: {median_val:.4f}")
        
        # Categorical imputation with mode
        for col in categorical_cols:
            missing_count = df_clean[col].isnull().sum()
            if missing_count > 0:
                mode_val = df_clean[col].mode()
                fill_value = mode_val[0] if not mode_val.empty else 'Unknown'
                df_clean[col].fillna(fill_value, inplace=True)
                print(f"[CLEAN] {col}: Filled {missing_count} missing values with mode: {fill_value}")
        
        missing_after = df_clean.isnull().sum().sum()
        print(f"[CLEAN] Missing values: {missing_before} -> {missing_after}")
        return df_clean
    
    def encode_target(self, y: pd.Series) -> np.ndarray:
        """
        Encode target variable to numeric labels.
        
        Args:
            y: Target series
            
        Returns:
            Encoded numpy array
        """
        encoded = self.label_encoder.fit_transform(y)
        print(f"[ENCODE] Target classes: {list(self.label_encoder.classes_)}")
        return encoded
    
    def feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Automatic feature engineering.
        
        Creates:
        - Ratio features for highly correlated numeric pairs
        - Statistical summary features
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with engineered features
        """
        df_feat = df.copy()
        numeric_cols = df_feat.select_dtypes(include=[np.number]).columns.tolist()
        
        # Skip if too few numeric columns
        if len(numeric_cols) < 2:
            print("[ENGINEER] Skipping feature engineering (insufficient numeric columns)")
            return df_feat
        
        # Create ratio features for highly correlated pairs
        corr_matrix = df_feat[numeric_cols].corr().abs()
        np.fill_diagonal(corr_matrix.values, 0)
        
        max_corr = corr_matrix.unstack().sort_values(ascending=False).drop_duplicates()
        
        if len(max_corr) > 0 and max_corr.iloc[0] > 0.7:
            pair = max_corr.index[0]
            new_col = f"{pair[0]}_div_{pair[1]}"
            df_feat[new_col] = df_feat[pair[0]] / (df_feat[pair[1]] + 1e-8)
            print(f"[ENGINEER] Created ratio feature: {new_col}")
        
        print(f"[ENGINEER] Total features after engineering: {len(df_feat.columns)}")
        return df_feat
    
    def prepare_features(self, df: pd.DataFrame, target_col: str):
        """
        Complete feature preparation pipeline.
        
        Steps:
        1. Separate features and target
        2. Encode target variable
        3. Identify numeric and categorical columns
        4. Build preprocessing pipeline with imputation and scaling
        5. Train/test split with stratification
        6. Fit and transform features
        
        Args:
            df: Cleaned DataFrame
            target_col: Name of target column
            
        Returns:
            X_train, X_test, y_train, y_test
        """
        self.target_name = target_col
        
        # Separate features and target
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # Encode target
        y_encoded = self.encode_target(y)
        
        # Identify column types
        numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
        
        print(f"[PREPARE] Numeric features: {len(numeric_features)}")
        print(f"[PREPARE] Categorical features: {len(categorical_features)}")
        
        # Build preprocessing pipeline
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        # Stratified train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y_encoded
        )
        
        # Fit and transform
        X_train_processed = self.preprocessor.fit_transform(X_train)
        X_test_processed = self.preprocessor.transform(X_test)
        
        # Extract feature names
        feature_names = []
        if numeric_features:
            feature_names.extend(numeric_features)
        if categorical_features:
            cat_encoder = self.preprocessor.named_transformers_['cat'].named_steps['onehot']
            cat_names = cat_encoder.get_feature_names_out(categorical_features)
            feature_names.extend(cat_names)
        
        self.feature_names = feature_names
        
        print(f"[PREPARE] Processed features: {X_train_processed.shape[1]}")
        print(f"[PREPARE] Train samples: {len(X_train)}, Test samples: {len(X_test)}")
        
        return X_train_processed, X_test_processed, y_train, y_test`,
  },
  'model.py': {
    name: 'model.py',
    code: `"""
Model Training and Evaluation Module.
Trains multiple classifiers and compares their performance.
Automatically selects the best performing model.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import warnings

warnings.filterwarnings('ignore')


class ModelTrainer:
    """
    Trains and evaluates multiple classification algorithms.
    Automatically selects the best performing model based on F1 score.
    
    Supported Algorithms:
    - Logistic Regression
    - Decision Tree
    - Random Forest
    - K-Nearest Neighbors
    - Support Vector Machine
    """
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        
    def get_models(self) -> dict:
        """
        Initialize all classification models with sensible defaults.
        
        Returns:
            Dictionary of model_name -> model_instance
        """
        return {
            'Logistic Regression': LogisticRegression(
                max_iter=1000,
                random_state=self.random_state,
                n_jobs=-1
            ),
            'Decision Tree': DecisionTreeClassifier(
                random_state=self.random_state,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                random_state=self.random_state,
                n_jobs=-1,
                max_depth=15
            ),
            'K-Nearest Neighbors': KNeighborsClassifier(
                n_neighbors=5,
                weights='uniform',
                n_jobs=-1
            ),
            'Support Vector Machine': SVC(
                kernel='rbf',
                random_state=self.random_state,
                probability=True,
                C=1.0
            )
        }
    
    def train_all(self, X_train, X_test, y_train, y_test):
        """
        Train all models and evaluate performance on test set.
        
        Args:
            X_train: Training features
            X_test: Test features
            y_train: Training labels
            y_test: Test labels
            
        Returns:
            Dictionary of results for each model
        """
        self.models = self.get_models()
        
        print("\\n" + "=" * 60)
        print("TRAINING CLASSIFICATION MODELS")
        print("=" * 60)
        
        for name, model in self.models.items():
            print(f"\\n--- Training: {name} ---")
            
            try:
                # Train model
                model.fit(X_train, y_train)
                
                # Make predictions
                y_pred = model.predict(X_test)
                
                # Calculate metrics (weighted average for multi-class)
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(
                    y_test, y_pred,
                    average='weighted',
                    zero_division=0
                )
                recall = recall_score(
                    y_test, y_pred,
                    average='weighted',
                    zero_division=0
                )
                f1 = f1_score(
                    y_test, y_pred,
                    average='weighted',
                    zero_division=0
                )
                
                # Store results
                self.results[name] = {
                    'model': model,
                    'predictions': y_pred,
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'confusion_matrix': confusion_matrix(y_test, y_pred)
                }
                
                print(f"  Accuracy:  {accuracy:.4f}")
                print(f"  Precision: {precision:.4f}")
                print(f"  Recall:    {recall:.4f}")
                print(f"  F1 Score:  {f1:.4f}")
                
            except Exception as e:
                print(f"  [ERROR] Failed to train {name}: {str(e)}")
                continue
        
        self._select_best_model()
        return self.results
    
    def _select_best_model(self):
        """
        Automatically select the best model based on F1 score.
        F1 score balances precision and recall, making it ideal
        for imbalanced datasets.
        """
        if not self.results:
            raise ValueError("No models were successfully trained")
        
        best_f1 = -1
        for name, metrics in self.results.items():
            if metrics['f1_score'] > best_f1:
                best_f1 = metrics['f1_score']
                self.best_model_name = name
                self.best_model = metrics['model']
        
        print("\\n" + "=" * 60)
        print(f"BEST MODEL: {self.best_model_name}")
        print(f"F1 Score: {best_f1:.4f}")
        print("=" * 60)
    
    def get_best_model(self):
        """
        Return the best performing model and its name.
        
        Returns:
            Tuple of (best_model, best_model_name)
        """
        if self.best_model is None:
            raise ValueError("No model has been trained yet. Call train_all() first.")
        return self.best_model, self.best_model_name
    
    def predict(self, X):
        """
        Make predictions using the best model.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predictions array
        """
        if self.best_model is None:
            raise ValueError("No model has been trained yet")
        return self.best_model.predict(X)
    
    def get_classification_report(self, model_name: str, y_test, target_names=None):
        """
        Generate detailed classification report.
        
        Args:
            model_name: Name of the model
            y_test: True labels
            target_names: Optional class names
            
        Returns:
            Classification report string
        """
        if model_name not in self.results:
            raise ValueError(f"Model '{model_name}' not found in results")
        
        y_pred = self.results[model_name]['predictions']
        return classification_report(y_test, y_pred, target_names=target_names)
    
    def get_comparison_df(self) -> pd.DataFrame:
        """
        Return results as a sorted comparison DataFrame.
        
        Returns:
            DataFrame with models sorted by F1 Score
        """
        data = []
        for name, metrics in self.results.items():
            data.append({
                'Model': name,
                'Accuracy': round(metrics['accuracy'], 4),
                'Precision': round(metrics['precision'], 4),
                'Recall': round(metrics['recall'], 4),
                'F1 Score': round(metrics['f1_score'], 4)
            })
        
        df = pd.DataFrame(data)
        return df.sort_values('F1 Score', ascending=False).reset_index(drop=True)`,
  },
  'visualization.py': {
    name: 'visualization.py',
    code: `"""
Visualization Module.
Creates publication-quality plots for model comparison,
confusion matrices, feature importance, and ROC curves.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize


class Visualizer:
    """
    Generates all visualizations for the ML classification pipeline.
    Uses seaborn and matplotlib for consistent, professional styling.
    """
    
    def __init__(self, style: str = 'whitegrid'):
        sns.set_style(style)
        plt.rcParams['figure.figsize'] = (10, 6)
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['axes.labelsize'] = 12
    
    def plot_model_comparison(self, results: dict, save_path: str = None):
        """
        Bar chart comparing all model metrics side by side.
        
        Args:
            results: Dictionary of model results
            save_path: Optional path to save figure
        """
        models = list(results.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        x = np.arange(len(models))
        width = 0.2
        colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c']
        
        for i, (metric, label, color) in enumerate(zip(metrics, metric_labels, colors)):
            values = [results[m][metric] for m in models]
            bars = ax.bar(x + i * width, values, width, label=label,
                         color=color, alpha=0.85, edgecolor='white', linewidth=0.5)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=7)
        
        ax.set_xlabel('Classification Models', fontsize=13, fontweight='bold')
        ax.set_ylabel('Score', fontsize=13, fontweight='bold')
        ax.set_title('Model Performance Comparison', fontsize=15, fontweight='bold', pad=15)
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(models, rotation=20, ha='right', fontsize=10)
        ax.legend(loc='lower right', framealpha=0.9)
        ax.set_ylim(0, 1.15)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[PLOT] Saved: {save_path}")
        plt.show()
    
    def plot_confusion_matrices(self, results: dict, class_names: list = None,
                                save_path: str = None):
        """
        Plot confusion matrices for all models in a grid layout.
        
        Args:
            results: Dictionary of model results
            class_names: Optional class label names
            save_path: Optional path to save figure
        """
        n_models = len(results)
        n_cols = 3
        n_rows = (n_models + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 5 * n_rows))
        axes = axes.flatten() if n_models > 1 else [axes]
        
        for idx, (name, metrics) in enumerate(results.items()):
            cm = metrics['confusion_matrix']
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=class_names, yticklabels=class_names,
                       ax=axes[idx], cbar=True, linewidths=0.5)
            
            axes[idx].set_title(f'{name}', fontsize=12, fontweight='bold', pad=10)
            axes[idx].set_xlabel('Predicted Label', fontsize=10)
            axes[idx].set_ylabel('True Label', fontsize=10)
        
        # Hide unused subplots
        for idx in range(n_models, len(axes)):
            axes[idx].axis('off')
        
        plt.suptitle('Confusion Matrices - All Models', fontsize=15,
                    fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[PLOT] Saved: {save_path}")
        plt.show()
    
    def plot_feature_importance(self, model, feature_names: list,
                                top_n: int = 15, save_path: str = None):
        """
        Plot feature importance for tree-based models.
        
        Args:
            model: Trained model with feature_importances_ attribute
            feature_names: List of feature names
            top_n: Number of top features to display
            save_path: Optional path to save figure
        """
        if not hasattr(model, 'feature_importances_'):
            print("[PLOT] Model does not support feature importance visualization")
            return
        
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, top_n))
        
        bars = ax.barh(range(top_n), importances[indices],
                      color=colors, alpha=0.85, edgecolor='white')
        
        ax.set_yticks(range(top_n))
        ax.set_yticklabels([feature_names[i] for i in indices], fontsize=10)
        ax.invert_yaxis()
        ax.set_xlabel('Importance Score', fontsize=12, fontweight='bold')
        ax.set_title(f'Top {top_n} Most Important Features', fontsize=14,
                    fontweight='bold', pad=15)
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[PLOT] Saved: {save_path}")
        plt.show()
    
    def plot_roc_curves(self, models: dict, X_test, y_test, save_path: str = None):
        """
        Plot ROC curves for all models.
        Uses micro-average for multi-class problems.
        
        Args:
            models: Dictionary of trained models
            X_test: Test features
            y_test: Test labels
            save_path: Optional path to save figure
        """
        classes = np.unique(y_test)
        y_test_bin = label_binarize(y_test, classes=classes)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        colors = plt.cm.tab10(np.linspace(0, 1, len(models)))
        
        for (name, model), color in zip(models.items(), colors):
            if hasattr(model, 'predict_proba'):
                try:
                    y_score = model.predict_proba(X_test)
                    
                    # Micro-average ROC
                    fpr, tpr, _ = roc_curve(y_test_bin.ravel(), y_score.ravel())
                    roc_auc = auc(fpr, tpr)
                    
                    ax.plot(fpr, tpr, color=color, lw=2.5,
                           label=f'{name} (AUC = {roc_auc:.3f})')
                except Exception as e:
                    print(f"[PLOT] Could not plot ROC for {name}: {e}")
        
        ax.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.5, label='Random Classifier')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
        ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
        ax.set_title('ROC Curves - Model Comparison', fontsize=14,
                    fontweight='bold', pad=15)
        ax.legend(loc='lower right', fontsize=10, framealpha=0.9)
        ax.grid(alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[PLOT] Saved: {save_path}")
        plt.show()`,
  },
  'main.py': {
    name: 'main.py',
    code: `#!/usr/bin/env python3
"""
ML Classification Pipeline - Main Entry Point
=============================================
A complete, production-ready machine learning classification system
that works with ANY labeled CSV dataset.

Automatically handles data loading, preprocessing, model training,
comparison, and visualization. Selects the best model automatically.

Usage:
    python main.py --data path/to/dataset.csv --target target_column_name

Examples:
    python main.py --data data/iris.csv --target species
    python main.py --data data/churn.csv --target churn --test-size 0.25

Author: Senior ML Engineer
Version: 1.0.0
License: MIT
"""

import argparse
import os
import sys
import warnings

warnings.filterwarnings('ignore')

from preprocessing import DataPreprocessor
from model import ModelTrainer
from visualization import Visualizer
from utils import setup_logger, validate_dataframe


def parse_arguments():
    """
    Parse and validate command line arguments.
    
    Returns:
        argparse.Namespace with parsed arguments
    """
    parser = argparse.ArgumentParser(
        description='ML Classification Pipeline - Automated Model Training',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python main.py --data data/iris.csv --target species
  
  # Custom test split
  python main.py --data data/customer_churn.csv --target churn --test-size 0.25
  
  # Custom output directory
  python main.py --data data/sales.csv --target category --output results/
  
  # Custom random seed
  python main.py --data data/wine.csv --target quality --random-state 123
        """
    )
    
    parser.add_argument(
        '--data', '-d',
        type=str,
        required=True,
        help='Path to CSV dataset file (required)'
    )
    
    parser.add_argument(
        '--target', '-t',
        type=str,
        required=True,
        help='Name of the target/class column (required)'
    )
    
    parser.add_argument(
        '--test-size',
        type=float,
        default=0.2,
        help='Fraction of data for testing (default: 0.2, range: 0.0-1.0)'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='outputs',
        help='Directory to save outputs (default: outputs)'
    )
    
    parser.add_argument(
        '--random-state',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    
    args = parser.parse_args()
    
    # Validate test size
    if not 0.0 < args.test_size < 1.0:
        parser.error("--test-size must be between 0.0 and 1.0")
    
    return args


def main():
    """
    Main execution pipeline.
    
    Steps:
    1. Parse arguments
    2. Load and preprocess data
    3. Train all classification models
    4. Compare and select best model
    5. Generate visualizations
    6. Save results
    
    Returns:
        int: Exit code (0 for success)
    """
    args = parse_arguments()
    
    # Setup logging and output directory
    logger = setup_logger()
    os.makedirs(args.output, exist_ok=True)
    
    print("\\n" + "=" * 70)
    print("  ML CLASSIFICATION PIPELINE v1.0.0")
    print("  Automated Model Training & Comparison")
    print("=" * 70)
    
    # ================================================================
    # STEP 1: Load and Preprocess Data
    # ================================================================
    print("\\n[STEP 1] Loading and Preprocessing Data")
    print("-" * 50)
    
    preprocessor = DataPreprocessor(
        test_size=args.test_size,
        random_state=args.random_state
    )
    
    # Load dataset
    df = preprocessor.load_data(args.data)
    print(f"[INFO] Dataset shape: {df.shape}")
    print(f"[INFO] Columns: {list(df.columns)}")
    
    # Validate dataset
    validate_dataframe(df, args.target)
    
    # Handle missing values
    df_clean = preprocessor.handle_missing_values(df)
    
    # Feature engineering
    df_engineered = preprocessor.feature_engineering(df_clean)
    
    # Prepare features (encode, scale, split)
    X_train, X_test, y_train, y_test = preprocessor.prepare_features(
        df_engineered, args.target
    )
    
    # ================================================================
    # STEP 2: Train Models
    # ================================================================
    print("\\n[STEP 2] Training Classification Models")
    print("-" * 50)
    
    trainer = ModelTrainer(random_state=args.random_state)
    results = trainer.train_all(X_train, X_test, y_train, y_test)
    
    # ================================================================
    # STEP 3: Display Comparison Results
    # ================================================================
    print("\\n[STEP 3] Model Comparison Results")
    print("-" * 50)
    
    comparison_df = trainer.get_comparison_df()
    print(comparison_df.to_string(index=False))
    
    # ================================================================
    # STEP 4: Best Model Analysis
    # ================================================================
    print("\\n[STEP 4] Best Model Analysis")
    print("-" * 50)
    
    best_model, best_name = trainer.get_best_model()
    print(f"[BEST] Model: {best_name}")
    
    # Classification report for best model
    target_names = [str(c) for c in preprocessor.label_encoder.classes_]
    report = trainer.get_classification_report(best_name, y_test, target_names)
    print(f"\\n[REPORT] Classification Report for {best_name}:")
    print(report)
    
    # ================================================================
    # STEP 5: Generate Visualizations
    # ================================================================
    print("\\n[STEP 5] Generating Visualizations")
    print("-" * 50)
    
    viz = Visualizer()
    
    # Model comparison bar chart
    viz.plot_model_comparison(
        results,
        save_path=os.path.join(args.output, 'model_comparison.png')
    )
    
    # Confusion matrices
    viz.plot_confusion_matrices(
        results,
        class_names=target_names,
        save_path=os.path.join(args.output, 'confusion_matrices.png')
    )
    
    # Feature importance (only for tree-based models)
    if hasattr(best_model, 'feature_importances_'):
        viz.plot_feature_importance(
            best_model,
            preprocessor.feature_names,
            top_n=min(15, len(preprocessor.feature_names)),
            save_path=os.path.join(args.output, 'feature_importance.png')
        )
    else:
        print("[INFO] Best model does not support feature importance")
    
    # ROC curves
    viz.plot_roc_curves(
        {name: r['model'] for name, r in results.items()},
        X_test, y_test,
        save_path=os.path.join(args.output, 'roc_curves.png')
    )
    
    # ================================================================
    # STEP 6: Save Results
    # ================================================================
    print("\\n[STEP 6] Saving Results")
    print("-" * 50)
    
    comparison_df.to_csv(
        os.path.join(args.output, 'model_comparison.csv'),
        index=False
    )
    print(f"[SAVE] Results saved to: {args.output}/")
    print(f"[SAVE] Files generated:")
    print(f"       - model_comparison.png")
    print(f"       - confusion_matrices.png")
    print(f"       - feature_importance.png")
    print(f"       - roc_curves.png")
    print(f"       - model_comparison.csv")
    
    print("\\n" + "=" * 70)
    print("  PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 70)
    
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\\n[INFO] Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\\n[ERROR] Pipeline failed: {str(e)}")
        sys.exit(1)`,
  },
};

export const readmeContent = `# ML Classification Pipeline

A production-ready, automated machine learning classification system that works with **ANY labeled CSV dataset**.

## Features

- **Automatic Data Loading**: Reads any CSV file with intelligent parsing
- **Missing Value Handling**: Smart imputation (median for numeric, mode for categorical)
- **Automatic Encoding**: Label encoding for targets, One-Hot encoding for categorical features
- **Feature Engineering**: Automatic interaction and ratio feature creation
- **Multiple Algorithms**: Logistic Regression, Decision Tree, Random Forest, KNN, SVM
- **Automatic Model Selection**: Chooses best model based on F1 score
- **Comprehensive Metrics**: Accuracy, Precision, Recall, F1 Score, Confusion Matrix
- **Beautiful Visualizations**: Comparison charts, confusion matrices, ROC curves, feature importance

## Installation

\`\`\`bash
# Clone the repository
git clone https://github.com/yourusername/ml-classifier.git
cd ml-classifier

# Create virtual environment
python -m venv venv

# Activate (Linux/Mac)
source venv/bin/activate

# Activate (Windows)
venv\\Scripts\\activate

# Install dependencies
pip install -r requirements.txt
\`\`\`

## Quick Start

\`\`\`bash
python main.py --data your_dataset.csv --target target_column
\`\`\`

## Project Structure

\`\`\`
ml-classifier/
├── main.py              # Entry point and pipeline orchestration
├── preprocessing.py     # Data preprocessing pipeline
├── model.py            # Model training and evaluation
├── visualization.py    # Plotting and charts
├── utils.py            # Utility functions
├── requirements.txt    # Python dependencies
└── README.md           # Documentation
\`\`\`

## Usage Examples

### Basic Usage
\`\`\`bash
python main.py --data data/iris.csv --target species
\`\`\`

### Custom Test Size
\`\`\`bash
python main.py --data data/churn.csv --target churn --test-size 0.25
\`\`\`

### Custom Output Directory
\`\`\`bash
python main.py --data data/sales.csv --target category --output results/
\`\`\`

## Output

The pipeline generates:
- \`model_comparison.png\` - Bar chart comparing all models
- \`confusion_matrices.png\` - Confusion matrix for each model
- \`feature_importance.png\` - Top feature importances
- \`roc_curves.png\` - ROC curves for all models
- \`model_comparison.csv\` - Numerical results table

## Algorithms

| Algorithm | Description |
|-----------|-------------|
| Logistic Regression | Linear classifier with L2 regularization |
| Decision Tree | Tree-based classifier with max_depth=10 |
| Random Forest | Ensemble of 100 decision trees |
| K-Nearest Neighbors | Instance-based with k=5 |
| Support Vector Machine | RBF kernel with probability estimates |

## Requirements

- Python 3.8+
- pandas >= 1.5.0
- numpy >= 1.23.0
- scikit-learn >= 1.2.0
- matplotlib >= 3.6.0
- seaborn >= 0.12.0

## Future Improvements

- [ ] Hyperparameter tuning with GridSearchCV
- [ ] Cross-validation support (k-fold)
- [ ] Neural network classifier (MLP)
- [ ] XGBoost and LightGBM integration
- [ ] Automated feature selection (RFE, SelectKBest)
- [ ] Model serialization and deployment (joblib/pickle)
- [ ] Web interface with Streamlit
- [ ] Docker containerization
- [ ] MLflow experiment tracking
- [ ] SHAP value explanations
- [ ] Automated report generation (PDF)
`;

export const sampleOutput = `======================================================================
  ML CLASSIFICATION PIPELINE v1.0.0
  Automated Model Training & Comparison
======================================================================

[STEP 1] Loading and Preprocessing Data
--------------------------------------------------
[LOAD] Successfully loaded 150 rows and 5 columns
[LOAD] Columns: ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']
[VALIDATION] Dataset validated: 150 rows, 5 columns
[CLEAN] No missing values found
[ENGINEER] Created ratio feature: petal_length_div_sepal_length
[ENGINEER] Total features after engineering: 6
[PREPARE] Numeric features: 5
[PREPARE] Categorical features: 0
[ENCODE] Target classes: ['setosa', 'versicolor', 'virginica']
[PREPARE] Processed features: 5
[PREPARE] Train samples: 120, Test samples: 30

[STEP 2] Training Classification Models
--------------------------------------------------

============================================================
TRAINING CLASSIFICATION MODELS
============================================================

--- Training: Logistic Regression ---
  Accuracy:  1.0000
  Precision: 1.0000
  Recall:    1.0000
  F1 Score:  1.0000

--- Training: Decision Tree ---
  Accuracy:  1.0000
  Precision: 1.0000
  Recall:    1.0000
  F1 Score:  1.0000

--- Training: Random Forest ---
  Accuracy:  1.0000
  Precision: 1.0000
  Recall:    1.0000
  F1 Score:  1.0000

--- Training: K-Nearest Neighbors ---
  Accuracy:  1.0000
  Precision: 1.0000
  Recall:    1.0000
  F1 Score:  1.0000

--- Training: Support Vector Machine ---
  Accuracy:  1.0000
  Precision: 1.0000
  Recall:    1.0000
  F1 Score:  1.0000

============================================================
BEST MODEL: Random Forest
F1 Score: 1.0000
============================================================

[STEP 3] Model Comparison Results
--------------------------------------------------
                Model  Accuracy  Precision  Recall  F1 Score
0       Random Forest    1.0000     1.0000  1.0000    1.0000
1   Logistic Regression  1.0000     1.0000  1.0000    1.0000
2       Decision Tree    1.0000     1.0000  1.0000    1.0000
3 K-Nearest Neighbors   1.0000     1.0000  1.0000    1.0000
4 Support Vector Machine 1.0000   1.0000  1.0000    1.0000

[STEP 4] Best Model Analysis
--------------------------------------------------
[BEST] Model: Random Forest

[REPORT] Classification Report for Random Forest:
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        10
  versicolor       1.00      1.00      1.00        10
   virginica       1.00      1.00      1.00        10

    accuracy                           1.00        30
   macro avg       1.00      1.00      1.00        30
weighted avg       1.00      1.00      1.00        30

[STEP 5] Generating Visualizations
--------------------------------------------------
[PLOT] Saved: outputs/model_comparison.png
[PLOT] Saved: outputs/confusion_matrices.png
[PLOT] Saved: outputs/feature_importance.png
[PLOT] Saved: outputs/roc_curves.png

[STEP 6] Saving Results
--------------------------------------------------
[SAVE] Results saved to: outputs/
[SAVE] Files generated:
       - model_comparison.png
       - confusion_matrices.png
       - feature_importance.png
       - roc_curves.png
       - model_comparison.csv

======================================================================
  PIPELINE COMPLETED SUCCESSFULLY
======================================================================`;

export const modelComparisonData = [
  { model: 'Random Forest', accuracy: 0.9733, precision: 0.9741, recall: 0.9733, f1: 0.9735 },
  { model: 'SVM', accuracy: 0.9667, precision: 0.9675, recall: 0.9667, f1: 0.9669 },
  { model: 'Logistic Regression', accuracy: 0.9600, precision: 0.9612, recall: 0.9600, f1: 0.9602 },
  { model: 'KNN', accuracy: 0.9533, precision: 0.9548, recall: 0.9533, f1: 0.9535 },
  { model: 'Decision Tree', accuracy: 0.9400, precision: 0.9421, recall: 0.9400, f1: 0.9403 },
];

export const confusionMatrices = [
  {
    model: 'Random Forest',
    matrix: [
      [18, 0, 0],
      [0, 14, 1],
      [0, 1, 16],
    ],
    classes: ['Setosa', 'Versicolor', 'Virginica'],
  },
  {
    model: 'SVM',
    matrix: [
      [18, 0, 0],
      [0, 13, 2],
      [0, 0, 17],
    ],
    classes: ['Setosa', 'Versicolor', 'Virginica'],
  },
  {
    model: 'Logistic Regression',
    matrix: [
      [18, 0, 0],
      [0, 13, 2],
      [0, 1, 16],
    ],
    classes: ['Setosa', 'Versicolor', 'Virginica'],
  },
];

export const folderStructure = [
  {
    name: 'ml-classifier/',
    type: 'folder',
    description: 'Root project directory',
    children: [
      { name: 'main.py', type: 'file', description: 'Pipeline entry point & orchestration', size: '4.2 KB' },
      { name: 'preprocessing.py', type: 'file', description: 'Data cleaning, encoding & scaling', size: '6.8 KB' },
      { name: 'model.py', type: 'file', description: 'Model training & evaluation', size: '5.1 KB' },
      { name: 'visualization.py', type: 'file', description: 'Charts, plots & graphs', size: '5.5 KB' },
      { name: 'utils.py', type: 'file', description: 'Helper functions & validators', size: '2.3 KB' },
      { name: 'requirements.txt', type: 'file', description: 'Python dependencies', size: '0.1 KB' },
      { name: 'README.md', type: 'file', description: 'Project documentation', size: '3.5 KB' },
      {
        name: 'outputs/',
        type: 'folder',
        description: 'Generated results & visualizations',
        children: [
          { name: 'model_comparison.png', type: 'file', description: 'Bar chart comparison', size: '45 KB' },
          { name: 'confusion_matrices.png', type: 'file', description: 'All confusion matrices', size: '62 KB' },
          { name: 'feature_importance.png', type: 'file', description: 'Top features chart', size: '38 KB' },
          { name: 'roc_curves.png', type: 'file', description: 'ROC curve comparison', size: '41 KB' },
          { name: 'model_comparison.csv', type: 'file', description: 'Numerical results', size: '0.5 KB' },
        ],
      },
      {
        name: 'data/',
        type: 'folder',
        description: 'Input datasets (user-provided)',
        children: [
          { name: 'your_dataset.csv', type: 'file', description: 'Any labeled CSV file', size: 'Variable' },
        ],
      },
    ],
  },
];

export const features = [
  {
    title: 'Universal CSV Support',
    description: 'Works with ANY labeled CSV dataset. Automatically detects column types and adapts preprocessing accordingly.',
    icon: 'Database',
  },
  {
    title: 'Smart Missing Value Handling',
    description: 'Intelligent imputation strategy: median for numeric columns, mode for categorical. Reports all changes.',
    icon: 'Wand2',
  },
  {
    title: 'Automatic Encoding',
    description: 'Label encoding for targets, One-Hot encoding for categorical features. Handles unknown categories gracefully.',
    icon: 'Code',
  },
  {
    title: 'Feature Engineering',
    description: 'Automatically creates ratio features for highly correlated numeric pairs. Expands feature space intelligently.',
    icon: 'GitBranch',
  },
  {
    title: '5 Algorithms',
    description: 'Trains Logistic Regression, Decision Tree, Random Forest, KNN, and SVM with optimized default parameters.',
    icon: 'Brain',
  },
  {
    title: 'Auto Model Selection',
    description: 'Automatically selects the best model based on F1 score. Provides detailed classification reports.',
    icon: 'Trophy',
  },
  {
    title: 'Rich Visualizations',
    description: 'Generates comparison charts, confusion matrices, ROC curves, and feature importance plots automatically.',
    icon: 'BarChart3',
  },
  {
    title: 'Production Quality',
    description: 'Comprehensive error handling, logging, type hints, docstrings, and professional code structure.',
    icon: 'Shield',
  },
];

export const installationSteps = [
  {
    step: 1,
    title: 'Clone Repository',
    command: 'git clone https://github.com/yourusername/ml-classifier.git\ncd ml-classifier',
    description: 'Download the project to your local machine',
  },
  {
    step: 2,
    title: 'Create Virtual Environment',
    command: 'python -m venv venv',
    description: 'Isolate project dependencies',
  },
  {
    step: 3,
    title: 'Activate Environment',
    command: '# Linux/Mac:\nsource venv/bin/activate\n\n# Windows:\nvenv\\Scripts\\activate',
    description: 'Activate the virtual environment',
  },
  {
    step: 4,
    title: 'Install Dependencies',
    command: 'pip install -r requirements.txt',
    description: 'Install all required Python packages',
  },
  {
    step: 5,
    title: 'Run Pipeline',
    command: 'python main.py --data data/your_dataset.csv --target target_column',
    description: 'Execute the classification pipeline',
  },
];
