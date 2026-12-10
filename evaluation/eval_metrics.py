import os
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    roc_auc_score,
)
import pandas as pd

import xgboost as xgb
from tensorflow.keras.models import load_model

MODELS_DIR = 'models'

MODEL_PATHS = {
    'xgboost': os.path.join(MODELS_DIR, 'xgboost_model.json'),
    'dnn': os.path.join(MODELS_DIR, 'dnn_model.keras'),
    'lstm': os.path.join(MODELS_DIR, 'lstm_model.keras'),
    'hybrid_config': os.path.join(MODELS_DIR, 'hybrid_model.keras'),
}

PROCESSED_DIR = 'data/processed'
OUTPUTS_DIR = 'outputs'


def find_model_file(name_keyword, exts=('.keras', '.h5', '.hdf5', '.json')):
    if not os.path.isdir(MODELS_DIR):
        return None
    name_keyword = name_keyword.lower()
    for fname in os.listdir(MODELS_DIR):
        lower = fname.lower()
        if name_keyword in lower and lower.endswith(exts):
            return os.path.join(MODELS_DIR, fname)
    return None


def load_keras_model(path):
    if not path or not os.path.exists(path):
        raise FileNotFoundError(path)

    last_exc = None
    # Try tensorflow.keras first
    try:
        model = load_model(path, compile=False)
        print(f'Loaded Keras model via tensorflow.keras.load_model: {path}')
        return model
    except Exception as e:
        last_exc = e
        print(f'Tensorflow keras load failed ({e}), trying keras package if available...')

    try:
        from keras.models import load_model as keras_load_model
        model = keras_load_model(path, compile=False)
        print(f'Loaded Keras model via keras.load_model: {path}')
        return model
    except Exception as e:
        last_exc = e
        # Try to load .h5 version if .keras failed
        if path.endswith('.keras'):
            h5_path = path.replace('.keras', '.h5')
            if os.path.exists(h5_path):
                print(f'Trying to load .h5 version instead: {h5_path}')
                try:
                    from tensorflow.keras.models import load_model as tf_load
                    model = tf_load(h5_path, compile=False)
                    print(f'Loaded Keras model from .h5: {h5_path}')
                    return model
                except Exception as e2:
                    print(f'Failed to load .h5 version: {e2}')

    raise last_exc


def normalize_predictions(y_pred):
    if isinstance(y_pred, np.ndarray) and y_pred.ndim > 1:
        if y_pred.shape[1] > 1:
            y_pred = np.argmax(y_pred, axis=1)
        else:
            y_pred = (y_pred >= 0.5).astype(int).reshape(-1)

    if isinstance(y_pred, np.ndarray) and y_pred.dtype.kind in 'fc' and y_pred.ndim == 1:
        unique = np.unique(y_pred)
        if len(unique) <= 2 and np.all((y_pred >= 0) & (y_pred <= 1)):
            y_pred = (y_pred >= 0.5).astype(int)

    return y_pred


def evaluate(y_true, y_pred, model_name):
    y_pred = normalize_predictions(np.array(y_pred))

    acc = accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    prec_weighted = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall_weighted = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    print('==============================')
    print(f'Model: {model_name}')
    print('==============================')
    print(f'Accuracy             : {acc:.4f}')
    print(f'Precision (macro)    : {prec_macro:.4f}')
    print(f'Recall (macro)       : {recall_macro:.4f}')
    print(f'F1-score (macro)     : {f1_macro:.4f}')
    print(f'Precision (weighted) : {prec_weighted:.4f}')
    print(f'Recall (weighted)    : {recall_weighted:.4f}')
    print(f'F1-score (weighted)  : {f1_weighted:.4f}')

    print('Classification Report:')
    print(classification_report(y_true, y_pred, zero_division=0))
    print('Confusion Matrix:')
    cm = confusion_matrix(y_true, y_pred)
    print(cm)
    
    # Return metrics as dictionary
    metrics = {
        'model_name': model_name,
        'accuracy': acc,
        'precision_macro': prec_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'precision_weighted': prec_weighted,
        'recall_weighted': recall_weighted,
        'f1_weighted': f1_weighted,
        'confusion_matrix': cm,
        'y_pred': y_pred,
        'y_true': y_true,
    }
    
    return metrics


def plot_metric_comparison(results_dict):
    """Generate bar charts comparing metrics across all models."""
    if not results_dict:
        print("No results to plot")
        return
    
    models = list(results_dict.keys())
    metrics_to_plot = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
    axes = axes.flatten()
    
    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx]
        values = [results_dict[model][metric] for model in models]
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'][:len(models)]
        
        bars = ax.bar(models, values, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
        ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=11)
        ax.set_ylim([0, 1.0])
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    output_path = os.path.join(OUTPUTS_DIR, 'metrics_comparison.png')
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def plot_confusion_matrices(results_dict):
    """Generate confusion matrix heatmaps for all models."""
    if not results_dict:
        print("No results to plot")
        return
    
    models = list(results_dict.keys())
    num_models = len(models)
    cols = min(2, num_models)
    rows = (num_models + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(12, 4 * rows))
    if num_models == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    fig.suptitle('Confusion Matrices', fontsize=16, fontweight='bold')
    
    for idx, model in enumerate(models):
        cm = results_dict[model]['confusion_matrix']
        ax = axes[idx]
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, 
                   cbar=True, square=True, linewidths=1, linecolor='gray')
        ax.set_title(f'{model}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
    
    # Hide extra subplots if any
    for idx in range(num_models, len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    output_path = os.path.join(OUTPUTS_DIR, 'confusion_matrices.png')
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def plot_radar_chart(results_dict):
    """Generate radar chart comparing multiple metrics."""
    if not results_dict:
        print("No results to plot")
        return
    
    models = list(results_dict.keys())
    metrics = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
    num_metrics = len(metrics)
    
    angles = np.linspace(0, 2 * np.pi, num_metrics, endpoint=False).tolist()
    angles += angles[:1]  # Complete the circle
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'][:len(models)]
    
    for model_idx, model in enumerate(models):
        values = [results_dict[model][metric] for metric in metrics]
        values += values[:1]  # Complete the circle
        
        ax.plot(angles, values, 'o-', linewidth=2, label=model, 
               color=colors[model_idx], markersize=8)
        ax.fill(angles, values, alpha=0.15, color=colors[model_idx])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics], fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
    
    fig.suptitle('Multi-Metric Model Comparison (Radar Chart)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    output_path = os.path.join(OUTPUTS_DIR, 'radar_chart.png')
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def plot_all_metrics_comparison(results_dict):
    """Generate a comprehensive comparison of all metrics (weighted and macro)."""
    if not results_dict:
        print("No results to plot")
        return
    
    models = list(results_dict.keys())
    metrics_data = {
        'Accuracy': [results_dict[m]['accuracy'] for m in models],
        'Precision (Macro)': [results_dict[m]['precision_macro'] for m in models],
        'Recall (Macro)': [results_dict[m]['recall_macro'] for m in models],
        'F1-Score (Macro)': [results_dict[m]['f1_macro'] for m in models],
        'Precision (Weighted)': [results_dict[m]['precision_weighted'] for m in models],
        'Recall (Weighted)': [results_dict[m]['recall_weighted'] for m in models],
        'F1-Score (Weighted)': [results_dict[m]['f1_weighted'] for m in models],
    }
    
    df = pd.DataFrame(metrics_data, index=models)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(models))
    width = 0.12
    colors = plt.cm.Set3(np.linspace(0, 1, len(metrics_data)))
    
    for idx, (metric, values) in enumerate(metrics_data.items()):
        offset = width * (idx - len(metrics_data)/2 + 0.5)
        bars = ax.bar(x + offset, values, width, label=metric, alpha=0.8, 
                     color=colors[idx], edgecolor='black', linewidth=0.5)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}', ha='center', va='bottom', fontsize=7, rotation=0)
    
    ax.set_xlabel('Models', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Comprehensive Metrics Comparison Across All Models', 
                fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.legend(loc='lower right', fontsize=10)
    ax.set_ylim([0, 1.05])
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(OUTPUTS_DIR, 'all_metrics_comparison.png')
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def load_xgboost(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    
    try:
        # Try Booster first (more reliable for newer XGBoost format)
        booster = xgb.Booster()
        booster.load_model(path)
        print(f'Loaded XGBoost as Booster from {path}')
        return booster
    except Exception as e:
        print(f'XGBoost Booster load failed ({e}), trying XGBClassifier...')
        try:
            model = xgb.XGBClassifier()
            model.load_model(path)
            print(f'Loaded XGBoost as XGBClassifier from {path}')
            return model
        except Exception as ex:
            print(f'XGBoost XGBClassifier load failed ({ex})')
            # Try loading with JSON parser
            try:
                import json
                with open(path, 'r') as f:
                    model_dict = json.load(f)
                print(f'Loaded XGBoost JSON model from {path} (dict format)')
                return model_dict
            except Exception as e3:
                print(f'XGBoost JSON load failed ({e3})')
                return None


def xgboost_predict_proba(model, X):
    if isinstance(model, xgb.XGBClassifier):
        return model.predict_proba(X)
    if isinstance(model, xgb.Booster):
        dmatrix = xgb.DMatrix(X)
        probs = model.predict(dmatrix)
        if probs.ndim == 1:
            probs = np.vstack(([1 - p for p in probs], probs)).T
        return probs
    if isinstance(model, dict):
        print("Warning: XGBoost model loaded as JSON dict - predictions not available")
        return None
    raise ValueError('Unsupported xgboost model instance')


def xgboost_predict(model, X):
    probs = xgboost_predict_proba(model, X)
    if probs.ndim == 1:
        return (probs >= 0.5).astype(int)
    return np.argmax(probs, axis=1)


if __name__ == '__main__':
    # Create output directory if it doesn't exist
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    
    X_test = np.load(os.path.join(PROCESSED_DIR, 'X_test.npy'))
    y_test = np.load(os.path.join(PROCESSED_DIR, 'y_test.npy'))

    results = {}  # Dictionary to store all model results
    
    # ============= XGBoost Evaluation =============
    xgb_model = None
    try:
        xgb_model = load_xgboost(MODEL_PATHS['xgboost'])
        if xgb_model is not None:
            y_pred_xgb = xgboost_predict(xgb_model, X_test)
            results['XGBoost'] = evaluate(y_test, y_pred_xgb, 'XGBoost')
        else:
            print('Skipping XGBoost: model failed to load')
    except Exception as e:
        print(f'Error evaluating XGBoost: {e}')

    # ============= DNN Evaluation =============
    dnn_model = None
    dnn_path = MODEL_PATHS.get('dnn')
    if not dnn_path or not os.path.exists(dnn_path):
        dnn_path = find_model_file('dnn')
    if dnn_path and os.path.exists(dnn_path):
        try:
            dnn_model = load_keras_model(dnn_path)
            y_pred_dnn = dnn_model.predict(X_test)
            y_pred_dnn = normalize_predictions(y_pred_dnn)
            results['DNN'] = evaluate(y_test, y_pred_dnn, 'DNN')
        except Exception as e:
            print(f'Error evaluating DNN: {e}')
    else:
        print(f"Skipping DNN: file not found at {MODEL_PATHS.get('dnn')} or {dnn_path}")

    # ============= LSTM Evaluation =============
    lstm_model = None
    lstm_path = MODEL_PATHS.get('lstm')
    if not lstm_path or not os.path.exists(lstm_path):
        lstm_path = find_model_file('lstm')
    if lstm_path and os.path.exists(lstm_path):
        try:
            lstm_model = load_keras_model(lstm_path)
            X_test_lstm = X_test.reshape((X_test.shape[0], 1, X_test.shape[1])) if X_test.ndim == 2 else X_test
            y_pred_lstm = lstm_model.predict(X_test_lstm)
            y_pred_lstm = normalize_predictions(y_pred_lstm)
            results['LSTM'] = evaluate(y_test, y_pred_lstm, 'LSTM')
        except Exception as e:
            print(f'Error evaluating LSTM: {e}')
    else:
        print(f"Skipping LSTM: file not found at {MODEL_PATHS.get('lstm')} or {lstm_path}")

    # ============= Hybrid Model Evaluation =============
    if not os.path.exists(MODEL_PATHS['hybrid_config']):
        print(f"Skipping Hybrid: hybrid config not found at {MODEL_PATHS['hybrid_config']}")
    else:
        try:
            hybrid_meta = joblib.load(MODEL_PATHS['hybrid_config'])
            alpha = float(hybrid_meta.get('alpha', 0.6))
            beta = float(hybrid_meta.get('beta', 0.4))

            if xgb_model is None:
                xgb_model = load_xgboost(MODEL_PATHS['xgboost'])
            if lstm_model is None:
                if not lstm_path or not os.path.exists(lstm_path):
                    raise FileNotFoundError('LSTM model required for hybrid missing')
                lstm_model = load_keras_model(lstm_path)

            xgb_proba = xgboost_predict_proba(xgb_model, X_test)
            X_test_lstm = X_test.reshape((X_test.shape[0], 1, X_test.shape[1])) if X_test.ndim == 2 else X_test
            lstm_proba = lstm_model.predict(X_test_lstm)
            if lstm_proba.ndim == 1:
                lstm_proba = np.vstack(([1 - p for p in lstm_proba], lstm_proba)).T

            if xgb_proba.shape != lstm_proba.shape:
                raise ValueError(f'Proba shape mismatch: xgb {xgb_proba.shape}, lstm {lstm_proba.shape}')

            hybrid_proba = alpha * xgb_proba + beta * lstm_proba
            y_pred_hybrid = np.argmax(hybrid_proba, axis=1)
            results['Hybrid'] = evaluate(y_test, y_pred_hybrid, 'Hybrid')
        except Exception as e:
            print(f'Error evaluating Hybrid: {e}')
    
    # ============= Generate Visualizations =============
    print("\n" + "="*50)
    print("Generating visualizations...")
    print("="*50)
    
    if results:
        print("\nGenerating individual metric comparison chart...")
        plot_metric_comparison(results)
        
        print("Generating confusion matrices...")
        plot_confusion_matrices(results)
        
        print("Generating radar chart...")
        plot_radar_chart(results)
        
        print("Generating comprehensive metrics comparison...")
        plot_all_metrics_comparison(results)
        
        print("\n" + "="*50)
        print("All visualizations generated successfully!")
        print(f"Output saved to: {OUTPUTS_DIR}")
        print("="*50)
    else:
        print("No results to visualize. Please check model loading and evaluation.")
