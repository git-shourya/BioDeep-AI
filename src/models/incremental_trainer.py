# Incremental Marine Species Trainer
# Trains CNN and Random Forest models on large-scale marine sequence data

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv1D, GlobalMaxPooling1D, Dense, Dropout, Input, Concatenate
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.cluster import KMeans
import joblib
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

class IncrementalMarineTrainer:
    """Incremental trainer for marine species classification"""
    
    def __init__(self, feature_dir=None, model_dir=None):
        # Get project root
        self.project_root = Path(__file__).parent.parent.parent
        
        # Set paths
        if feature_dir is None:
            self.feature_dir = self.project_root / "data" / "processed" / "marine_features"
        else:
            self.feature_dir = Path(feature_dir)
            
        if model_dir is None:
            self.model_dir = self.project_root / "results" / "models"
        else:
            self.model_dir = Path(model_dir)
        
        # Create directories
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        # Models
        self.cnn_model = None
        self.rf_model = None
        self.ensemble_weights = {'cnn': 0.6, 'rf': 0.4}
        
        # Training parameters
        self.batch_size = 32
        self.epochs = 50
        self.validation_split = 0.2
        
        print(f"Incremental Marine Trainer Initialized")
        print(f"Feature directory: {self.feature_dir}")
        print(f"Model directory: {self.model_dir}")
    
    def create_cnn_model(self, input_shape, num_classes):
        """Create CNN model for sequence classification"""
        
        model = Sequential([
            # First conv block
            Conv1D(64, kernel_size=8, activation='relu', input_shape=input_shape),
            Conv1D(64, kernel_size=8, activation='relu'),
            GlobalMaxPooling1D(),
            
            # Dense layers
            Dense(128, activation='relu'),
            Dropout(0.5),
            Dense(64, activation='relu'),
            Dropout(0.3),
            Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def create_ensemble_model(self, cnn_input_shape, rf_input_shape, num_classes):
        """Create ensemble model combining CNN and traditional features"""
        
        # CNN branch for sequence embeddings
        cnn_input = Input(shape=cnn_input_shape, name='sequence_input')
        cnn_conv1 = Conv1D(64, 8, activation='relu')(cnn_input)
        cnn_conv2 = Conv1D(64, 8, activation='relu')(cnn_conv1)
        cnn_pool = GlobalMaxPooling1D()(cnn_conv2)
        cnn_dense = Dense(64, activation='relu')(cnn_pool)
        cnn_dropout = Dropout(0.3)(cnn_dense)
        
        # Traditional features branch
        rf_input = Input(shape=(rf_input_shape,), name='traditional_input')
        rf_dense1 = Dense(128, activation='relu')(rf_input)
        rf_dropout1 = Dropout(0.3)(rf_dense1)
        rf_dense2 = Dense(64, activation='relu')(rf_dropout1)
        rf_dropout2 = Dropout(0.3)(rf_dense2)
        
        # Combine branches
        combined = Concatenate()([cnn_dropout, rf_dropout2])
        combined_dense = Dense(128, activation='relu')(combined)
        combined_dropout = Dropout(0.5)(combined_dense)
        
        # Output layer
        output = Dense(num_classes, activation='softmax')(combined_dropout)
        
        # Create model
        model = Model(inputs=[cnn_input, rf_input], outputs=output)
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def load_feature_batch(self, batch_file):
        """Load a single feature batch"""
        
        print(f"Loading {batch_file}")
        
        data = np.load(batch_file, allow_pickle=True)
        
        return {
            'traditional_features': data['traditional_features'],
            'sequence_embeddings': data['sequence_embeddings'],
            'labels': data['labels'],
            'taxonomies': data['taxonomies']
        }
    
    def train_models(self):
        """Train both CNN and Random Forest models"""
        
        print("Starting model training...")
        
        # Find all training feature files
        train_files = sorted(list(self.feature_dir.glob("train_features_*.npz")))
        
        if not train_files:
            print("No training feature files found!")
            print(f"Expected location: {self.feature_dir}")
            print("Please run feature extraction first.")
            return None
        
        print(f"Found {len(train_files)} training batches")
        
        # Load first batch to get dimensions
        first_batch = self.load_feature_batch(train_files[0])
        
        # Get dimensions
        sequence_shape = first_batch['sequence_embeddings'].shape[1:]
        traditional_shape = first_batch['traditional_features'].shape[1]
        num_classes = len(np.unique(first_batch['labels']))
        
        print(f"Data dimensions:")
        print(f"  Sequence shape: {sequence_shape}")
        print(f"  Traditional features: {traditional_shape}")
        print(f"  Number of classes: {num_classes}")
        
        # Create models
        print("Creating models...")
        self.cnn_model = self.create_cnn_model(sequence_shape, num_classes)
        self.rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        )
        
        # Training callbacks
        callbacks = [
            ModelCheckpoint(
                str(self.model_dir / "best_cnn_model.h5"),
                save_best_only=True,
                monitor='val_accuracy',
                mode='max'
            ),
            EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True
            ),
            ReduceLROnPlateau(
                monitor='val_accuracy',
                factor=0.5,
                patience=5,
                min_lr=1e-7
            )
        ]
        
        # Incremental training
        print("Starting incremental training...")
        
        # Collect all data for Random Forest (it needs all data at once)
        all_traditional_features = []
        all_labels = []
        
        for i, batch_file in enumerate(train_files):
            print(f"\nProcessing batch {i+1}/{len(train_files)}: {batch_file.name}")
            
            batch_data = self.load_feature_batch(batch_file)
            
            # Add to Random Forest data
            all_traditional_features.append(batch_data['traditional_features'])
            all_labels.append(batch_data['labels'])
            
            # Train CNN incrementally
            if i == 0:
                # Initial training
                history = self.cnn_model.fit(
                    batch_data['sequence_embeddings'],
                    batch_data['labels'],
                    batch_size=self.batch_size,
                    epochs=self.epochs,
                    validation_split=self.validation_split,
                    callbacks=callbacks,
                    verbose=1
                )
            else:
                # Continue training
                history = self.cnn_model.fit(
                    batch_data['sequence_embeddings'],
                    batch_data['labels'],
                    batch_size=self.batch_size,
                    epochs=10,  # Fewer epochs for incremental updates
                    validation_split=self.validation_split,
                    callbacks=callbacks,
                    verbose=1
                )
            
            print(f"Batch {i+1} CNN training complete")
        
        # Train Random Forest on all data
        print("\nTraining Random Forest on all traditional features...")
        
        all_traditional_features = np.vstack(all_traditional_features)
        all_labels = np.concatenate(all_labels)
        
        print(f"Random Forest training data shape: {all_traditional_features.shape}")
        
        self.rf_model.fit(all_traditional_features, all_labels)
        
        # Save models
        self.save_models()
        
        print("\nModel training complete!")
        
        return {
            'cnn_model': self.cnn_model,
            'rf_model': self.rf_model,
            'num_classes': num_classes
        }
    
    def evaluate_models(self):
        """Evaluate models on validation and test data"""
        
        print("Evaluating models...")
        
        # Load validation data
        val_file = self.feature_dir / "val_features_combined.npz"
        test_file = self.feature_dir / "test_features_combined.npz"
        
        results = {}
        
        for split_name, data_file in [('validation', val_file), ('test', test_file)]:
            if not data_file.exists():
                print(f"No {split_name} data found at {data_file}")
                continue
            
            print(f"\nEvaluating on {split_name} data...")
            
            data = self.load_feature_batch(data_file)
            
            # CNN predictions
            cnn_pred_proba = self.cnn_model.predict(data['sequence_embeddings'], verbose=0)
            cnn_pred = np.argmax(cnn_pred_proba, axis=1)
            cnn_accuracy = accuracy_score(data['labels'], cnn_pred)
            
            # Random Forest predictions
            rf_pred_proba = self.rf_model.predict_proba(data['traditional_features'])
            rf_pred = np.argmax(rf_pred_proba, axis=1)
            rf_accuracy = accuracy_score(data['labels'], rf_pred)
            
            # Ensemble predictions
            ensemble_proba = (self.ensemble_weights['cnn'] * cnn_pred_proba + 
                            self.ensemble_weights['rf'] * rf_pred_proba)
            ensemble_pred = np.argmax(ensemble_proba, axis=1)
            ensemble_accuracy = accuracy_score(data['labels'], ensemble_pred)
            
            results[split_name] = {
                'cnn_accuracy': cnn_accuracy,
                'rf_accuracy': rf_accuracy,
                'ensemble_accuracy': ensemble_accuracy,
                'true_labels': data['labels'],
                'cnn_predictions': cnn_pred,
                'rf_predictions': rf_pred,
                'ensemble_predictions': ensemble_pred,
                'taxonomies': data['taxonomies']
            }
            
            print(f"{split_name.capitalize()} Results:")
            print(f"  CNN Accuracy: {cnn_accuracy:.4f}")
            print(f"  Random Forest Accuracy: {rf_accuracy:.4f}")
            print(f"  Ensemble Accuracy: {ensemble_accuracy:.4f}")
        
        # Save results
        results_file = self.model_dir / "evaluation_results.json"
        
        # Convert numpy arrays to lists for JSON serialization
        json_results = {}
        for split_name, split_results in results.items():
            json_results[split_name] = {
                'cnn_accuracy': float(split_results['cnn_accuracy']),
                'rf_accuracy': float(split_results['rf_accuracy']),
                'ensemble_accuracy': float(split_results['ensemble_accuracy'])
            }
        
        with open(results_file, 'w') as f:
            json.dump(json_results, f, indent=2)
        
        print(f"\nResults saved to: {results_file}")
        
        return results
    
    def discover_novel_taxa(self, confidence_threshold=0.7, n_clusters=20):
        """Discover potential novel taxa using clustering"""
        
        print(f"Discovering novel taxa (confidence < {confidence_threshold})")
        
        # Load test data
        test_file = self.feature_dir / "test_features_combined.npz"
        
        if not test_file.exists():
            print("No test data found for novel taxa discovery")
            return None
        
        data = self.load_feature_batch(test_file)
        
        # Get model predictions and confidence
        cnn_proba = self.cnn_model.predict(data['sequence_embeddings'], verbose=0)
        rf_proba = self.rf_model.predict_proba(data['traditional_features'])
        
        ensemble_proba = (self.ensemble_weights['cnn'] * cnn_proba + 
                         self.ensemble_weights['rf'] * rf_proba)
        
        max_confidence = np.max(ensemble_proba, axis=1)
        
        # Find low confidence sequences
        low_confidence_mask = max_confidence < confidence_threshold
        novel_sequences = data['traditional_features'][low_confidence_mask]
        novel_taxonomies = data['taxonomies'][low_confidence_mask]
        
        print(f"Found {len(novel_sequences)} potential novel sequences")
        
        if len(novel_sequences) < 10:
            print("Too few novel sequences for clustering")
            return None
        
        # Cluster novel sequences
        n_clusters = min(n_clusters, len(novel_sequences) // 5)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        clusters = kmeans.fit_predict(novel_sequences)
        
        # Analyze clusters
        cluster_info = {}
        for cluster_id in range(n_clusters):
            cluster_mask = clusters == cluster_id
            cluster_taxonomies = novel_taxonomies[cluster_mask]
            
            cluster_info[int(cluster_id)] = {
                'size': int(np.sum(cluster_mask)),
                'taxonomies': cluster_taxonomies.tolist(),
                'representative_taxonomy': str(cluster_taxonomies[0]) if len(cluster_taxonomies) > 0 else 'Unknown'
            }
        
        print(f"Created {n_clusters} novel taxa clusters")
        
        # Save novel taxa results
        novel_taxa_file = self.model_dir / "novel_taxa_results.json"
        
        with open(novel_taxa_file, 'w') as f:
            json.dump({
                'confidence_threshold': confidence_threshold,
                'n_clusters': n_clusters,
                'total_novel_sequences': len(novel_sequences),
                'cluster_info': cluster_info
            }, f, indent=2)
        
        print(f"Novel taxa results saved to: {novel_taxa_file}")
        
        return cluster_info
    
    def save_models(self):
        """Save trained models"""
        
        # Save CNN model
        cnn_path = self.model_dir / "marine_cnn_model.h5"
        self.cnn_model.save(cnn_path)
        
        # Save Random Forest model
        rf_path = self.model_dir / "marine_rf_model.pkl"
        joblib.dump(self.rf_model, rf_path)
        
        # Save ensemble weights
        ensemble_path = self.model_dir / "ensemble_config.json"
        with open(ensemble_path, 'w') as f:
            json.dump(self.ensemble_weights, f, indent=2)
        
        print(f"Models saved:")
        print(f"  CNN: {cnn_path}")
        print(f"  Random Forest: {rf_path}")
        print(f"  Ensemble config: {ensemble_path}")
    
    def load_models(self):
        """Load pre-trained models"""
        
        cnn_path = self.model_dir / "marine_cnn_model.h5"
        rf_path = self.model_dir / "marine_rf_model.pkl"
        ensemble_path = self.model_dir / "ensemble_config.json"
        
        if cnn_path.exists():
            self.cnn_model = tf.keras.models.load_model(cnn_path)
            print(f"CNN model loaded from {cnn_path}")
        
        if rf_path.exists():
            self.rf_model = joblib.load(rf_path)
            print(f"Random Forest model loaded from {rf_path}")
        
        if ensemble_path.exists():
            with open(ensemble_path, 'r') as f:
                self.ensemble_weights = json.load(f)
            print(f"Ensemble config loaded from {ensemble_path}")
        
        return self.cnn_model is not None and self.rf_model is not None

def main():
    """Main training pipeline"""
    
    print("BioDeep AI - Incremental Marine Trainer")
    print("=" * 50)
    
    # Initialize trainer
    trainer = IncrementalMarineTrainer()
    
    # Train models
    training_results = trainer.train_models()
    
    if training_results is None:
        print("Training failed. Please check feature extraction.")
        return
    
    # Evaluate models
    evaluation_results = trainer.evaluate_models()
    
    # Discover novel taxa
    novel_taxa = trainer.discover_novel_taxa()
    
    print("\nTraining pipeline complete!")
    print(f"Models saved in: {trainer.model_dir}")
    
    if evaluation_results and 'test' in evaluation_results:
        test_acc = evaluation_results['test']['ensemble_accuracy']
        print(f"Final test accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")

if __name__ == "__main__":
    main()