# Batch Feature Extractor for BioDeep AI
# Processes enhanced batches and extracts comprehensive features for ML training

import pandas as pd
import numpy as np
from pathlib import Path
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, mutual_info_classif
import warnings
warnings.filterwarnings('ignore')

class BatchFeatureExtractor:
    """Extract comprehensive features from preprocessed marine sequence batches"""
    
    def __init__(self, output_dir=None):
        # Get project root
        self.project_root = Path(__file__).parent.parent.parent
        
        # Set paths
        if output_dir is None:
            self.output_dir = self.project_root / "data" / "processed" / "marine_features"
        else:
            self.output_dir = Path(output_dir)
        
        self.batch_dir = self.project_root / "data" / "processed" / "comprehensive_marine_batches" / "enhanced_batches"
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Feature extractors
        self.kmer_vectorizers = {}
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_selector = None
        
        # Processing parameters
        self.max_features_per_kmer = 1000  # Reduced for speed
        self.target_length = 500
        
        print(f"Batch Feature Extractor Initialized")
        print(f"Input directory: {self.batch_dir}")
        print(f"Output directory: {self.output_dir}")
    
    def extract_kmer_features(self, sequences, k_values=[3, 4]):
        """Extract k-mer features with TF-IDF weighting"""
        
        print(f"Extracting k-mer features for k={k_values}")
        
        kmer_features = []
        
        for k in k_values:
            # Convert sequences to k-mer strings
            kmer_sequences = []
            for seq in sequences:
                if len(seq) >= k:
                    kmers = []
                    for i in range(len(seq) - k + 1):
                        kmers.append(seq[i:i+k])
                    kmer_sequences.append(' '.join(kmers))
                else:
                    kmer_sequences.append('')
            
            # Use TF-IDF vectorizer
            if k not in self.kmer_vectorizers:
                self.kmer_vectorizers[k] = TfidfVectorizer(
                    max_features=self.max_features_per_kmer,
                    min_df=2,
                    max_df=0.95,
                    token_pattern=r'[ATCG]+',
                    sublinear_tf=True
                )
                kmer_matrix = self.kmer_vectorizers[k].fit_transform(kmer_sequences)
            else:
                kmer_matrix = self.kmer_vectorizers[k].transform(kmer_sequences)
            
            kmer_features.append(kmer_matrix.toarray())
        
        # Combine all k-mer features
        if len(kmer_features) > 1:
            combined_kmers = np.hstack(kmer_features)
        else:
            combined_kmers = kmer_features[0]
        
        print(f"Combined k-mer features shape: {combined_kmers.shape}")
        return combined_kmers
    
    def extract_sequence_features(self, sequences):
        """Extract basic sequence features"""
        
        features = []
        
        for seq in sequences:
            seq_features = []
            
            # Basic composition
            seq_features.append(len(seq))  # Length
            seq_features.append((seq.count('G') + seq.count('C')) / len(seq))  # GC content
            
            # Nucleotide frequencies
            for base in ['A', 'T', 'G', 'C']:
                seq_features.append(seq.count(base) / len(seq))
            
            # Dinucleotide frequencies (top 8 most common)
            common_dinucs = ['AT', 'TA', 'GC', 'CG', 'AA', 'TT', 'GG', 'CC']
            for dinuc in common_dinucs:
                count = seq.count(dinuc)
                seq_features.append(count / (len(seq) - 1) if len(seq) > 1 else 0)
            
            features.append(seq_features)
        
        features_array = np.array(features)
        print(f"Sequence features shape: {features_array.shape}")
        
        return features_array
    
    def create_sequence_embeddings(self, sequences, max_length=500):
        """Create one-hot encoded sequences for CNN"""
        
        base_to_num = {'A': 0, 'T': 1, 'G': 2, 'C': 3, 'N': 4}
        embeddings = []
        
        for seq in sequences:
            # Standardize length
            if len(seq) > max_length:
                start = (len(seq) - max_length) // 2
                seq = seq[start:start + max_length]
            else:
                seq = seq.ljust(max_length, 'N')
            
            # One-hot encode
            encoding = np.zeros((max_length, 5))  # 5 for A,T,G,C,N
            for i, base in enumerate(seq):
                if base in base_to_num:
                    encoding[i, base_to_num[base]] = 1
                else:
                    encoding[i, 4] = 1  # Unknown as N
            
            embeddings.append(encoding)
        
        embeddings_array = np.array(embeddings)
        print(f"Sequence embeddings shape: {embeddings_array.shape}")
        
        return embeddings_array
    
    def prepare_labels(self, taxonomies):
        """Prepare encoded labels"""
        
        if not hasattr(self.label_encoder, 'classes_'):
            encoded_labels = self.label_encoder.fit_transform(taxonomies)
        else:
            encoded_labels = self.label_encoder.transform(taxonomies)
        
        print(f"Labels encoded: {len(set(encoded_labels))} unique classes")
        return encoded_labels
    
    def process_single_batch(self, batch_file, is_training=True):
        """Process a single batch file"""
        
        print(f"Processing batch: {batch_file.name}")
        
        # Load batch data
        df = pd.read_csv(batch_file)
        
        sequences = df['sequence'].tolist()
        taxonomies = df['taxonomy'].tolist()
        
        print(f"Loaded {len(sequences)} sequences")
        
        # Extract features
        print("Extracting k-mer features...")
        kmer_features = self.extract_kmer_features(sequences)
        
        print("Extracting sequence features...")
        sequence_features = self.extract_sequence_features(sequences)
        
        print("Creating sequence embeddings...")
        sequence_embeddings = self.create_sequence_embeddings(sequences)
        
        # Combine traditional features
        traditional_features = np.hstack([kmer_features, sequence_features])
        
        # Prepare labels
        labels = self.prepare_labels(taxonomies)
        
        # Scale features if training
        if is_training and not hasattr(self.scaler, 'scale_'):
            traditional_features = self.scaler.fit_transform(traditional_features)
        elif hasattr(self.scaler, 'scale_'):
            traditional_features = self.scaler.transform(traditional_features)
        
        print(f"Final traditional features shape: {traditional_features.shape}")
        
        return {
            'traditional_features': traditional_features,
            'sequence_embeddings': sequence_embeddings,
            'labels': labels,
            'taxonomies': np.array(taxonomies),
            'batch_name': batch_file.stem
        }
    
    def process_all_batches(self):
        """Process all available batches"""
        
        if not self.batch_dir.exists():
            print(f"Error: Batch directory not found: {self.batch_dir}")
            print("Make sure the batch processing has completed first!")
            return
        
        # Find all batch files
        train_files = sorted(list(self.batch_dir.glob("enhanced_train_batch_*.csv")))
        val_files = sorted(list(self.batch_dir.glob("enhanced_val_batch_*.csv")))
        test_files = sorted(list(self.batch_dir.glob("enhanced_test_batch_*.csv")))
        
        print(f"Found batches:")
        print(f"  Training: {len(train_files)} files")
        print(f"  Validation: {len(val_files)} files") 
        print(f"  Test: {len(test_files)} files")
        
        if len(train_files) == 0:
            print("No batch files found. Please run batch processing first.")
            return
        
        # Process training batches
        print("\nProcessing training batches...")
        for i, batch_file in enumerate(train_files):
            try:
                features = self.process_single_batch(batch_file, is_training=(i == 0))
                
                # Save features
                output_file = self.output_dir / f"train_features_{features['batch_name']}.npz"
                np.savez_compressed(output_file, **features)
                
                print(f"Saved: {output_file}")
                
            except Exception as e:
                print(f"Error processing {batch_file}: {e}")
                continue
        
        # Process validation batches
        print("\nProcessing validation batches...")
        val_features_list = []
        for batch_file in val_files:
            try:
                features = self.process_single_batch(batch_file, is_training=False)
                val_features_list.append(features)
            except Exception as e:
                print(f"Error processing {batch_file}: {e}")
                continue
        
        # Combine validation features
        if val_features_list:
            combined_val_features = self.combine_features(val_features_list)
            val_output_file = self.output_dir / "val_features_combined.npz"
            np.savez_compressed(val_output_file, **combined_val_features)
            print(f"Saved combined validation features: {val_output_file}")
        
        # Process test batches
        print("\nProcessing test batches...")
        test_features_list = []
        for batch_file in test_files:
            try:
                features = self.process_single_batch(batch_file, is_training=False)
                test_features_list.append(features)
            except Exception as e:
                print(f"Error processing {batch_file}: {e}")
                continue
        
        # Combine test features
        if test_features_list:
            combined_test_features = self.combine_features(test_features_list)
            test_output_file = self.output_dir / "test_features_combined.npz"
            np.savez_compressed(test_output_file, **combined_test_features)
            print(f"Saved combined test features: {test_output_file}")
        
        # Save extractors
        self.save_extractors()
        
        print(f"\nFeature extraction complete!")
        print(f"All features saved in: {self.output_dir}")
    
    def combine_features(self, features_list):
        """Combine multiple feature dictionaries"""
        
        if not features_list:
            return {}
        
        combined = {
            'traditional_features': np.vstack([f['traditional_features'] for f in features_list]),
            'sequence_embeddings': np.vstack([f['sequence_embeddings'] for f in features_list]),
            'labels': np.concatenate([f['labels'] for f in features_list]),
            'taxonomies': np.concatenate([f['taxonomies'] for f in features_list])
        }
        
        return combined
    
    def save_extractors(self):
        """Save fitted extractors for future use"""
        
        extractors = {
            'kmer_vectorizers': self.kmer_vectorizers,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'feature_selector': self.feature_selector
        }
        
        extractor_file = self.output_dir / "feature_extractors.pkl"
        joblib.dump(extractors, extractor_file)
        print(f"Feature extractors saved: {extractor_file}")
    
    def load_extractors(self):
        """Load pre-fitted extractors"""
        
        extractor_file = self.output_dir / "feature_extractors.pkl"
        
        if extractor_file.exists():
            extractors = joblib.load(extractor_file)
            
            self.kmer_vectorizers = extractors['kmer_vectorizers']
            self.scaler = extractors['scaler']
            self.label_encoder = extractors['label_encoder']
            self.feature_selector = extractors['feature_selector']
            
            print(f"Feature extractors loaded from: {extractor_file}")
            return True
        else:
            print(f"No saved extractors found at: {extractor_file}")
            return False

def main():
    """Main function to run feature extraction"""
    
    print("BioDeep AI - Batch Feature Extractor")
    print("=" * 50)
    
    # Initialize extractor
    extractor = BatchFeatureExtractor()
    
    # Process all batches
    extractor.process_all_batches()
    
    # Display summary
    feature_files = list(extractor.output_dir.glob("*.npz"))
    print(f"\nFeature extraction summary:")
    print(f"Generated {len(feature_files)} feature files")
    print(f"Total size: {sum(f.stat().st_size for f in feature_files) / (1024*1024):.1f} MB")
    
    print(f"\nReady for model training!")

if __name__ == "__main__":
    main()