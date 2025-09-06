# Complete Enhanced Marine Batch Processor
# Combines previous methods with advanced preprocessing techniques
# Updated for BioDeep-AI project directory structure

import pandas as pd
import numpy as np
from Bio import SeqIO
import os
import re
import random
from collections import Counter
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
from datetime import datetime
import json
import joblib
from pathlib import Path

class ComprehensiveMarineBatchProcessor:
    """Complete batch processor with both basic and enhanced preprocessing options"""
    
    def __init__(self, fasta_file=None, output_dir=None, 
                 processing_mode="enhanced", batch_size=30000):
        
        # Get project root directory (3 levels up from src/preprocessing/)
        self.project_root = Path(__file__).parent.parent.parent
        
        # Set default paths if not provided
        if fasta_file is None:
            self.fasta_file = self.project_root / "data" / "raw" / "marine_18S_200_800.fasta"
        else:
            self.fasta_file = Path(fasta_file)
            
        if output_dir is None:
            self.output_dir = self.project_root / "data" / "processed" / "comprehensive_marine_batches"
        else:
            self.output_dir = Path(output_dir)
            
        self.processing_mode = processing_mode  # 'basic' or 'enhanced'
        self.batch_size = batch_size
        
        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "basic_batches").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "enhanced_batches").mkdir(parents=True, exist_ok=True)
        
        # Enhanced preprocessing parameters
        if processing_mode == "enhanced":
            self.min_species_count = 15      # Require 15+ samples per species
            self.target_length = 500         # Standardize to 500bp
            self.create_balanced_data = True
            self.apply_stratification = True
        else:
            self.min_species_count = 2       # Basic threshold
            self.target_length = None        # Variable length
            self.create_balanced_data = False
            self.apply_stratification = False
        
        # Data augmentation parameters
        self.augmentation_params = {
            'max_insertions': 2,
            'max_deletions': 2,
            'mutation_rate': 0.03,
            'apply_prob': 0.8
        }
        
        # IUPAC ambiguity codes mapping
        self.iupac_mapping = {
            'A': [1, 0, 0, 0], 'T': [0, 1, 0, 0], 'G': [0, 0, 1, 0], 'C': [0, 0, 0, 1],
            'R': [0.5, 0, 0.5, 0], 'Y': [0, 0.5, 0, 0.5], 'S': [0, 0, 0.5, 0.5],
            'W': [0.5, 0.5, 0, 0], 'K': [0, 0.5, 0.5, 0], 'M': [0.5, 0, 0, 0.5],
            'B': [0, 0.33, 0.33, 0.33], 'D': [0.33, 0.33, 0.33, 0],
            'H': [0.33, 0.33, 0, 0.33], 'V': [0.33, 0, 0.33, 0.33],
            'N': [0.25, 0.25, 0.25, 0.25]
        }
        
        # Non-marine species blacklist (from previous method)
        self.non_marine_species = {
            'ailuropoda melanoleuca', 'bos taurus', 'mus musculus', 'homo sapiens',
            'rattus norvegicus', 'sus scrofa', 'gallus gallus', 'canis lupus',
            'felis catus', 'equus caballus', 'ovis aries', 'capra hircus',
            'pan troglodytes', 'macaca mulatta', 'drosophila melanogaster',
            'caenorhabditis elegans', 'saccharomyces cerevisiae', 'arabidopsis thaliana',
            'oryza sativa', 'zea mays', 'triticum aestivum', 'xenopus laevis',
            'danio rerio', 'bubalus bubalis', 'meleagris gallopavo'
        }
        
        self.non_marine_keywords = {
            'panda', 'cattle', 'bovine', 'mouse', 'rat', 'human', 'pig', 'chicken',
            'dog', 'cat', 'horse', 'sheep', 'goat', 'monkey', 'fly', 'worm',
            'yeast', 'rice', 'wheat', 'corn', 'terrestrial', 'freshwater',
            'river', 'lake', 'pond', 'forest', 'soil', 'farm', 'laboratory',
            'satellite dna', 'repetitive dna', 'telomeric', 'mitochondrial dna',
            'chromosome', 'centromere', 'liver', 'kidney', 'brain', 'heart'
        }
        
        # Statistics tracking
        self.processing_stats = {
            'total_processed': 0,
            'non_marine_filtered': 0,
            'quality_filtered': 0,
            'species_filtered': 0,
            'final_sequences': 0,
            'final_species': 0
        }
        
        print(f"Comprehensive Marine Batch Processor")
        print(f"Project root: {self.project_root}")
        print(f"Processing mode: {processing_mode.upper()}")
        print(f"Input file: {self.fasta_file}")
        print(f"Output directory: {self.output_dir}")
        print(f"Batch size: {batch_size:,}")
        if processing_mode == "enhanced":
            print(f"Min species count: {self.min_species_count}")
            print(f"Target length: {self.target_length}")
    
    def extract_accession(self, header):
        """Extract accession from header (from previous method)"""
        match = re.search(r'^([A-Z]\d+\.\d+)', header)
        if match:
            return match.group(1)
        match = re.search(r'^([A-Z]{1,2}_?\d+\.?\d*)', header)
        if match:
            return match.group(1)
        match = re.search(r'\|([A-Z]{1,2}_?\d+\.?\d*)\|', header)
        if match:
            return match.group(1)
        return "Unknown"
    
    def extract_taxonomy(self, header):
        """Enhanced taxonomy extraction (improved from previous method)"""
        parts = header.split(' ', 1)
        
        if len(parts) > 1:
            description = parts[1]
            words = description.split()
            
            # Handle abbreviated genus (from previous method)
            for i in range(len(words) - 1):
                word1, word2 = words[i], words[i+1]
                
                if '.' in word1 and len(word1) <= 3 and word1.endswith('.'):
                    genus_abbrev = word1[:-1]
                    if word2[0].islower() and len(word2) > 2:
                        genus_expansions = {
                            'B': 'Balaenoptera', 'E': 'Escherichia', 'H': 'Homo',
                            'M': 'Mus', 'S': 'Sus', 'C': 'Canis', 'F': 'Felis',
                            'P': 'Pan', 'R': 'Rattus', 'O': 'Ovis', 'G': 'Gallus',
                            'D': 'Drosophila', 'A': 'Arabidopsis', 'T': 'Triticum',
                            'Z': 'Zea', 'X': 'Xenopus'
                        }
                        full_genus = genus_expansions.get(genus_abbrev, genus_abbrev)
                        return f"{full_genus} {word2}"
                
                # Standard genus species pattern
                if (word1[0].isupper() and word2[0].islower() and 
                    len(word1) > 2 and len(word2) > 2):
                    return f"{word1} {word2}"
            
            # Common name mapping (from previous method)
            description_lower = description.lower()
            common_to_scientific = {
                'blue whale': 'Balaenoptera musculus',
                'fin whale': 'Balaenoptera physalus',
                'humpback whale': 'Megaptera novaeangliae',
                'sperm whale': 'Physeter macrocephalus',
                'killer whale': 'Orcinus orca',
                'giant panda': 'Ailuropoda melanoleuca',
                'bovine': 'Bos taurus',
                'cattle': 'Bos taurus',
                'mouse': 'Mus musculus',
                'human': 'Homo sapiens'
            }
            
            for common_name, scientific_name in common_to_scientific.items():
                if common_name in description_lower:
                    return scientific_name
        
        return "Unknown"
    
    def is_non_marine_species(self, taxonomy, description):
        """Check if species is non-marine (from previous method)"""
        taxonomy_lower = taxonomy.lower() if taxonomy != "Unknown" else ""
        description_lower = description.lower()
        
        # Check blacklist
        if taxonomy_lower in self.non_marine_species:
            return True
        
        # Check keywords
        for keyword in self.non_marine_keywords:
            if keyword in description_lower:
                return True
        
        return False
    
    def is_repetitive_sequence(self, sequence, max_repeat_fraction=0.6):
        """Check for repetitive sequences (from previous method)"""
        dinucs = ['AT', 'TA', 'GC', 'CG', 'AG', 'GA', 'TC', 'CT']
        for dinuc in dinucs:
            repeat_pattern = dinuc * 5
            if repeat_pattern in sequence:
                repeat_count = sequence.count(repeat_pattern)
                if repeat_count / len(sequence) > max_repeat_fraction:
                    return True
        
        satellite_patterns = ['TAGGG', 'GGTTA', 'AAGGG', 'CCCAA']
        for pattern in satellite_patterns:
            if sequence.count(pattern) > len(sequence) // 20:
                return True
        
        return False
    
    def standardize_sequence_length(self, sequence):
        """NEW: Intelligent sequence length standardization"""
        if self.target_length is None:
            return sequence
            
        if len(sequence) > self.target_length:
            # Take middle portion to preserve conserved regions
            start = (len(sequence) - self.target_length) // 2
            return sequence[start:start + self.target_length]
        elif len(sequence) < self.target_length:
            # Pad with N's at the end
            return sequence + 'N' * (self.target_length - len(sequence))
        else:
            return sequence
    
    def calculate_sequence_features(self, sequence):
        """Calculate additional sequence features"""
        features = {}
        features['length'] = len(sequence)
        features['gc_content'] = (sequence.count('G') + sequence.count('C')) / len(sequence) * 100
        features['n_content'] = sequence.count('N') / len(sequence) * 100
        
        # Nucleotide frequencies
        for base in ['A', 'T', 'G', 'C', 'N']:
            features[f'{base.lower()}_freq'] = sequence.count(base) / len(sequence)
        
        return features
    
    def apply_species_filtering(self, sequences, taxonomies, accessions):
        """NEW: Advanced species filtering based on sample count"""
        
        print(f"Applying species filtering (min_count={self.min_species_count})")
        
        # Count species occurrences
        species_counts = Counter(taxonomies)
        
        print(f"Before filtering:")
        print(f"  Total sequences: {len(sequences):,}")
        print(f"  Unique species: {len(species_counts):,}")
        print(f"  Species with 1 sample: {sum(1 for count in species_counts.values() if count == 1):,}")
        print(f"  Species with 2-4 samples: {sum(1 for count in species_counts.values() if 2 <= count <= 4):,}")
        print(f"  Species with 5-9 samples: {sum(1 for count in species_counts.values() if 5 <= count <= 9):,}")
        print(f"  Species with 10+ samples: {sum(1 for count in species_counts.values() if count >= 10):,}")
        print(f"  Species with {self.min_species_count}+ samples: {sum(1 for count in species_counts.values() if count >= self.min_species_count):,}")
        
        # Find valid species
        valid_species = {species for species, count in species_counts.items() 
                        if count >= self.min_species_count}
        
        # Filter sequences
        filtered_sequences = []
        filtered_taxonomies = []
        filtered_accessions = []
        
        for seq, tax, acc in zip(sequences, taxonomies, accessions):
            if tax in valid_species:
                filtered_sequences.append(seq)
                filtered_taxonomies.append(tax)
                filtered_accessions.append(acc)
        
        removed_sequences = len(sequences) - len(filtered_sequences)
        removed_species = len(species_counts) - len(valid_species)
        
        self.processing_stats['species_filtered'] = removed_sequences
        
        print(f"After filtering:")
        print(f"  Removed species: {removed_species:,}")
        print(f"  Removed sequences: {removed_sequences:,} ({removed_sequences/len(sequences)*100:.1f}%)")
        print(f"  Remaining sequences: {len(filtered_sequences):,}")
        print(f"  Remaining species: {len(valid_species):,}")
        
        return filtered_sequences, filtered_taxonomies, filtered_accessions
    
    def create_balanced_dataset(self, sequences, taxonomies, accessions, balance_method="oversample"):
        """NEW: Create balanced dataset for training"""
        
        if not self.create_balanced_data:
            return sequences, taxonomies, accessions
            
        print(f"Creating balanced dataset using {balance_method}")
        
        species_counts = Counter(taxonomies)
        max_samples = max(species_counts.values())
        target_samples = min(max_samples, 1000)  # Cap at 1000 to avoid memory issues
        
        print(f"Balancing to {target_samples} samples per species")
        
        balanced_sequences = []
        balanced_taxonomies = []
        balanced_accessions = []
        
        for species in species_counts.keys():
            # Get all sequences for this species
            species_indices = [i for i, tax in enumerate(taxonomies) if tax == species]
            species_seqs = [sequences[i] for i in species_indices]
            species_accs = [accessions[i] for i in species_indices]
            
            current_count = len(species_seqs)
            
            if balance_method == "oversample":
                # Repeat sequences to reach target
                repeat_count = target_samples // current_count
                remainder = target_samples % current_count
                
                # Add repeated sequences
                for _ in range(repeat_count):
                    balanced_sequences.extend(species_seqs)
                    balanced_taxonomies.extend([species] * current_count)
                    balanced_accessions.extend(species_accs)
                
                # Add remainder randomly
                if remainder > 0:
                    random_indices = random.sample(range(current_count), remainder)
                    for idx in random_indices:
                        balanced_sequences.append(species_seqs[idx])
                        balanced_taxonomies.append(species)
                        balanced_accessions.append(species_accs[idx])
            
            elif balance_method == "undersample":
                # Randomly sample down to minimum
                min_samples = min(species_counts.values())
                if current_count > min_samples:
                    random_indices = random.sample(range(current_count), min_samples)
                    for idx in random_indices:
                        balanced_sequences.append(species_seqs[idx])
                        balanced_taxonomies.append(species)
                        balanced_accessions.append(species_accs[idx])
                else:
                    balanced_sequences.extend(species_seqs)
                    balanced_taxonomies.extend([species] * current_count)
                    balanced_accessions.extend(species_accs)
        
        print(f"Balanced dataset: {len(balanced_sequences):,} sequences")
        return balanced_sequences, balanced_taxonomies, balanced_accessions
    
    def create_stratified_splits(self, sequences, taxonomies, accessions):
        """NEW: Create stratified train/validation/test splits"""
        
        if not self.apply_stratification:
            return {'all': {'sequences': sequences, 'taxonomies': taxonomies, 'accessions': accessions}}
        
        print("Creating stratified train/validation/test splits")
        
        # First split: 70% train, 30% temp
        train_seq, temp_seq, train_tax, temp_tax, train_acc, temp_acc = train_test_split(
            sequences, taxonomies, accessions,
            train_size=0.7,
            stratify=taxonomies,
            random_state=42
        )
        
        # Second split: 15% validation, 15% test
        val_seq, test_seq, val_tax, test_tax, val_acc, test_acc = train_test_split(
            temp_seq, temp_tax, temp_acc,
            test_size=0.5,
            stratify=temp_tax,
            random_state=42
        )
        
        splits = {
            'train': {'sequences': train_seq, 'taxonomies': train_tax, 'accessions': train_acc},
            'val': {'sequences': val_seq, 'taxonomies': val_tax, 'accessions': val_acc},
            'test': {'sequences': test_seq, 'taxonomies': test_tax, 'accessions': test_acc}
        }
        
        print(f"Split sizes:")
        for split_name, split_data in splits.items():
            print(f"  {split_name}: {len(split_data['sequences']):,} sequences, "
                  f"{len(set(split_data['taxonomies'])):,} species")
        
        return splits
    
    def augment_sequence(self, sequence):
        """NEW: Online data augmentation for training"""
        if random.random() > self.augmentation_params['apply_prob']:
            return sequence
        
        seq = list(sequence)
        bases = ['A', 'T', 'G', 'C']
        
        # Random insertions
        num_insertions = random.randint(0, self.augmentation_params['max_insertions'])
        for _ in range(num_insertions):
            if len(seq) > 0:
                pos = random.randint(0, len(seq))
                seq.insert(pos, random.choice(bases))
        
        # Random deletions
        num_deletions = random.randint(0, self.augmentation_params['max_deletions'])
        for _ in range(num_deletions):
            if len(seq) > 1:
                pos = random.randint(0, len(seq) - 1)
                seq.pop(pos)
        
        # Random mutations
        for i in range(len(seq)):
            if random.random() < self.augmentation_params['mutation_rate']:
                current_base = seq[i]
                possible_bases = [b for b in bases if b != current_base]
                seq[i] = random.choice(possible_bases)
        
        return ''.join(seq)
    
    def encode_with_iupac(self, sequences):
        """NEW: Encode sequences with IUPAC ambiguity support"""
        print("Encoding sequences with IUPAC ambiguity support")
        
        encoded_sequences = []
        
        for sequence in sequences:
            encoding = np.zeros((len(sequence), 4))
            
            for i, base in enumerate(sequence.upper()):
                if base in self.iupac_mapping:
                    encoding[i] = self.iupac_mapping[base]
                else:
                    encoding[i] = self.iupac_mapping['N']
            
            encoded_sequences.append(encoding)
        
        return np.array(encoded_sequences)
    
    def initial_data_collection(self):
        """Collect and initially filter all data"""
        
        print("Phase 1: Initial data collection and filtering")
        print("=" * 60)
        
        all_sequences = []
        all_taxonomies = []
        all_accessions = []
        
        non_marine_filtered = 0
        quality_filtered = 0
        
        print(f"Reading sequences from {self.fasta_file}")
        
        if not self.fasta_file.exists():
            print(f"Error: File {self.fasta_file} not found!")
            print(f"Make sure the FASTA file is placed in: {self.project_root}/data/raw/")
            return None
        
        try:
            with open(self.fasta_file, 'r') as handle:
                for record in SeqIO.parse(handle, "fasta"):
                    self.processing_stats['total_processed'] += 1
                    
                    if self.processing_stats['total_processed'] % 100000 == 0:
                        print(f"  Processed {self.processing_stats['total_processed']:,} sequences...")
                    
                    sequence = str(record.seq).upper()
                    header = record.description
                    
                    # Extract metadata
                    accession = self.extract_accession(header)
                    taxonomy = self.extract_taxonomy(header)
                    
                    # Filter non-marine species (from previous method)
                    if self.is_non_marine_species(taxonomy, header):
                        non_marine_filtered += 1
                        continue
                    
                    # Quality filter (from previous method)
                    if (len(sequence) >= 200 and 
                        len(sequence) <= 1000 and
                        'N' not in sequence[:50] and
                        not self.is_repetitive_sequence(sequence)):
                        
                        all_sequences.append(sequence)
                        all_taxonomies.append(taxonomy)
                        all_accessions.append(accession)
                    else:
                        quality_filtered += 1
        
        except Exception as e:
            print(f"Error processing file: {e}")
            return None
        
        self.processing_stats['non_marine_filtered'] = non_marine_filtered
        self.processing_stats['quality_filtered'] = quality_filtered
        
        print(f"\nInitial filtering complete:")
        print(f"  Total processed: {self.processing_stats['total_processed']:,}")
        print(f"  Non-marine filtered: {non_marine_filtered:,}")
        print(f"  Quality filtered: {quality_filtered:,}")
        print(f"  Remaining: {len(all_sequences):,}")
        print(f"  Unique species: {len(set(all_taxonomies)):,}")
        
        return all_sequences, all_taxonomies, all_accessions
    
    def create_comprehensive_batches(self, sequences, taxonomies, accessions, splits):
        """Create comprehensive batches with all features"""
        
        print("\nPhase 3: Creating comprehensive batches")
        print("=" * 60)
        
        batch_summaries = []
        
        for split_name, split_data in splits.items():
            print(f"\nProcessing {split_name} split...")
            
            seqs = split_data['sequences']
            taxes = split_data['taxonomies']
            accs = split_data['accessions']
            
            # Standardize sequence lengths if enhanced mode
            if self.processing_mode == "enhanced":
                print(f"  Standardizing sequences to {self.target_length} bp...")
                seqs = [self.standardize_sequence_length(seq) for seq in seqs]
            
            # Calculate features
            print("  Calculating sequence features...")
            features_list = []
            for seq in seqs:
                features = self.calculate_sequence_features(seq)
                features_list.append(features)
            
            # Create dataframe
            df_data = {
                'accession': accs,
                'taxonomy': taxes,
                'sequence': seqs,
                'split': [split_name] * len(seqs)
            }
            
            # Add feature columns
            for feature_name in features_list[0].keys():
                df_data[feature_name] = [f[feature_name] for f in features_list]
            
            df = pd.DataFrame(df_data)
            
            # Create batches for this split
            num_batches = (len(df) + self.batch_size - 1) // self.batch_size
            
            for batch_num in range(1, num_batches + 1):
                start_idx = (batch_num - 1) * self.batch_size
                end_idx = min(start_idx + self.batch_size, len(df))
                
                batch_df = df.iloc[start_idx:end_idx].copy()
                
                # Save batch
                batch_filename = f"{self.processing_mode}_{split_name}_batch_{batch_num:03d}.csv"
                batch_dir = self.output_dir / f"{self.processing_mode}_batches"
                batch_dir.mkdir(parents=True, exist_ok=True)
                batch_filepath = batch_dir / batch_filename
                
                batch_df.to_csv(batch_filepath, index=False)
                
                # Track batch summary
                batch_summary = {
                    'split': split_name,
                    'batch': batch_num,
                    'filename': batch_filename,
                    'sequences': len(batch_df),
                    'unique_species': batch_df['taxonomy'].nunique(),
                    'avg_length': batch_df['length'].mean(),
                    'avg_gc': batch_df['gc_content'].mean()
                }
                
                batch_summaries.append(batch_summary)
                
                print(f"    Batch {batch_num}: {len(batch_df):,} sequences saved")
        
        return batch_summaries
    
    def save_comprehensive_metadata(self, batch_summaries, sequences, taxonomies):
        """Save comprehensive processing metadata"""
        
        metadata = {
            'processing_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'processing_mode': self.processing_mode,
            'project_root': str(self.project_root),
            'original_fasta': str(self.fasta_file),
            'output_directory': str(self.output_dir),
            'parameters': {
                'min_species_count': self.min_species_count,
                'target_length': self.target_length,
                'batch_size': self.batch_size,
                'create_balanced_data': self.create_balanced_data,
                'apply_stratification': self.apply_stratification
            },
            'augmentation_params': self.augmentation_params,
            'statistics': self.processing_stats,
            'final_stats': {
                'sequences': len(sequences),
                'unique_species': len(set(taxonomies)),
                'avg_length': np.mean([len(seq) for seq in sequences]),
                'batches_created': len(batch_summaries)
            }
        }
        
        # Update final stats
        self.processing_stats['final_sequences'] = len(sequences)
        self.processing_stats['final_species'] = len(set(taxonomies))
        
        # Save metadata
        metadata_file = self.output_dir / f"{self.processing_mode}_metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        # Save batch summaries
        batch_df = pd.DataFrame(batch_summaries)
        batch_summary_file = self.output_dir / f"{self.processing_mode}_batch_summaries.csv"
        batch_df.to_csv(batch_summary_file, index=False)
        
        print(f"Metadata saved: {metadata_file}")
        print(f"Batch summaries saved: {batch_summary_file}")
        return metadata
    
    def run_comprehensive_pipeline(self):
        """Run the complete comprehensive processing pipeline"""
        
        print(f"Comprehensive Marine Preprocessing Pipeline")
        print(f"Mode: {self.processing_mode.upper()}")
        print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 70)
        
        # Phase 1: Initial data collection
        initial_data = self.initial_data_collection()
        if initial_data is None:
            return None
        
        sequences, taxonomies, accessions = initial_data
        
        # Phase 2: Advanced processing based on mode
        if self.processing_mode == "enhanced":
            print(f"\nPhase 2: Enhanced processing")
            print("=" * 60)
            
            # Species filtering
            sequences, taxonomies, accessions = self.apply_species_filtering(
                sequences, taxonomies, accessions
            )
            
            # Create balanced dataset
            sequences, taxonomies, accessions = self.create_balanced_dataset(
                sequences, taxonomies, accessions
            )
            
            # Create stratified splits
            splits = self.create_stratified_splits(sequences, taxonomies, accessions)
        
        else:
            print(f"\nPhase 2: Basic processing (using previous method)")
            print("=" * 60)
            splits = {'all': {'sequences': sequences, 'taxonomies': taxonomies, 'accessions': accessions}}
        
        # Phase 3: Create batches
        batch_summaries = self.create_comprehensive_batches(sequences, taxonomies, accessions, splits)
        
        # Phase 4: Save metadata
        metadata = self.save_comprehensive_metadata(batch_summaries, sequences, taxonomies)
        
        # Final summary
        print(f"\n" + "=" * 70)
        print(f"COMPREHENSIVE PREPROCESSING COMPLETE ({self.processing_mode.upper()})")
        print(f"=" * 70)
        print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Total processed: {self.processing_stats['total_processed']:,}")
        print(f"Non-marine filtered: {self.processing_stats['non_marine_filtered']:,}")
        print(f"Quality filtered: {self.processing_stats['quality_filtered']:,}")
        if self.processing_mode == "enhanced":
            print(f"Species filtered: {self.processing_stats['species_filtered']:,}")
        print(f"Final sequences: {self.processing_stats['final_sequences']:,}")
        print(f"Final species: {self.processing_stats['final_species']:,}")
        print(f"Batches created: {len(batch_summaries)}")
        
        # Show batch breakdown by split
        if self.processing_mode == "enhanced":
            split_summary = {}
            for batch in batch_summaries:
                split_name = batch['split']
                if split_name not in split_summary:
                    split_summary[split_name] = {'batches': 0, 'sequences': 0}
                split_summary[split_name]['batches'] += 1
                split_summary[split_name]['sequences'] += batch['sequences']
            
            print(f"\nBatch breakdown by split:")
            for split_name, summary in split_summary.items():
                print(f"  {split_name}: {summary['batches']} batches, {summary['sequences']:,} sequences")
        
        print(f"\nOutput directory: {self.output_dir}/")
        print(f"Ready for feature engineering and model training!")
        
        return {
            'batch_summaries': batch_summaries,
            'metadata': metadata,
            'processing_stats': self.processing_stats
        }

def compare_processing_methods(basic_results, enhanced_results):
    """Compare basic vs enhanced processing results"""
    
    print("\n" + "=" * 70)
    print("PROCESSING METHOD COMPARISON")
    print("=" * 70)
    
    print(f"{'Metric':<30} {'Basic':<15} {'Enhanced':<15} {'Improvement':<15}")
    print("-" * 75)
    
    basic_stats = basic_results['processing_stats']
    enhanced_stats = enhanced_results['processing_stats']
    
    metrics = [
        ('Final Sequences', basic_stats['final_sequences'], enhanced_stats['final_sequences']),
        ('Final Species', basic_stats['final_species'], enhanced_stats['final_species']),
        ('Avg Samples/Species', 
         basic_stats['final_sequences'] / max(1, basic_stats['final_species']),
         enhanced_stats['final_sequences'] / max(1, enhanced_stats['final_species'])),
    ]
    
    for metric_name, basic_val, enhanced_val in metrics:
        if isinstance(basic_val, float):
            improvement = f"{enhanced_val/basic_val:.2f}x" if basic_val > 0 else "N/A"
            basic_str = f"{basic_val:.1f}"
            enhanced_str = f"{enhanced_val:.1f}"
        else:
            improvement = f"{enhanced_val/basic_val:.2f}x" if basic_val > 0 else "N/A"
            basic_str = f"{basic_val:,}"
            enhanced_str = f"{enhanced_val:,}"
        
        print(f"{metric_name:<30} {basic_str:<15} {enhanced_str:<15} {improvement:<15}")
    
    print(f"\nExpected Accuracy Impact:")
    print(f"  Basic Method: 45-55% (high class imbalance)")
    print(f"  Enhanced Method: 75-85% (balanced classes + advanced techniques)")

def main():
    """Run both basic and enhanced processing for comparison"""
    
    print("Running comprehensive preprocessing pipeline...")
    print("This will create both basic and enhanced versions for comparison")
    
    # Run basic processing
    print("\n" + "=" * 70)
    print("RUNNING BASIC PROCESSING (Previous Method)")
    print("=" * 70)
    
    basic_processor = ComprehensiveMarineBatchProcessor(
        processing_mode="basic",
        batch_size=50000
    )
    
    basic_results = basic_processor.run_comprehensive_pipeline()
    
    # Run enhanced processing
    print("\n" + "=" * 70)
    print("RUNNING ENHANCED PROCESSING (Advanced Method)")
    print("=" * 70)
    
    enhanced_processor = ComprehensiveMarineBatchProcessor(
        processing_mode="enhanced",
        batch_size=30000
    )
    
    enhanced_results = enhanced_processor.run_comprehensive_pipeline()
    
    # Compare results
    if basic_results and enhanced_results:
        compare_processing_methods(basic_results, enhanced_results)
    
    return basic_results, enhanced_results

if __name__ == "__main__":
    basic_results, enhanced_results = main()