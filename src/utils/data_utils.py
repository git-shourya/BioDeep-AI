# Data Utilities for BioDeep AI
# Common data processing functions used across the pipeline

import pandas as pd
import numpy as np
from pathlib import Path
from Bio import SeqIO
import json
import pickle
from typing import List, Dict, Any, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

def load_fasta_sequences(fasta_file: str, max_sequences: Optional[int] = None) -> Tuple[List[str], List[str], List[str]]:
    """
    Load sequences from FASTA file
    
    Args:
        fasta_file: Path to FASTA file
        max_sequences: Maximum number of sequences to load
    
    Returns:
        Tuple of (sequences, headers, accessions)
    """
    
    sequences = []
    headers = []
    accessions = []
    
    try:
        with open(fasta_file, 'r') as handle:
            for i, record in enumerate(SeqIO.parse(handle, "fasta")):
                if max_sequences and i >= max_sequences:
                    break
                
                sequences.append(str(record.seq).upper())
                headers.append(record.description)
                accessions.append(record.id)
        
        print(f"Loaded {len(sequences)} sequences from {fasta_file}")
        return sequences, headers, accessions
        
    except Exception as e:
        print(f"Error loading FASTA file {fasta_file}: {e}")
        return [], [], []

def save_sequences_to_fasta(sequences: List[str], headers: List[str], output_file: str):
    """
    Save sequences to FASTA file
    
    Args:
        sequences: List of DNA sequences
        headers: List of sequence headers
        output_file: Output FASTA file path
    """
    
    try:
        with open(output_file, 'w') as f:
            for i, (seq, header) in enumerate(zip(sequences, headers)):
                f.write(f">{header}\n")
                f.write(f"{seq}\n")
        
        print(f"Saved {len(sequences)} sequences to {output_file}")
        
    except Exception as e:
        print(f"Error saving FASTA file {output_file}: {e}")

def validate_dna_sequence(sequence: str) -> bool:
    """
    Validate if sequence contains only valid DNA bases
    
    Args:
        sequence: DNA sequence string
    
    Returns:
        True if valid, False otherwise
    """
    
    valid_bases = set('ATCGN')
    return all(base in valid_bases for base in sequence.upper())

def clean_sequence(sequence: str) -> str:
    """
    Clean and standardize DNA sequence
    
    Args:
        sequence: Raw DNA sequence
    
    Returns:
        Cleaned sequence
    """
    
    # Convert to uppercase
    sequence = sequence.upper()
    
    # Remove whitespace and newlines
    sequence = ''.join(sequence.split())
    
    # Replace invalid characters with N
    valid_bases = set('ATCGN')
    cleaned = ''.join(base if base in valid_bases else 'N' for base in sequence)
    
    return cleaned

def calculate_sequence_stats(sequences: List[str]) -> Dict[str, Any]:
    """
    Calculate basic statistics for a list of sequences
    
    Args:
        sequences: List of DNA sequences
    
    Returns:
        Dictionary of statistics
    """
    
    if not sequences:
        return {}
    
    lengths = [len(seq) for seq in sequences]
    gc_contents = [(seq.count('G') + seq.count('C')) / len(seq) for seq in sequences if len(seq) > 0]
    
    stats = {
        'total_sequences': len(sequences),
        'total_bases': sum(lengths),
        'length_stats': {
            'min': min(lengths),
            'max': max(lengths),
            'mean': np.mean(lengths),
            'median': np.median(lengths),
            'std': np.std(lengths)
        },
        'gc_content_stats': {
            'min': min(gc_contents) if gc_contents else 0,
            'max': max(gc_contents) if gc_contents else 0,
            'mean': np.mean(gc_contents) if gc_contents else 0,
            'median': np.median(gc_contents) if gc_contents else 0,
            'std': np.std(gc_contents) if gc_contents else 0
        }
    }
    
    return stats

def load_batch_data(batch_file: str) -> Optional[Dict[str, Any]]:
    """
    Load batch data from CSV file
    
    Args:
        batch_file: Path to batch CSV file
    
    Returns:
        Dictionary containing batch data
    """
    
    try:
        df = pd.read_csv(batch_file)
        
        batch_data = {
            'sequences': df['sequence'].tolist(),
            'taxonomies': df['taxonomy'].tolist(),
            'accessions': df['accession'].tolist(),
            'dataframe': df
        }
        
        return batch_data
        
    except Exception as e:
        print(f"Error loading batch file {batch_file}: {e}")
        return None

def save_json(data: Dict[str, Any], output_file: str):
    """
    Save data to JSON file
    
    Args:
        data: Dictionary to save
        output_file: Output JSON file path
    """
    
    try:
        with open(output_file, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        print(f"Saved JSON data to {output_file}")
        
    except Exception as e:
        print(f"Error saving JSON file {output_file}: {e}")

def load_json(json_file: str) -> Optional[Dict[str, Any]]:
    """
    Load data from JSON file
    
    Args:
        json_file: Path to JSON file
    
    Returns:
        Loaded data dictionary
    """
    
    try:
        with open(json_file, 'r') as f:
            data = json.load(f)
        
        return data
        
    except Exception as e:
        print(f"Error loading JSON file {json_file}: {e}")
        return None

def save_pickle(data: Any, output_file: str):
    """
    Save data to pickle file
    
    Args:
        data: Data to save
        output_file: Output pickle file path
    """
    
    try:
        with open(output_file, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"Saved pickle data to {output_file}")
        
    except Exception as e:
        print(f"Error saving pickle file {output_file}: {e}")

def load_pickle(pickle_file: str) -> Optional[Any]:
    """
    Load data from pickle file
    
    Args:
        pickle_file: Path to pickle file
    
    Returns:
        Loaded data
    """
    
    try:
        with open(pickle_file, 'rb') as f:
            data = pickle.load(f)
        
        return data
        
    except Exception as e:
        print(f"Error loading pickle file {pickle_file}: {e}")
        return None

def create_sample_dataset(input_file: str, output_file: str, sample_size: int = 1000):
    """
    Create a sample dataset for testing
    
    Args:
        input_file: Input FASTA file
        output_file: Output sample FASTA file
        sample_size: Number of sequences to sample
    """
    
    sequences, headers, accessions = load_fasta_sequences(input_file)
    
    if len(sequences) <= sample_size:
        print(f"Input file has only {len(sequences)} sequences, using all")
        sample_sequences = sequences
        sample_headers = headers
    else:
        # Random sampling
        indices = np.random.choice(len(sequences), sample_size, replace=False)
        sample_sequences = [sequences[i] for i in indices]
        sample_headers = [headers[i] for i in indices]
    
    save_sequences_to_fasta(sample_sequences, sample_headers, output_file)

def get_file_size(file_path: str) -> str:
    """
    Get human-readable file size
    
    Args:
        file_path: Path to file
    
    Returns:
        File size string
    """
    
    try:
        size_bytes = Path(file_path).stat().st_size
        
        # Convert to human readable
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size_bytes < 1024.0:
                return f"{size_bytes:.1f} {unit}"
            size_bytes /= 1024.0
        
        return f"{size_bytes:.1f} TB"
        
    except Exception as e:
        return f"Error: {e}"

def check_disk_space(directory: str, required_gb: float = 20.0) -> bool:
    """
    Check if enough disk space is available
    
    Args:
        directory: Directory to check
        required_gb: Required space in GB
    
    Returns:
        True if enough space available
    """
    
    try:
        import shutil
        
        total, used, free = shutil.disk_usage(directory)
        free_gb = free / (1024 ** 3)
        
        print(f"Available disk space: {free_gb:.1f} GB")
        
        if free_gb >= required_gb:
            print(f"✓ Sufficient disk space available")
            return True
        else:
            print(f"✗ Insufficient disk space. Required: {required_gb} GB, Available: {free_gb:.1f} GB")
            return False
            
    except Exception as e:
        print(f"Error checking disk space: {e}")
        return False

def memory_usage_mb() -> float:
    """
    Get current memory usage in MB
    
    Returns:
        Memory usage in MB
    """
    
    try:
        import psutil
        process = psutil.Process()
        return process.memory_info().rss / 1024 / 1024
    except ImportError:
        return 0.0
    except Exception as e:
        print(f"Error getting memory usage: {e}")
        return 0.0