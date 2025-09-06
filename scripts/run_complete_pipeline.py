# Complete BioDeep AI Pipeline Runner
# Runs the entire pipeline from preprocessing to model training and evaluation

import sys
from pathlib import Path
import argparse
import time
from datetime import datetime
import json

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from preprocessing.comprehensive_batch_processor import ComprehensiveMarineBatchProcessor
from feature_engineering.batch_feature_extractor import BatchFeatureExtractor
from models.incremental_trainer import IncrementalMarineTrainer
from evaluation.model_evaluator import MarineModelEvaluator

class BioDeepPipeline:
    """Complete BioDeep AI pipeline orchestrator"""
    
    def __init__(self, config_file=None):
        self.project_root = project_root
        self.config = self.load_config(config_file)
        self.start_time = datetime.now()
        
        print("BioDeep AI - Complete Pipeline")
        print("=" * 50)
        print(f"Start time: {self.start_time}")
        print(f"Project root: {self.project_root}")
    
    def load_config(self, config_file):
        """Load configuration file"""
        
        if config_file is None:
            config_file = self.project_root / "configs" / "pipeline_config.json"
        
        if Path(config_file).exists():
            with open(config_file, 'r') as f:
                config = json.load(f)
            print(f"Configuration loaded from: {config_file}")
        else:
            # Default configuration
            config = {
                "preprocessing": {
                    "processing_mode": "enhanced",
                    "batch_size": 30000,
                    "min_species_count": 15,
                    "target_length": 500
                },
                "feature_engineering": {
                    "max_features_per_kmer": 1000,
                    "k_values": [3, 4]
                },
                "training": {
                    "epochs": 50,
                    "batch_size": 32,
                    "validation_split": 0.2
                },
                "evaluation": {
                    "confidence_threshold": 0.7,
                    "n_clusters": 20
                }
            }
            print("Using default configuration")
        
        return config
    
    def run_preprocessing(self, skip_if_exists=True):
        """Run data preprocessing"""
        
        print("\n" + "=" * 50)
        print("STEP 1: DATA PREPROCESSING")
        print("=" * 50)
        
        # Check if preprocessing already done
        batch_dir = self.project_root / "data" / "processed" / "comprehensive_marine_batches" / "enhanced_batches"
        
        if skip_if_exists and batch_dir.exists() and len(list(batch_dir.glob("*.csv"))) > 0:
            print("Preprocessing already completed. Skipping...")
            return True
        
        try:
            processor = ComprehensiveMarineBatchProcessor(
                processing_mode=self.config["preprocessing"]["processing_mode"],
                batch_size=self.config["preprocessing"]["batch_size"]
            )
            
            results = processor.run_comprehensive_pipeline()
            
            if results is None:
                print("Preprocessing failed!")
                return False
            
            print("Preprocessing completed successfully!")
            return True
            
        except Exception as e:
            print(f"Preprocessing error: {e}")
            return False
    
    def run_feature_engineering(self, skip_if_exists=True):
        """Run feature engineering"""
        
        print("\n" + "=" * 50)
        print("STEP 2: FEATURE ENGINEERING")
        print("=" * 50)
        
        # Check if feature engineering already done
        feature_dir = self.project_root / "data" / "processed" / "marine_features"
        
        if skip_if_exists and feature_dir.exists() and len(list(feature_dir.glob("*.npz"))) > 0:
            print("Feature engineering already completed. Skipping...")
            return True
        
        try:
            extractor = BatchFeatureExtractor()
            extractor.process_all_batches()
            
            print("Feature engineering completed successfully!")
            return True
            
        except Exception as e:
            print(f"Feature engineering error: {e}")
            return False
    
    def run_training(self, skip_if_exists=True):
        """Run model training"""
        
        print("\n" + "=" * 50)
        print("STEP 3: MODEL TRAINING")
        print("=" * 50)
        
        # Check if training already done
        model_dir = self.project_root / "results" / "models"
        cnn_model_path = model_dir / "marine_cnn_model.h5"
        rf_model_path = model_dir / "marine_rf_model.pkl"
        
        if (skip_if_exists and cnn_model_path.exists() and rf_model_path.exists()):
            print("Model training already completed. Skipping...")
            return True
        
        try:
            trainer = IncrementalMarineTrainer()
            
            # Train models
            training_results = trainer.train_models()
            
            if training_results is None:
                print("Model training failed!")
                return False
            
            # Evaluate models
            evaluation_results = trainer.evaluate_models()
            
            # Discover novel taxa
            novel_taxa = trainer.discover_novel_taxa()
            
            print("Model training completed successfully!")
            return True
            
        except Exception as e:
            print(f"Training error: {e}")
            return False
    
    def run_evaluation(self):
        """Run model evaluation and generate reports"""
        
        print("\n" + "=" * 50)
        print("STEP 4: MODEL EVALUATION")
        print("=" * 50)
        
        try:
            evaluator = MarineModelEvaluator()
            report_results = evaluator.generate_evaluation_report()
            
            if report_results:
                print(f"Evaluation report generated: {report_results['report_file']}")
                
                # Print summary
                if 'evaluation_results' in report_results and report_results['evaluation_results']:
                    eval_results = report_results['evaluation_results']
                    if 'test' in eval_results:
                        test_acc = eval_results['test']['ensemble_accuracy']
                        print(f"Final test accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
            
            print("Model evaluation completed successfully!")
            return True
            
        except Exception as e:
            print(f"Evaluation error: {e}")
            return False
    
    def run_complete_pipeline(self, skip_existing=True):
        """Run the complete pipeline"""
        
        steps = [
            ("Preprocessing", self.run_preprocessing),
            ("Feature Engineering", self.run_feature_engineering), 
            ("Model Training", self.run_training),
            ("Model Evaluation", self.run_evaluation)
        ]
        
        success_count = 0
        
        for step_name, step_func in steps:
            print(f"\nStarting {step_name}...")
            step_start = time.time()
            
            if step_name == "Model Evaluation":
                success = step_func()
            else:
                success = step_func(skip_if_exists=skip_existing)
            
            step_duration = time.time() - step_start
            
            if success:
                print(f"{step_name} completed in {step_duration:.1f} seconds")
                success_count += 1
            else:
                print(f"{step_name} failed!")
                break
        
        # Final summary
        total_duration = time.time() - self.start_time.timestamp()
        
        print("\n" + "=" * 50)
        print("PIPELINE SUMMARY")
        print("=" * 50)
        print(f"Start time: {self.start_time}")
        print(f"End time: {datetime.now()}")
        print(f"Total duration: {total_duration/3600:.2f} hours")
        print(f"Steps completed: {success_count}/{len(steps)}")
        
        if success_count == len(steps):
            print("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
            
            # Show key results
            self.show_final_results()
            
        else:
            print("❌ PIPELINE FAILED!")
        
        return success_count == len(steps)
    
    def show_final_results(self):
        """Display final pipeline results"""
        
        print("\n" + "=" * 50)
        print("FINAL RESULTS")
        print("=" * 50)
        
        # Model performance
        results_file = self.project_root / "results" / "models" / "evaluation_results.json"
        
        if results_file.exists():
            with open(results_file, 'r') as f:
                results = json.load(f)
            
            print("Model Performance:")
            if 'test' in results:
                print(f"  CNN Accuracy: {results['test']['cnn_accuracy']:.4f}")
                print(f"  Random Forest Accuracy: {results['test']['rf_accuracy']:.4f}")
                print(f"  Ensemble Accuracy: {results['test']['ensemble_accuracy']:.4f}")
        
        # Novel taxa discovery
        novel_taxa_file = self.project_root / "results" / "models" / "novel_taxa_results.json"
        
        if novel_taxa_file.exists():
            with open(novel_taxa_file, 'r') as f:
                novel_taxa = json.load(f)
            
            print(f"\nNovel Taxa Discovery:")
            print(f"  Novel sequences found: {novel_taxa['total_novel_sequences']}")
            print(f"  Clusters identified: {novel_taxa['n_clusters']}")
        
        # File locations
        print(f"\nGenerated Files:")
        print(f"  Models: {self.project_root / 'results' / 'models'}")
        print(f"  Reports: {self.project_root / 'results' / 'reports'}")
        print(f"  Figures: {self.project_root / 'results' / 'figures'}")
        
        print(f"\nTo run the web dashboard:")
        print(f"  cd {self.project_root}")
        print(f"  streamlit run dashboard/marine_biodiversity_app.py")

def main():
    """Main function with command line interface"""
    
    parser = argparse.ArgumentParser(description="BioDeep AI Complete Pipeline")
    
    parser.add_argument(
        "--config", 
        type=str, 
        help="Configuration file path"
    )
    
    parser.add_argument(
        "--step", 
        choices=["preprocessing", "features", "training", "evaluation", "all"],
        default="all",
        help="Run specific pipeline step"
    )
    
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip steps if output already exists"
    )
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = BioDeepPipeline(args.config)
    
    # Run specified step
    if args.step == "all":
        success = pipeline.run_complete_pipeline(skip_existing=args.skip_existing)
    elif args.step == "preprocessing":
        success = pipeline.run_preprocessing(skip_if_exists=args.skip_existing)
    elif args.step == "features":
        success = pipeline.run_feature_engineering(skip_if_exists=args.skip_existing)
    elif args.step == "training":
        success = pipeline.run_training(skip_if_exists=args.skip_existing)
    elif args.step == "evaluation":
        success = pipeline.run_evaluation()
    else:
        print(f"Unknown step: {args.step}")
        success = False
    
    return 0 if success else 1

if __name__ == "__main__":
    exit(main())