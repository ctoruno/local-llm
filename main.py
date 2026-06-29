import os
import argparse
import logging
from pathlib import Path
from dotenv import load_dotenv

from src.model_forge import ModelForge
from src.process_tc import process_tc

logger = logging.getLogger(__name__) 

def main():
    
    load_dotenv()
    PATH_TCS = os.getenv("PATH_TCS")

    logging.basicConfig(
        level=logging.INFO,
        format="%(name)s - %(levelname)s - %(message)s"
    )

    parser = argparse.ArgumentParser(description="Local-LLM pipeline")
    parser.add_argument(
        "--model",
        default="gemma",
        choices=[
            "mistral", "gemma"
        ],
        help="HuggingFace model to work with along the pipeline",
        required=False
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download model from HuggingFace to local machine",
        required=False
    )
    parser.add_argument(
        "--process-tcs",
        action="store_true",
        help="Triggers TC processing pipeline",
        required=False
    )
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parents[0]
    logger.info(f"Project directory identified: {project_dir}")

    forger = ModelForge(
        project_root=project_dir, 
        hf_model=args.model
    )
    logger.info(f"✅ Forger initialized with model: {args.model}")

    if args.download:
        model_path = forger.download_model()
        logger.info(f"✅ Model available at: {model_path}")
    
    if args.process_tcs:
        process_tc(forger, path_to_files=PATH_TCS)
            
        
if __name__ == "__main__":
    main()
