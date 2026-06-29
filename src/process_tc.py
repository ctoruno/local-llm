import os
import json
import logging
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field

from .model_forge import ModelForge

logger = logging.getLogger(__name__) 

class DataAcquisition(BaseModel):
    """Schema for detecting data acquisition mentions in text."""
    has_data_acquisition: bool = Field(
        description="True if the text mentions acquiring, collecting, purchasing, or obtaining data; False otherwise."
    )
    data_description: Optional[str] = Field(
        default=None,
        description="A very short description of the data if has_data_acquisition is True, otherwise null.",
    )


def load_done_files(path: Path) -> set[str]:
    """Return the set of files already completed, tolerating a crash-truncated last line."""
    done: set[str] = set()
    if not path.exists():
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["file"])
            except (json.JSONDecodeError, KeyError):
                continue  # half-written final line from a previous crash
    return done


def process_tc(forger: ModelForge, path_to_files: str):

    forger.init_model(temperature=0.05)

    results_path = forger.data_dir / "processed_tcs.jsonl"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_files(results_path)

    system = (
        "You are a precise information extraction assistant. "
        "You analyze a text fragment and determine whether it mentions data acquisition: "
        "the purchasing or obtaining of any dataset or data source. "
        "If it does, set has_data_acquisition to true and write a very short description "
        "(one sentence, max ~12 words) of what data is acquired. "
        "If it does not, set has_data_acquisition to false and leave data_description null. "
        "Base your answer only on the text provided; do not infer beyond it."
    )

    files = os.listdir(path_to_files)

    with open(results_path, "a", encoding="utf-8") as out:
        for _, file in enumerate(files, start=1):
            print("-----------------------------")
            logger.info(f"Starting with document: {file}")
            
            if file in done:
                logger.info(f"⏭️  Skipping completed file: {file}")
                continue

            if file.endswith(".pdf"):
                tc_text = forger._load_pdf(os.path.join(path_to_files, file))
                chunks = forger._split_text(tc_text)

                verdict = False
                errored = False
                descriptions: list[str] = []

                logger.info(f"Document has a total of {len(chunks)} chunks after splitting")
                for i, chunk in enumerate(chunks, start=1):
                    logger.info(f"Sending chunk No. {i} to server...")
                    result = forger.model_inference_json_output(
                        system=system, 
                        message=f"Analyze the following text fragment:\n\n{chunk}", 
                        schema=DataAcquisition
                    )
                
                    if result is None:
                        errored = True
                        break
                    
                    if result.has_data_acquisition:
                        verdict = True
                        if result.data_description:
                            descriptions.append(result.data_description)
                
                if errored:
                    logger.warning("⚠️ Document failed mid-way; will retry next run")
                    continue

                record = {
                    "file": file,
                    "has_data_acquisition": verdict,
                    "data_description": " | ".join(descriptions) if descriptions else None,
                    "n_chunks": len(chunks),
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                logger.info(f"✅ Completed {file}")

            else:
                logger.info(f"PDF not detected, skipping file: {file}")
            
            print("-----------------------------")
