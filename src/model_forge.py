import logging
from pathlib import Path
from pypdf import PdfReader

from transformers import AutoTokenizer
from huggingface_hub import hf_hub_download
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
from typing import Optional, Type, TypeVar

T = TypeVar("T", bound=BaseModel)

class ModelForge():
    def __init__(self, project_root:Path = None, hf_model: str = None):
        self.project_root = project_root or Path(__file__).resolve().parents[1]
        self.models_dir = self.project_root / "models"
        self.data_dir = self.project_root / "data"

        self.hf_model = hf_model
        self.model_mapping = {
            "mistral": {
                "repo_id": "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
                "file_name": "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
                "model": "mistral-7b-instruct",
                "tokenizer": "mistralai/Mistral-7B-Instruct-v0.3"
            },
            "gemma": {
                "repo_id": "bartowski/gemma-4-12B-it-GGUF",
                "file_name": "gemma-4-12B-it-Q4_K_M.gguf",
                "model": "gemma-4-12b",
                "tokenizer": "google/gemma-4-12b-it",
            }
        }

        self.llm = None
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_mapping.get(self.hf_model).get("tokenizer")
        )
        self.splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            self.tokenizer,
            chunk_size=8000,
            chunk_overlap=250,
        )

        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
    
    
    def download_model(self) -> bool:

        self.logger.info(f"Initializing download for model: {self.hf_model}")
        
        model_info = self.model_mapping.get(self.hf_model)
        model_path = self.models_dir / model_info.get("file_name")

        if model_path.exists():
            self.logger.info("✅ File already available in `models/` directory. Download has been canceled.")
        else:
            try: 
                self.logger.info("Starting model download")
                download = hf_hub_download(
                    repo_id = model_info.get("repo_id"),
                    filename = model_info.get("file_name"),
                    local_dir = self.models_dir,
                )
                self.logger.info(f"✅ Model download finished. Model saved in `models/` directory: {download}")
                return True
            
            except Exception as e:
                self.logger.error(f"❌ An error occured during model download: {e}")
                return False
    

    def init_model(self, temperature) -> bool:

        model_info = self.model_mapping.get(self.hf_model)
        model_name = str(self.models_dir / model_info.get("model"))

        try:
            llm = ChatOpenAI(
                base_url="http://localhost:8080/v1",
                api_key="not-needed",
                model=model_name,
                temperature=temperature,
            )
            self.llm = llm
            self.logger.info("✅ Model successfully initialized!!")
            return True
        
        except Exception as e:
            self.logger.error(f"❌ An error occured during model initializing: {e}")
            return False
    

    def model_inference(self, system: str, message: str) -> AIMessage:

        if self.llm is None:
            self.logger.error("❌ Model not initialized. Call init_model() first.")
            return None
        
        try:
            if self.hf_model in ["mistral"]:
                unified_message = " ".join([system, message])
                messages = [
                    HumanMessage(content=unified_message),
                ]
            else:
                messages = [
                    SystemMessage(content=system),
                    HumanMessage(content=message),
                ]
            response = self.llm.invoke(messages)
            self.logger.info("✅ Model successfully answered!!")
            return response

        except Exception as e:
            self.logger.error(f"❌ An error occured during model inference: {e}")
            return None
    

    def model_inference_json_output(self, system: str, message: str, schema: Type[T]) -> Optional[T]:

        if self.llm is None:
            self.logger.error("❌ Model not initialized. Call init_model() first.")
            return None

        try:
            structured_llm = self.llm.with_structured_output(
                schema,
                method="json_schema",
            )

            if self.hf_model in ["mistral"]:
                unified_message = " ".join([system, message])
                messages = [HumanMessage(content=unified_message)]
            else:
                messages = [
                    SystemMessage(content=system),
                    HumanMessage(content=message),
                ]

            response = structured_llm.invoke(messages)
            self.logger.info("✅ Model successfully answered!!")
            return response

        except Exception as e:
            self.logger.error(f"❌ An error occured during model inference: {e}")
            return None
    

    def _load_pdf(self, file: str) -> str:
        self.logger.info(f"Loading PDF file: {file}")
        try:
            reader = PdfReader(file)
            full_text = "".join(page.extract_text() for page in reader.pages)
            self.logger.info("✅ PDF file successfully loaded!!")
            return full_text
        except Exception as e:
            self.logger.error(f"❌ An error occured during file loading: {e}")
            return "None"

    
    def _split_text(self, text: str) -> int:
        chunks = self.splitter.split_text(text)
        return chunks