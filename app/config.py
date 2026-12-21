from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    slack_bot_token: str = ""
    slack_app_token: str = ""
    slack_signing_secret: str = ""
    database_path: str = "./storage/proposals.db"
    chroma_path: str = "./storage/chroma"
    proposal_seed_dir: str = "./data/proposals"
    output_dir: str = "./storage/generated"
    chunk_size: int = 900
    chunk_overlap: int = 140
    top_k: int = 6
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
