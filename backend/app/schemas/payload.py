from pydantic import BaseModel, HttpUrl, Field
from typing import List, Optional
from datetime import datetime

class SocialMetadata(BaseModel):
    platform: str = Field(..., description="e.g., Twitter, Facebook, Reddit")
    author_username: str
    author_id: str
    post_id: str
    created_at: datetime
    followers_count: Optional[int] = 0

class MediaAsset(BaseModel):
    type: str = Field(..., description="image or video")
    url: HttpUrl

class IngestionPayload(BaseModel):
    text_content: str = Field(..., description="The main text of the narrative/claim.")
    social_metadata: Optional[SocialMetadata] = None
    media_assets: Optional[List[MediaAsset]] = []
    source_url: Optional[HttpUrl] = None

class IngestionResponse(BaseModel):
    request_id: str
    status: str
    message: str
