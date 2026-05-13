# src/models/base.py
from pydantic import BaseModel
from datetime import datetime
from typing import Optional, List, Dict

class ChatMetadata(BaseModel):
    """Base metadata model for chat-related responses"""
    conversation_id: str
    timestamp: datetime