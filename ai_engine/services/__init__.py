"""Application services for MindMate.

The service package intentionally keeps its public surface small.  Importing
it does not import Streamlit, LangChain, ChromaDB, or any other
optional runtime dependency.
"""

from .assistant import AssistantService, build_assistant

__all__ = ["AssistantService", "build_assistant"]
