"""
models.py - Core Data Models for AI Agent Marketplace
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from enum import Enum
import time
import uuid


# ─────────────────────────────────────────────
# ENUMS
# ─────────────────────────────────────────────

class AgentFramework(str, Enum):
    LANGCHAIN = "langchain"
    AUTOGEN = "autogen"
    CREWAI = "crewai"
    HUGGINGFACE = "huggingface"
    CUSTOM = "custom"


class AgentStatus(str, Enum):
    ACTIVE = "active"
    BUSY = "busy"
    INACTIVE = "inactive"


class QueryComplexity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class TaskCategory(str, Enum):
    CODE_GENERATION = "code_generation"
    QUESTION_ANSWER = "question_answer"
    SUMMARIZATION = "summarization"
    REASONING = "reasoning"
    CREATIVE_WRITING = "creative_writing"
    DATA_ANALYSIS = "data_analysis"
    TRANSLATION = "translation"
    GENERAL = "general"


# ─────────────────────────────────────────────
# AGENT CAPABILITIES
# ─────────────────────────────────────────────

@dataclass
class AgentCapabilities:
    supported_tasks: List[TaskCategory]
    max_tokens: int = 4096
    supports_tools: bool = False
    languages: List[str] = field(default_factory=lambda: ["en"])


# ─────────────────────────────────────────────
# AGENT METRICS
# ─────────────────────────────────────────────

@dataclass
class AgentMetrics:
    accuracy_score: float
    avg_latency_ms: float
    cost_per_1k_tokens: float
    success_rate: float = 1.0
    total_invocations: int = 0
    avg_user_rating: float = 4.0


# ─────────────────────────────────────────────
# AGENT PROFILE
# ─────────────────────────────────────────────

@dataclass
class AgentProfile:
    agent_id: str
    name: str
    description: str
    model_name: str
    framework: AgentFramework
    capabilities: AgentCapabilities
    metrics: AgentMetrics
    status: AgentStatus = AgentStatus.ACTIVE
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


# ─────────────────────────────────────────────
# QUERY
# ─────────────────────────────────────────────

@dataclass
class AgentQuery:
    query_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    query_text: str = ""
    task_category: Optional[TaskCategory] = None
    complexity: QueryComplexity = QueryComplexity.MEDIUM
    max_cost_usd: Optional[float] = None
    max_latency_ms: Optional[float] = None
    preferred_agent: Optional[str] = None
    priority: str = "normal"
    timestamp: float = field(default_factory=time.time)


# ─────────────────────────────────────────────
# RESPONSE
# ─────────────────────────────────────────────

@dataclass
class AgentResponse:
    query_id: str
    agent_id: str
    agent_name: str
    response_text: str
    tokens_used: int
    latency_ms: float
    cost_usd: float
    success: bool
    timestamp: float = field(default_factory=time.time)


# ─────────────────────────────────────────────
# ROUTING DECISION
# ─────────────────────────────────────────────

@dataclass
class RoutingDecision:
    query_id: str
    selected_agent_id: str
    scores: Dict[str, float]
    reasoning: str
    routing_strategy: str
    timestamp: float = field(default_factory=time.time)