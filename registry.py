"""
registry.py - Agent Registry (Register + Discover Agents)
"""

import uuid
import time
from typing import Dict, List, Optional
from models import (
    AgentProfile,
    AgentCapabilities,
    AgentMetrics,
    AgentFramework,
    AgentStatus,
    TaskCategory,
)


class AgentRegistry:

    def __init__(self):
        self._agents: Dict[str, AgentProfile] = {}

    # ─────────────────────────────
    # Registration
    # ─────────────────────────────

    def register(self, profile: AgentProfile) -> AgentProfile:
        if not profile.agent_id:
            profile.agent_id = str(uuid.uuid4())

        profile.updated_at = time.time()
        self._agents[profile.agent_id] = profile
        return profile

    def unregister(self, agent_id: str) -> bool:
        if agent_id in self._agents:
            del self._agents[agent_id]
            return True
        return False

    def get(self, agent_id: str) -> Optional[AgentProfile]:
        return self._agents.get(agent_id)

    def list_all(self, active_only: bool = True) -> List[AgentProfile]:
        agents = list(self._agents.values())
        if active_only:
            agents = [a for a in agents if a.status == AgentStatus.ACTIVE]
        return agents

    # ─────────────────────────────
    # Discovery Filters
    # ─────────────────────────────

    def search(
        self,
        task_category: Optional[TaskCategory] = None,
        max_cost: Optional[float] = None,
        max_latency: Optional[float] = None,
    ) -> List[AgentProfile]:

        agents = self.list_all(active_only=True)

        if task_category:
            agents = [
                a for a in agents
                if task_category in a.capabilities.supported_tasks
            ]

        if max_cost is not None:
            agents = [
                a for a in agents
                if a.metrics.cost_per_1k_tokens <= max_cost
            ]

        if max_latency is not None:
            agents = [
                a for a in agents
                if a.metrics.avg_latency_ms <= max_latency
            ]

        return agents


# ─────────────────────────────
# Seed Initial Open-Source Agents
# ─────────────────────────────

from marketplace import get_installed_models

def seed_registry(registry: AgentRegistry):
    installed = get_installed_models()
    import sqlite3
    import json
    from pathlib import Path
    db_path = Path(__file__).with_name("marketplace.db")

    for model_name in installed:
        desc = "Local benchmark model"
        tasks = [TaskCategory.GENERAL, TaskCategory.QUESTION_ANSWER]
        
        if "llama" in model_name.lower():
            desc = "High accuracy reasoning model"
            tasks.extend([TaskCategory.REASONING, TaskCategory.CODE_GENERATION])
        elif "coder" in model_name.lower() or "qwen" in model_name.lower():
            desc = "Specialized model"
            tasks.append(TaskCategory.CODE_GENERATION)
            
        # Get real metrics if available
        accuracy = 0.5
        latency = 800
        cost = 0.0001
        try:
            conn = sqlite3.connect(db_path, timeout=5)
            cursor = conn.cursor()
            cursor.execute("SELECT all_results FROM queries")
            rows = cursor.fetchall()
            model_qualities = []
            model_latencies = []
            for (res_str,) in rows:
                if not res_str: continue
                try:
                    all_results = json.loads(res_str)
                    for r in all_results:
                        if r["model"] == model_name and r.get("success"):
                            model_qualities.append(r.get("quality", 0.0))
                            model_latencies.append(r.get("latency", 800))
                except:
                    pass
            if model_qualities:
                accuracy = sum(model_qualities) / len(model_qualities)
            if model_latencies:
                latency = sum(model_latencies) / len(model_latencies)
            conn.close()
        except:
            pass
            
        agent = AgentProfile(
            agent_id=f"agent-{model_name.replace(':', '-')}",
            name=model_name.title(),
            description=desc,
            model_name=model_name,
            framework=AgentFramework.CUSTOM,
            capabilities=AgentCapabilities(
                supported_tasks=tasks,
                max_tokens=8192
            ),
            metrics=AgentMetrics(
                accuracy_score=round(accuracy, 2),
                avg_latency_ms=int(latency),
                cost_per_1k_tokens=cost
            )
        )
        registry.register(agent)