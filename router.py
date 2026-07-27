"""
router.py - Intelligent Multi-Criteria Agent Router
"""

from typing import List, Dict
from models import AgentProfile, AgentQuery, RoutingDecision
from registry import AgentRegistry
from models import QueryComplexity


def normalize(value, min_val, max_val, invert=False):
    if max_val == min_val:
        return 1.0
    score = (value - min_val) / (max_val - min_val)
    score = max(0.0, min(1.0, score))
    return 1 - score if invert else score


class AgentRouter:

    def __init__(self, registry: AgentRegistry):
        self.registry = registry

    def route(self, query: AgentQuery) -> RoutingDecision:

        agents = self.registry.list_all()

        if not agents:
            raise RuntimeError("No active agents available")

        lats = [a.metrics.avg_latency_ms for a in agents]
        costs = [a.metrics.cost_per_1k_tokens for a in agents]

        scores: Dict[str, float] = {}

        for agent in agents:

            acc = agent.metrics.accuracy_score
            lat = normalize(agent.metrics.avg_latency_ms, min(lats), max(lats), invert=True)
            cost = normalize(agent.metrics.cost_per_1k_tokens, min(costs), max(costs), invert=True)

            # Complexity-based weight tuning
            if query.complexity == QueryComplexity.HIGH:
                w_acc, w_lat, w_cost = 0.6, 0.25, 0.15
            elif query.complexity == QueryComplexity.LOW:
                w_acc, w_lat, w_cost = 0.3, 0.5, 0.2
            else:
                w_acc, w_lat, w_cost = 0.5, 0.3, 0.2

            score = w_acc * acc + w_lat * lat + w_cost * cost
            scores[agent.agent_id] = round(score, 4)

        best_agent_id = max(scores, key=scores.get)

        reasoning = (
            f"Selected based on weighted score (accuracy + latency + cost). "
            f"Best composite score = {scores[best_agent_id]}"
        )

        return RoutingDecision(
            query_id=query.query_id,
            selected_agent_id=best_agent_id,
            scores=scores,
            reasoning=reasoning,
            routing_strategy="weighted_score"
        )

    def route_query(self, query_text: str, task_mode: str = "Balanced") -> AgentProfile:
        agents = self.registry.list_all()
        if not agents:
            return None
            
        import sqlite3
        from pathlib import Path
        db_path = Path(__file__).with_name("marketplace.db")
        
        # Pull ELO if possible
        elo_dict = {}
        try:
            conn = sqlite3.connect(db_path, timeout=5)
            cursor = conn.cursor()
            cursor.execute("SELECT model, elo FROM elo_ratings")
            elo_dict = {row[0]: row[1] for row in cursor.fetchall()}
            conn.close()
        except Exception:
            pass
            
        scores = {}
        for agent in agents:
            base_score = 0
            if "coder" in agent.model_name.lower() or "qwen" in agent.model_name.lower():
                if task_mode == "Coding":
                    base_score += 1000
            elif "llama" in agent.model_name.lower() and task_mode == "Reasoning":
                base_score += 1000
            elif "mini" in agent.model_name.lower() and task_mode == "Fast Answer":
                base_score += 1000
                
            # Factor in real metrics
            accuracy_bonus = agent.metrics.accuracy_score * 500  # up to 500 points for perfect accuracy
            latency_penalty = min(agent.metrics.avg_latency_ms / 10.0, 300) # penalize up to 300 points for slowness
                
            elo = elo_dict.get(agent.model_name, 1200.0)
            scores[agent.agent_id] = base_score + elo + accuracy_bonus - latency_penalty
            
        best_agent_id = max(scores, key=scores.get)
        return self.registry.get(best_agent_id)