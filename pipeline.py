"""
pipeline.py - Multi-agent sequential chaining pipeline.
Passes the output of model A as context into model B to enable collaborative workflows.
"""

class AgentPipeline:
    def __init__(self, runner_func):
        self.runner_func = runner_func

    def execute_chain(self, initial_query: str, model_chain: list[str], task_mode: str = "Balanced") -> list[dict]:
        chain_results = []
        current_input = initial_query
        
        for step_idx, model in enumerate(model_chain):
            step_prompt = (
                f"Step {step_idx + 1} of Pipeline.\n"
                f"Previous Stage Output:\n{current_input}\n\n"
                f"Your task: Refine, improve, or build upon the output above according to the user's initial goal: {initial_query}"
            ) if step_idx > 0 else current_input
            
            res = self.runner_func(model, step_prompt, task_mode)
            chain_results.append({
                "step": step_idx + 1,
                "model": model,
                "input": step_prompt,
                "output": res.get("response", ""),
                "latency": res.get("latency", 0)
            })
            current_input = res.get("response", "")
            
        return chain_results
