"""
marketplace.py - Configurable benchmark mode.
Runs selected local models, scores successful responses, and selects the best one.
"""

import ollama
from concurrent.futures import ThreadPoolExecutor, as_completed
from agents import LocalLLMRunner

def get_installed_models():
    try:
        client = ollama.Client(host="http://127.0.0.1:11434")
        models = client.list()
        model_list = getattr(models, "models", None)
        if model_list is None and isinstance(models, dict):
            model_list = models.get("models", [])
        names = []
        for m in (model_list or []):
            if isinstance(m, dict):
                name = m.get("name") or m.get("model")
            else:
                name = getattr(m, "name", None) or getattr(m, "model", None)
            if name:
                names.append(name)
        return names if names else ["gemma:2b", "qwen2.5:1.5b", "llama3.2:1b"]
    except Exception:
        return ["gemma:2b", "qwen2.5:1.5b", "llama3.2:1b"]


DEFAULT_WEIGHTS = {
    "quality": 0.4,
    "latency": 0.4,
    "cost": 0.2,
}

TASK_PRESETS = {
    "Balanced": DEFAULT_WEIGHTS,
    "Coding": {"quality": 0.55, "latency": 0.25, "cost": 0.20},
    "Creative": {"quality": 0.50, "latency": 0.20, "cost": 0.30},
    "Summarize": {"quality": 0.45, "latency": 0.35, "cost": 0.20},
    "Reasoning": {"quality": 0.65, "latency": 0.20, "cost": 0.15},
    "Fast Answer": {"quality": 0.25, "latency": 0.60, "cost": 0.15},
    "Low Resource": {"quality": 0.25, "latency": 0.30, "cost": 0.45},
}


class AgentMarketplace:
    @property
    def MODELS(self):
        models = get_installed_models()
        return {m: 0.8 for m in models}

    def __init__(self):
        self.logs = []

    def _heuristic_score(self, query_text, response_text):
        """Fallback deterministic score based on length and basic traits."""
        if not response_text:
            return 0.0
        score = 0.5
        q_len = len(query_text.split())
        r_len = len(response_text.split())
        
        # Penalize if too short compared to query (unless query is tiny)
        if q_len > 10 and r_len < q_len / 2:
            score -= 0.2
        # Reward detail
        if r_len > 100:
            score += 0.1
        if r_len > 300:
            score += 0.1
        # Code blocks generally indicate effort for coding queries
        if "```" in response_text:
            score += 0.2
        return min(max(score, 0.0), 1.0)

    def evaluate_response(self, query_text, response_text, available_models, current_model):
        try:
            # If only this model is running, don't let it grade itself. Use heuristic.
            model_list = [m for m in available_models if m != current_model]
            if not model_list:
                return self._heuristic_score(query_text, response_text)
                
            import ollama
            import re
            
            judge_model = model_list[0]
            for m in model_list:
                if "llama" in m.lower() or "qwen" in m.lower():
                    judge_model = m
                    break
            
            client = ollama.Client(host="http://127.0.0.1:11434", timeout=30)
            prompt = f"Grade the following response to the user's query from 1 to 10 based on correctness and relevance. Output ONLY the number.\nQuery: {query_text}\nResponse: {response_text}"
            
            res = client.chat(
                model=judge_model,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.1, "num_predict": 10}
            )
            ans = res.get("message", {}).get("content", "").strip()
            match = re.search(r'\b(10|[1-9])\b', ans)
            if match:
                score = float(match.group())
                return score / 10.0
            return self._heuristic_score(query_text, response_text)
        except Exception:
            return self._heuristic_score(query_text, response_text)

    def normalize(self, values, invert=False):
        min_v = min(values)
        max_v = max(values)

        normalized = []
        for value in values:
            if max_v == min_v:
                norm = 0.5
            else:
                norm = (value - min_v) / (max_v - min_v)

            if invert:
                norm = 1 - norm

            normalized.append(norm)

        return normalized

    def run_model(self, model, quality_weight, query_text, task_mode, timeout_seconds, temperature=None, max_tokens=None, custom_system_prompt=None, history_messages=None, images=None, use_cloud=False, cloud_provider=None, cloud_base_url=None, cloud_api_key=None):
        runner = LocalLLMRunner(
            model, 
            use_cloud=use_cloud, 
            cloud_base_url=cloud_base_url, 
            cloud_api_key=cloud_api_key
        )
        run_result = runner.run(
            query_text,
            task_mode=task_mode,
            timeout_seconds=timeout_seconds,
            temperature=temperature,
            max_tokens=max_tokens,
            custom_system_prompt=custom_system_prompt,
            history_messages=history_messages,
            images=images
        )
        response = run_result["response"]
        latency = run_result["latency"]
        tokens = run_result["tokens"]
        success = bool(response) and not response.startswith("[Error:")
        cost = tokens / 100000 if tokens > 0 else 0

        return {
            "model": model,
            "response": response,
            "latency": latency,
            "ttft_ms": run_result.get("ttft_ms", 0.0),
            "tokens_per_sec": run_result.get("tokens_per_sec", 0.0),
            "tokens": tokens,
            "cost": cost,
            "quality": quality_weight,
            "success": success,
            "prompt_tokens": run_result["prompt_tokens"],
            "token_source": run_result["token_source"],
            "error": run_result["error"],
        }

    def selected_models(self, model_names=None):
        if not model_names:
            return self.MODELS

        unknown = [model for model in model_names if model not in self.MODELS]
        if unknown:
            raise ValueError(f"Unknown model selection: {', '.join(unknown)}")

        return {
            model: self.MODELS[model]
            for model in self.MODELS
            if model in model_names
        }

    def scoring_weights(self, task_mode="Balanced", weights=None):
        base = TASK_PRESETS.get(task_mode, DEFAULT_WEIGHTS).copy()
        if weights:
            for key in ("quality", "latency", "cost"):
                if key in weights:
                    base[key] = max(0, float(weights[key]))

        total = sum(base.values())
        if total <= 0:
            return DEFAULT_WEIGHTS.copy()

        return {key: value / total for key, value in base.items()}

    def timeout_result(self, model, quality_weight, timeout_seconds):
        return {
            "model": model,
            "response": f"[Error: timed out after {timeout_seconds}s]",
            "latency": timeout_seconds * 1000,
            "tokens": 0,
            "cost": 0,
            "quality": quality_weight,
            "success": False,
            "prompt_tokens": 0,
            "token_source": "none",
            "error": "timeout",
        }

    def submit_query(
        self,
        query_text,
        model_names=None,
        task_mode="Balanced",
        weights=None,
        per_model_timeout=240,
        temperature=None,
        max_tokens=None,
        custom_system_prompt=None,
        history_messages=None,
        images=None,
        model_params=None,
        use_cloud=False,
        cloud_provider=None,
        cloud_base_url=None,
        cloud_api_key=None
    ):
        raw_results = []
        models_to_run = self.selected_models(model_names)
        scoring = self.scoring_weights(task_mode, weights)
        weights = weights or {m: 0.8 for m in models_to_run}

        with ThreadPoolExecutor() as executor:
            future_to_model = {
                executor.submit(
                    self.run_model,
                    model,
                    weights.get(model, 1.0),
                    query_text,
                    task_mode,
                    per_model_timeout,
                    (model_params.get(model, {}).get("temperature", temperature) if model_params else temperature),
                    (model_params.get(model, {}).get("max_tokens", max_tokens) if model_params else max_tokens),
                    custom_system_prompt,
                    history_messages,
                    images,
                    use_cloud,
                    cloud_provider,
                    cloud_base_url,
                    cloud_api_key
                ): model
                for model in models_to_run
            }
            
            # Yield initial status
            yield {"status": "started", "total": len(models_to_run)}
            
            for future in as_completed(future_to_model):
                res = future.result()
                raw_results.append(res)
                yield {"status": "model_done", "model": res["model"], "success": res["success"]}

        model_order = {model: index for index, model in enumerate(models_to_run)}
        raw_results.sort(key=lambda result: model_order[result["model"]])

        def _grade(res):
            if res["success"]:
                res["quality"] = self.evaluate_response(query_text, res["response"], models_to_run, res["model"])
            else:
                res["quality"] = 0.0

        with ThreadPoolExecutor() as executor:
            futures = {executor.submit(_grade, res): res for res in raw_results}
            for future in as_completed(futures):
                res = futures[future]
                yield {"status": "model_graded", "model": res["model"]}

        if not any(result["success"] for result in raw_results):
            errors = "; ".join(
                f"{result['model']}: {result['response']}" for result in raw_results
            )
            raise RuntimeError(
                "All configured models failed. Check that Ollama is running and the "
                "models are installed. On slower machines, select one model or raise "
                f"the timeout in Advanced settings. Details: {errors}"
            )

        latencies = [result["latency"] for result in raw_results]
        costs = [result["cost"] for result in raw_results]

        if all(latency == 0 for latency in latencies):
            latencies = [1] * len(raw_results)
        if all(cost == 0 for cost in costs):
            costs = [0.0001] * len(raw_results)

        norm_latency = self.normalize(latencies, invert=True)
        norm_cost = self.normalize(costs, invert=True)

        final_results = []
        for index, result in enumerate(raw_results):
            if not result["success"]:
                score = 0
            else:
                score = (
                    scoring["quality"] * result["quality"]
                    + scoring["latency"] * norm_latency[index]
                    + scoring["cost"] * norm_cost[index]
                )

            result["score"] = round(score, 4)
            final_results.append(result)

        best = max(final_results, key=lambda item: item["score"])

        yield {
            "status": "complete",
            "result": {
                "best": best,
                "all_results": final_results,
                "scoring_weights": scoring,
                "task_mode": task_mode,
            }
        }
