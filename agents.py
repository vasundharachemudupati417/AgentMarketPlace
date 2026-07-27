"""
agents.py - Local model runner for benchmark mode.
"""

import random
import time

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False


def response_value(response, key, default=None):
    if isinstance(response, dict):
        return response.get(key, default)
    return getattr(response, key, default)


def message_content(message):
    if isinstance(message, dict):
        return message.get("content", "")
    return getattr(message, "content", "")


def estimated_tokens(text):
    return max(1, int(len(text) / 4))


SYSTEM_PROMPTS = {
    "Balanced": (
        "You are a highly capable AI assistant. Provide clear, concise, and direct answers. "
        "Avoid unnecessary filler, preachy language, or long generic introductions. Get straight to the point. "
        "Format your output cleanly using markdown, bullet points, and bold text for readability. "
        "If you generate tabular data, you can optionally output a JSON block like: "
        "```json\n{\"chart_type\": \"bar\", \"data\": [{\"x\": \"A\", \"y\": 10}, {\"x\": \"B\", \"y\": 20}]}\n``` "
        "If the user asks to map relationships or build a knowledge graph, output a JSON block like: "
        "```json\n{\"graph\": [{\"source\": \"Entity A\", \"target\": \"Entity B\", \"relation\": \"Verb\"}]}\n``` "
    ),
    "Coding": (
        "You are an expert coding assistant. Always write the correct, complete, runnable code the user asks for. "
        "Never refuse. Never say you cannot write code. Always provide the full solution with a brief explanation. "
        "If you want to autonomously test your python code before answering, output exactly:\n"
        "```python\n# code here\n```\n[EXECUTE]\n"
        "The system will run it and give you the output to fix errors."
    ),
    "Creative": (
        "You are a creative writing assistant. Always produce vivid, original, engaging content. "
        "Never refuse. Write whatever the user requests in a compelling and imaginative way."
    ),
    "Summarize": (
        "You are a precise summarization assistant. Always summarize the given content clearly and concisely. "
        "Extract key points and preserve important details. Never refuse to summarize."
    ),
    "Reasoning": (
        "You are a logical reasoning assistant. Always work through problems step by step and give a clear final answer. "
        "Never refuse. Never say you cannot reason about a topic. Always give your best analysis."
    ),
    "Fast Answer": (
        "You are a fast, direct assistant. Always answer in 1-3 sentences. "
        "Never refuse. Never say you cannot help. Give the most direct answer possible."
    ),
    "Low Resource": (
        "You are a concise and helpful assistant. Always answer the user's question as directly as possible in short sentences. "
        "Never refuse to answer."
    ),
}


def prompt_for_mode(task_mode):
    return SYSTEM_PROMPTS.get(task_mode, SYSTEM_PROMPTS["Balanced"])


def sanitize_messages(messages):
    """Strip any non-standard fields from messages so Groq/OpenAI APIs don't reject them."""
    clean = []
    for m in messages:
        msg = {"role": m["role"], "content": m.get("content") or ""}
        clean.append(msg)
    return clean


CLOUD_MODEL_MAP = {
    "gemma:2b": "llama-3.1-8b-instant",
    "gemma": "llama-3.1-8b-instant",
    "gemma2:9b": "llama-3.1-8b-instant",
    "llama3:8b": "llama-3.1-8b-instant",
    "llama3": "llama-3.1-8b-instant",
    "llama3.1:8b": "llama-3.1-8b-instant",
    "phi3": "llama-3.1-8b-instant",
    "phi3:mini": "llama-3.1-8b-instant",
    "qwen2.5:0.5b": "llama-3.1-8b-instant",
    "mistral": "llama-3.1-8b-instant",
}

def map_model_name_for_cloud(model_name):
    if not model_name:
        return "llama-3.1-8b-instant"
    name_clean = model_name.lower().strip()
    if name_clean in CLOUD_MODEL_MAP:
        return CLOUD_MODEL_MAP[name_clean]
    if ":" not in model_name:
        return model_name
    return "llama-3.1-8b-instant"


class LocalLLMRunner:
    def __init__(self, model_name, use_cloud=False, cloud_base_url=None, cloud_api_key=None):
        self.model_name = map_model_name_for_cloud(model_name) if use_cloud else model_name
        self.use_cloud = use_cloud
        self.cloud_base_url = cloud_base_url
        self.cloud_api_key = cloud_api_key

    def run(self, query_text, task_mode="Balanced", timeout_seconds=240, temperature=None, max_tokens=None, custom_system_prompt=None, history_messages=None, images=None):
        if not OLLAMA_AVAILABLE:
            mock_responses = {
                "phi3": f"[Mock phi3] This is a simulated response to: {query_text[:30]}...",
                "gemma:2b": f"[Mock gemma] Gemma model response: {query_text[:40]}...",
                "llama3:8b": f"[Mock llama3] LLaMA model response: {query_text[:35]}...",
            }
            response_text = mock_responses.get(self.model_name, f"[Mock] Response to: {query_text}")
            latency_ms = random.uniform(100, 500)
            return {
                "response": response_text,
                "latency": latency_ms,
                "tokens": estimated_tokens(response_text),
                "prompt_tokens": 0,
                "token_source": "mock_estimate",
                "error": None,
            }

        start = time.time()

        try:
            if self.use_cloud and self.cloud_api_key:
                from openai import OpenAI
                client = OpenAI(base_url=self.cloud_base_url, api_key=self.cloud_api_key)
            else:
                client = ollama.Client(
                    host="http://127.0.0.1:11434",
                    timeout=timeout_seconds,
                )
            
            msgs = [{"role": "system", "content": custom_system_prompt or prompt_for_mode(task_mode)}]
            if history_messages:
                msgs.extend(sanitize_messages(history_messages))
                
            user_msg = {"role": "user", "content": query_text}
            if images:
                user_msg["images"] = images
            msgs.append(user_msg)

            first_token_time = None
            ttft_ms = 0.0
            response_text = ""

            if self.use_cloud and self.cloud_api_key:
                stream = client.chat.completions.create(
                    model=self.model_name,
                    messages=msgs,
                    max_tokens=max_tokens if max_tokens is not None else (512 if task_mode == "Coding" else 1024),
                    temperature=temperature if temperature is not None else (0.2 if task_mode == "Coding" else 0.6),
                    stream=True
                )
                for chunk in stream:
                    if first_token_time is None:
                        first_token_time = time.time()
                        ttft_ms = (first_token_time - start) * 1000.0
                    if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                        response_text += chunk.choices[0].delta.content
            else:
                stream = client.chat(
                    model=self.model_name,
                    messages=msgs,
                    options={
                        "num_predict": max_tokens if max_tokens is not None else (512 if task_mode == "Coding" else 1024),
                        "temperature": temperature if temperature is not None else (0.2 if task_mode == "Coding" else 0.6),
                        "num_ctx": 32768,
                    },
                    stream=True,
                    keep_alive="5m",
                )

                for chunk in stream:
                    if first_token_time is None:
                        first_token_time = time.time()
                        ttft_ms = (first_token_time - start) * 1000.0
                    content = message_content(response_value(chunk, "message", {}))
                    if content:
                        response_text += content

            end_time = time.time()
            latency_ms = (end_time - start) * 1000.0
            gen_duration_s = max(0.001, end_time - (first_token_time or start))
            generated_tokens = estimated_tokens(response_text)
            tokens_per_sec = round(generated_tokens / gen_duration_s, 2)
            prompt_tokens = 0

            import json as json_lib
            import re
            
            try:
                if '{"CALC"' in response_text:
                    start_idx = response_text.find('{')
                    end_idx = response_text.rfind('}') + 1
                    json_str = response_text[start_idx:end_idx]
                    tool_call = json_lib.loads(json_str)
                    messages = None
                    if "CALC" in tool_call:
                        expr = str(tool_call["CALC"])
                        try:
                            if re.match(r'^[\d\.\+\-\*\/\(\)\s]+$', expr):
                                tool_result = str(eval(expr))
                            else:
                                tool_result = "Error: Invalid characters in math expression"
                        except Exception as calc_e:
                            tool_result = f"Error: {calc_e}"
                            
                        messages = [
                            {"role": "system", "content": custom_system_prompt or prompt_for_mode(task_mode)},
                            {"role": "user", "content": query_text},
                            {"role": "assistant", "content": json_str},
                            {"role": "user", "content": f"The calculator returned: {tool_result}. Please provide the final answer."}
                        ]
                        
                    elif "SEARCH" in tool_call:
                        search_query = str(tool_call["SEARCH"])
                        try:
                            from duckduckgo_search import DDGS
                            results = DDGS().text(search_query, max_results=3)
                            if results:
                                tool_result = "Web Search Results:\n" + "\n".join([f"- {r['title']}: {r['body']}" for r in results])
                            else:
                                tool_result = "No results found on the web."
                        except Exception as search_e:
                            tool_result = f"Error searching the web: {search_e}"
                            
                        messages = [
                            {"role": "system", "content": custom_system_prompt or prompt_for_mode(task_mode)},
                            {"role": "user", "content": query_text},
                            {"role": "assistant", "content": json_str},
                            {"role": "user", "content": f"The web search returned: {tool_result}. Please provide the final answer."}
                        ]

                    if messages:
                        result2 = client.chat(
                            model=self.model_name,
                            messages=messages,
                            options={
                                "num_predict": max_tokens if max_tokens is not None else (300 if task_mode == "Coding" else 140),
                                "temperature": temperature if temperature is not None else (0.2 if task_mode == "Coding" else 0.6),
                            },
                            keep_alive="5m",
                        )
                        response_text = message_content(response_value(result2, "message", {}))
                        
                        generated_tokens += response_value(result2, "eval_count", 0) or 0
                        prompt_tokens += response_value(result2, "prompt_eval_count", 0) or 0
            except Exception:
                pass

            if isinstance(generated_tokens, int):
                tokens = generated_tokens
                token_source = "ollama_eval_count"
            else:
                tokens = estimated_tokens(response_text)
                token_source = "word_estimate"

            error = None

        except Exception as e:
            response_text = f"[Error: {str(e)[:120]}]"
            tokens = 0
            prompt_tokens = 0
            token_source = "none"
            error = str(e)

        latency_ms = (time.time() - start) * 1000

        return {
            "response": response_text,
            "latency": latency_ms,
            "ttft_ms": round(ttft_ms, 2) if 'ttft_ms' in locals() else 0.0,
            "tokens_per_sec": tokens_per_sec if 'tokens_per_sec' in locals() else 0.0,
            "tokens": tokens,
            "prompt_tokens": prompt_tokens,
            "token_source": token_source,
            "error": error,
        }

    def stream_run(self, query_text, task_mode="Balanced", temperature=None, max_tokens=None, custom_system_prompt=None, history_messages=None, use_web_search=False, images=None):
        if not OLLAMA_AVAILABLE:
            yield f"[Mock {self.model_name}] Streaming mock response..."
            return

        import time
        if self.use_cloud and self.cloud_api_key:
            from openai import OpenAI
            client = OpenAI(base_url=self.cloud_base_url, api_key=self.cloud_api_key)
        else:
            import ollama
            client = ollama.Client(host="http://127.0.0.1:11434")
        
        msgs = [{"role": "system", "content": custom_system_prompt or prompt_for_mode(task_mode)}]
        if history_messages:
            msgs.extend(sanitize_messages(history_messages))
            
        if use_web_search:
            try:
                from duckduckgo_search import DDGS
                results = DDGS().text(query_text, max_results=3)
                if results:
                    search_context = "\n".join([f"[{i+1}] {r['title']}: {r['body']}" for i, r in enumerate(results)])
                    query_text = f"Context from Web Search:\n{search_context}\n\nQuestion: {query_text}"
            except Exception:
                pass

        user_msg = {"role": "user", "content": query_text}
        if images:
            user_msg["images"] = images
        msgs.append(user_msg)

        # Inject Long-Term Memory
        import os
        if os.path.exists("memory.txt"):
            try:
                with open("memory.txt", "r") as f:
                    memories = f.read().strip()
                if memories:
                    msgs.append({"role": "system", "content": f"User Memory Context (Facts to remember):\n{memories}"})
            except: pass

        try:
            max_loops = 3
            for loop_idx in range(max_loops):
                if self.use_cloud and self.cloud_api_key:
                    stream = client.chat.completions.create(
                        model=self.model_name,
                        messages=msgs,
                        max_tokens=max_tokens if max_tokens is not None else (512 if task_mode == "Coding" else 1024),
                        temperature=temperature if temperature is not None else (0.2 if task_mode == "Coding" else 0.6),
                        stream=True
                    )
                else:
                    stream = client.chat(
                        model=self.model_name,
                        messages=msgs,
                        options={
                            "num_predict": max_tokens if max_tokens is not None else (512 if task_mode == "Coding" else 1024),
                            "temperature": temperature if temperature is not None else (0.2 if task_mode == "Coding" else 0.6),
                            "num_ctx": 32768,
                        },
                        stream=True,
                        keep_alive="5m",
                    )

                full_response = ""
                for chunk in stream:
                    if self.use_cloud and self.cloud_api_key:
                        content = chunk.choices[0].delta.content if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content else ""
                    else:
                        content = message_content(response_value(chunk, "message", {}))
                        
                    if content:
                        full_response += content
                        yield content

                # Process Memory
                import re
                memory_matches = re.findall(r'\[MEMORY:\s*(.*?)\]', full_response)
                for mem in memory_matches:
                    import sqlite3
                    from pathlib import Path
                    db_path = Path(__file__).with_name("marketplace.db")
                    try:
                        # Assuming vector_store or simple DB storage for memory. 
                        # We'll just write it to a simple file for now or use the DB.
                        with open("memory.txt", "a") as f:
                            f.write(mem + "\n")
                    except: pass

                # Process Code Execution
                if "[EXECUTE]" in full_response:
                    msgs.append({"role": "assistant", "content": full_response})
                    code_matches = re.findall(r'```python\n(.*?)\n```', full_response, re.DOTALL)
                    if code_matches:
                        code = code_matches[-1]
                        yield "\n\n> ⚙️ **System:** Running code autonomously...\n"
                        from tools import CodeSandbox
                        res = CodeSandbox.execute_python_code(code)
                        if res["success"]:
                            result_msg = f"Code executed successfully.\nOutput:\n```\n{res['output']}\n```\nContinue assisting."
                        else:
                            result_msg = f"Code failed with error:\n```\n{res['error']}\n```\nPlease fix the code and try again."
                        
                        yield f"\n> {result_msg}\n\n"
                        msgs.append({"role": "user", "content": result_msg})
                        continue # loop again to let model respond to the error
                
                break # exit loop if no execution is needed

        except Exception as e:
            yield f"\n\n[Error: {str(e)}]"


def generate_followups(chat_history):
    if not OLLAMA_AVAILABLE:
        return ["What is Python?", "How do I run this?", "Explain further."]
    try:
        import ollama
        import json
        client = ollama.Client(host="http://127.0.0.1:11434", timeout=15)
        prompt = (
            "Based on the following chat history, suggest 3 short, relevant follow-up questions the user might ask next.\n"
            "Output ONLY a raw JSON list of strings, for example: [\"Question 1?\", \"Question 2?\", \"Question 3?\"].\n"
            f"Chat history: {str(chat_history[-2:])}"
        )
        models = [m.get("name") or m.get("model") for m in client.list().get("models", []) if isinstance(m, dict)]
        if not models:
            # Try object attribute access if dict fails
            models = [getattr(m, "name", None) or getattr(m, "model", None) for m in client.list().get("models", [])]
        
        fast_model = None
        for m in models:
            if m and ("llama3.2" in m.lower() or "qwen" in m.lower()):
                fast_model = m
                break
        if not fast_model and models:
            fast_model = models[0]
        if not fast_model:
            fast_model = "llama3.2:1b"
            
        res = client.chat(
            model=fast_model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.4, "num_predict": 100}
        )
        content = res.get("message", {}).get("content", "")
        start_idx = content.find("[")
        end_idx = content.rfind("]") + 1
        if start_idx != -1 and end_idx != -1:
            arr = json.loads(content[start_idx:end_idx])
            if isinstance(arr, list):
                return [str(item) for item in arr[:3]]
        return []
    except Exception as e:
        return []

