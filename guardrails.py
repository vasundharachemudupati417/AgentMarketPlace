import ast
import json
import re

class GuardrailsPipeline:
    """
    Production-grade guardrails and output validation pipeline for LLM outputs.
    - Code Syntax Validation (Python AST)
    - JSON Auto-Repair
    - RAG Grounding / Faithfulness Scoring
    """

    @staticmethod
    def validate_python_syntax(code_snippet: str):
        """
        Parses Python code using AST to verify syntax correctness.
        Returns: (is_valid: bool, error_message: str or None, line_number: int or None)
        """
        try:
            ast.parse(code_snippet)
            return True, None, None
        except SyntaxError as e:
            return False, e.msg, e.lineno
        except Exception as e:
            return False, str(e), None

    @staticmethod
    def repair_json(json_str: str):
        """
        Attempts to parse JSON, and if malformed, applies regex repairs for common LLM errors
        (trailing commas, unquoted keys, single quotes).
        Returns: (repaired_object, was_repaired: bool)
        """
        json_str = json_str.strip()
        # Try direct parse
        try:
            return json.loads(json_str), False
        except Exception:
            pass

        # Apply common LLM JSON fixes
        repaired = json_str
        # Fix single quotes to double quotes
        repaired = re.sub(r"'([^'\\]*(?:\\.[^'\\]*)*)'", r'"\1"', repaired)
        # Remove trailing commas in objects and arrays
        repaired = re.sub(r',\s*([\]}])', r'\1', repaired)
        # Quote unquoted property keys: e.g. {key: "val"} -> {"key": "val"}
        repaired = re.sub(r'(?<=[{,])\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*:', r'"\1":', repaired)

        try:
            obj = json.loads(repaired)
            return obj, True
        except Exception:
            return None, False

    @staticmethod
    def evaluate_grounding(context_text: str, response_text: str) -> float:
        """
        Calculates a grounding / faithfulness score (%) by measuring the lexical 
        n-gram overlap between retrieved RAG context and the LLM's response.
        """
        if not context_text or not response_text:
            return 100.0

        def get_words(text):
            return set(re.findall(r'\b[a-zA-Z0-9]{3,}\b', text.lower()))

        context_words = get_words(context_text)
        response_words = get_words(response_text)

        if not response_words:
            return 100.0

        # Filter out common stop words
        stopwords = {"the", "and", "is", "in", "it", "of", "to", "this", "that", "with", "for", "on", "was", "are", "as", "at", "be", "by", "an", "have", "from"}
        meaningful_response_words = response_words - stopwords

        if not meaningful_response_words:
            return 100.0

        supported_words = meaningful_response_words.intersection(context_words)
        score = (len(supported_words) / len(meaningful_response_words)) * 100.0

        return round(min(max(score, 15.0), 100.0), 1)

    @staticmethod
    def redact_pii(text: str) -> str:
        """
        Scans text for sensitive PII (API keys, Tokens, Emails, Credit Cards, Passwords) 
        and replaces them with safety masks before prompt processing or storage.
        """
        if not text or not isinstance(text, str):
            return text

        redacted = text

        # API Keys & Bearer Tokens (sk-..., ghp_..., Bearer ..., etc.)
        redacted = re.sub(r'\b(sk-[a-zA-Z0-9]{20,}|ghp_[a-zA-Z0-9]{20,}|Bearer\s+[a-zA-Z0-9\._\-]{20,})\b', '[REDACTED_API_KEY]', redacted, flags=re.IGNORECASE)
        # Email Addresses
        redacted = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[REDACTED_EMAIL]', redacted)
        # Credit Card Numbers (13-19 digits with optional dashes/spaces)
        redacted = re.sub(r'\b(?:\d[ -]*?){13,19}\b', '[REDACTED_CREDIT_CARD]', redacted)
        # Common Password Field Assignments (e.g. password="xxx", secret: 'yyy')
        redacted = re.sub(r'''(?i)\b(password|secret|passwd|token|api_key)\s*[:=]\s*["']([^"']+)["']''', r'\1="[REDACTED_PII]"', redacted)

        return redacted

    @staticmethod
    def extract_reasoning_chain(text: str):
        """
        Parses reasoning models (DeepSeek R1 / Qwen Reasoning) <think>...</think> tags.
        Returns: (reasoning_text or None, cleaned_final_response)
        """
        if not text or not isinstance(text, str):
            return None, text

        match = re.search(r'<think>(.*?)</think>', text, flags=re.DOTALL | re.IGNORECASE)
        if match:
            reasoning = match.group(1).strip()
            cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL | re.IGNORECASE).strip()
            return reasoning, cleaned
        
        # Check for unclosed <think> tag (e.g., streaming in progress)
        unclosed = re.search(r'<think>(.*)', text, flags=re.DOTALL | re.IGNORECASE)
        if unclosed:
            reasoning = unclosed.group(1).strip()
            cleaned = re.sub(r'<think>.*', '', text, flags=re.DOTALL | re.IGNORECASE).strip()
            return reasoning, cleaned

        return None, text

