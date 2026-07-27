"""
tools.py - Built-in tools for AI Agents (Web Search, Python Execution, Calculator).
"""

import urllib.request
import urllib.parse
import re
import sys
import io

def web_search_raw(query: str, max_results: int = 4) -> list:
    """Performs a web search using ddgs and returns raw dictionaries."""
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            return list(ddgs.text(query, max_results=max_results))
    except Exception as e:
        print(f"Web search error: {e}")
        return []

def web_search(query: str, max_results: int = 4) -> str:
    """Performs a web search using the modern ddgs library with full citations."""
    results = web_search_raw(query, max_results)
    if not results:
        return "No web search results found."
    formatted = []
    for idx, r in enumerate(results, 1):
        title = r.get("title", "Untitled")
        url = r.get("href", "#")
        body = r.get("body", "")
        formatted.append(f"[{idx}] {title}\nURL: {url}\nSummary: {body}\n")
    return "\n".join(formatted)

class CodeSandbox:
    """Isolated Python code execution sandbox with process isolation & timeouts."""

    @staticmethod
    def execute_python_code(code: str, timeout_seconds: int = 10) -> dict:
        import subprocess
        import tempfile
        import os

        try:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
                f.write(code)
                tmp_path = f.name

            proc = subprocess.run(
                [sys.executable, tmp_path],
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )

            try:
                os.remove(tmp_path)
            except Exception:
                pass

            if proc.returncode == 0:
                return {
                    "success": True,
                    "output": proc.stdout if proc.stdout else "(Executed successfully with no console output)",
                    "error": None,
                }
            else:
                return {
                    "success": False,
                    "output": proc.stdout,
                    "error": proc.stderr,
                }
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "output": None,
                "error": f"Execution Timed Out ({timeout_seconds}s limit reached)",
            }
        except Exception as e:
            return {
                "success": False,
                "output": None,
                "error": str(e),
            }

def execute_python_code(code: str) -> str:
    """Legacy compatibility wrapper."""
    res = CodeSandbox.execute_python_code(code)
    if res["success"]:
        return res["output"]
    return f"Execution Error: {res['error']}"

def crawl_website(url: str, max_pages: int = 5) -> str:
    """Recursively crawls a website up to max_pages and returns text content."""
    import requests
    from bs4 import BeautifulSoup
    from urllib.parse import urljoin, urlparse

    visited = set()
    to_visit = [url]
    base_domain = urlparse(url).netloc
    crawled_text = []

    while to_visit and len(visited) < max_pages:
        current_url = to_visit.pop(0)
        if current_url in visited:
            continue
            
        try:
            resp = requests.get(current_url, timeout=5)
            if resp.status_code == 200:
                visited.add(current_url)
                soup = BeautifulSoup(resp.text, 'html.parser')
                
                # Extract text
                for script in soup(["script", "style", "nav", "footer", "header"]):
                    script.decompose()
                
                text = soup.get_text(separator=' ', strip=True)
                title = soup.title.string if soup.title else current_url
                crawled_text.append(f"--- Page: {title} ({current_url}) ---\n{text}\n")
                
                # Find new links
                for link in soup.find_all('a', href=True):
                    next_url = urljoin(current_url, link['href'])
                    if urlparse(next_url).netloc == base_domain and next_url not in visited:
                        to_visit.append(next_url)
        except Exception:
            pass

    if not crawled_text:
        return "Failed to crawl or empty content."
    
    return "\n".join(crawled_text)
