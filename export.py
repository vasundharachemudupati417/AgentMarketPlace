"""
export.py - Export chat histories and benchmark results to Markdown, HTML, or text format.
"""

def generate_markdown_report(history_item: dict) -> str:
    lines = [
        f"# Benchmark Report - Run #{history_item.get('id', 'N/A')}",
        f"**Date:** {history_item.get('timestamp', 'N/A')}",
        f"**Task Mode:** {history_item.get('task_mode', 'N/A')}",
        f"**Query:** {history_item.get('query_text', '')}",
        "\n---",
        f"## Best Model Response ({history_item.get('best_model', 'N/A')})",
        f"**Score:** {history_item.get('best_score', 0)} | **Latency:** {history_item.get('latency_ms', 0)} ms",
        "\n" + history_item.get('best_response', ''),
        "\n---",
        "## All Evaluated Models"
    ]
    
    for res in history_item.get('all_results', []):
        lines.append(f"### {res.get('model', 'Model')}")
        lines.append(f"- **Score:** {res.get('score', 0)}")
        lines.append(f"- **Latency:** {res.get('latency', 0)} ms")
        lines.append(f"- **Tokens:** {res.get('tokens', 0)}")
        lines.append(f"\n```\n{res.get('response', '')}\n```\n")
        
    return "\n".join(lines)

def generate_html_report(history_item: dict) -> str:
    try:
        import markdown
        md_content = generate_markdown_report(history_item)
        html_body = markdown.markdown(md_content, extensions=['fenced_code', 'tables'])
    except ImportError:
        # Fallback if markdown is not installed
        html_body = f"<pre>{generate_markdown_report(history_item)}</pre>"
        
    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Benchmark Report #{history_item.get('id', 'N/A')}</title>
<style>
    body {{
        font-family: 'Inter', 'Helvetica Neue', sans-serif;
        line-height: 1.6;
        color: #333;
        max-width: 900px;
        margin: 40px auto;
        padding: 20px;
        background-color: #f9fafb;
    }}
    h1 {{ color: #1e3a8a; border-bottom: 2px solid #1e3a8a; padding-bottom: 10px; }}
    h2 {{ color: #2563eb; margin-top: 30px; }}
    h3 {{ color: #4338ca; margin-top: 25px; }}
    pre {{ background: #1e293b; color: #f8fafc; padding: 15px; border-radius: 8px; overflow-x: auto; }}
    code {{ font-family: 'Fira Code', monospace; font-size: 14px; }}
    .container {{ background: white; padding: 40px; border-radius: 12px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1); }}
</style>
</head>
<body>
<div class="container">
{html_body}
</div>
</body>
</html>
"""
    return html
