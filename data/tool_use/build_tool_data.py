import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data" / "raw" / "vector_tool_use.jsonl"

EXAMPLES = [
    {
        "category": "engineering",
        "messages": [
            {"role": "user", "content": "What files are in my project?"},
            {"role": "assistant", "content": '{"tool":"inspect_project","arguments":{}}'},
            {"role": "user", "content": 'Tool result: {"workspace":"workspace","file_count":2,"files":["main.py","README.md"]}'},
            {"role": "assistant", "content": "Your project contains main.py and README.md."}
        ]
    },
    {
        "category": "coding",
        "messages": [
            {"role": "user", "content": "Read main.py so you can explain what it does."},
            {"role": "assistant", "content": '{"tool":"read_file","arguments":{"path":"main.py"}}'},
            {"role": "user", "content": 'Tool result: {"status":"success","result":"print(1 + 1)"}'},
            {"role": "assistant", "content": "main.py prints the result of adding 1 and 1, which is 2."}
        ]
    },
    {
        "category": "coding",
        "messages": [
            {"role": "user", "content": "Find every occurrence of TODO in my project."},
            {"role": "assistant", "content": '{"tool":"search_files","arguments":{"query":"TODO"}}'},
            {"role": "user", "content": 'Tool result: {"status":"success","result":[{"file":"main.py","line":8,"text":"# TODO: validate input"}]}'},
            {"role": "assistant", "content": "I found one TODO in main.py on line 8: validate input."}
        ]
    },
    {
        "category": "coding",
        "messages": [
            {"role": "user", "content": "Search the project for the function calculate_total."},
            {"role": "assistant", "content": '{"tool":"search_files","arguments":{"query":"calculate_total"}}'},
            {"role": "user", "content": 'Tool result: {"status":"success","result":[{"file":"billing.py","line":12,"text":"def calculate_total(items):"}]}'},
            {"role": "assistant", "content": "The function calculate_total is defined in billing.py on line 12."}
        ]
    },
    {
        "category": "engineering",
        "messages": [
            {"role": "user", "content": "Inspect my project, then find references to FastAPI."},
            {"role": "assistant", "content": '{"tool":"inspect_project","arguments":{}}'},
            {"role": "user", "content": 'Tool result: {"status":"success","result":{"files":["server.py","requirements.txt"]}}'},
            {"role": "assistant", "content": '{"tool":"search_files","arguments":{"query":"FastAPI"}}'},
            {"role": "user", "content": 'Tool result: {"status":"success","result":[{"file":"server.py","line":1,"text":"from fastapi import FastAPI"}]}'},
            {"role": "assistant", "content": "I found a FastAPI import in server.py on line 1."}
        ]
    },
    {
        "category": "coding",
        "messages": [
            {"role": "user", "content": "Check whether my project contains a file called app.py."},
            {"role": "assistant", "content": '{"tool":"inspect_project","arguments":{}}'},
            {"role": "user", "content": 'Tool result: {"status":"success","result":{"files":["main.py","README.md"]}}'},
            {"role": "assistant", "content": "I checked the project files. There is no app.py in the listed files."}
        ]
    },
    {
        "category": "engineering",
        "messages": [
            {"role": "user", "content": "Find references to pytest in this project."},
            {"role": "assistant", "content": '{"tool":"search_files","arguments":{"query":"pytest"}}'},
            {"role": "user", "content": 'Tool result: {"status":"success","result":[{"file":"requirements.txt","line":2,"text":"pytest"}]}'},
            {"role": "assistant", "content": "pytest is referenced in requirements.txt on line 2."}
        ]
    },
    {
        "category": "coding",
        "messages": [
            {"role": "user", "content": "Explain how to fix a Python error, but do not inspect any files."},
            {"role": "assistant", "content": "I can explain the error directly. Share the traceback and relevant code, and I'll help diagnose it."}
        ]
    },
    {
        "category": "instruction",
        "messages": [
            {"role": "user", "content": "Do not modify any files. Just tell me how you would approach debugging a failing test."},
            {"role": "assistant", "content": "I would inspect the failing test and its traceback, identify the relevant implementation, reproduce the failure, and propose a minimal fix. I would not modify files."}
        ]
    },
    {
        "category": "coding",
        "messages": [
            {"role": "user", "content": "Find the word password in the source files."},
            {"role": "assistant", "content": '{"tool":"search_files","arguments":{"query":"password"}}'},
            {"role": "user", "content": 'Tool result: {"status":"success","result":[{"file":"auth.py","line":4,"text":"password_hash = hash_password(value)"}]}'},
            {"role": "assistant", "content": "I found a reference to password_hash in auth.py on line 4."}
        ]
    },
    {
        "category": "engineering",
        "messages": [
            {"role": "user", "content": "Read README.md and summarize the project."},
            {"role": "assistant", "content": '{"tool":"read_file","arguments":{"path":"README.md"}}'},
            {"role": "user", "content": 'Tool result: {"status":"success","result":"# Example Project\\nA small Python application."}'},
            {"role": "assistant", "content": "The README describes a small Python application called Example Project."}
        ]
    },
    {
        "category": "coding",
        "messages": [
            {"role": "user", "content": "Search for the word import in my project, then summarize the results."},
            {"role": "assistant", "content": '{"tool":"search_files","arguments":{"query":"import"}}'},
            {"role": "user", "content": 'Tool result: {"status":"success","result":[{"file":"main.py","line":1,"text":"import os"},{"file":"api.py","line":1,"text":"from fastapi import FastAPI"}]}'},
            {"role": "assistant", "content": "I found two import statements: import os in main.py and a FastAPI import in api.py."}
        ]
    }
]


def main():
    raw_dir = OUTPUT.parent
    raw_dir.mkdir(parents=True, exist_ok=True)

    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT} already exists. Refusing to overwrite it."
        )

    with OUTPUT.open("w", encoding="utf-8") as file:
        for example in EXAMPLES:
            file.write(json.dumps(example, ensure_ascii=False) + "\n")

    print(f"Created: {OUTPUT}")
    print(f"Examples: {len(EXAMPLES)}")
    print("Categories:")
    for category in sorted({item["category"] for item in EXAMPLES}):
        count = sum(item["category"] == category for item in EXAMPLES)
        print(f"  {category}: {count}")


if __name__ == "__main__":
    main()
