#!/usr/bin/env python3
"""
CLI tool for testing the AI Detector locally.

Usage:
    python test_script.py                    # Run with sample texts
    python test_script.py -t "Your text"     # Analyze specific text
    python test_script.py -f document.txt    # Analyze file content
"""

import argparse
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app


# Sample texts for demonstration
SAMPLE_HUMAN_TEXT = """
The door swung open at once. A tall, black-haired
witch in emerald-green robes stood there. She had a very
stern face and Harry's first thought was that this was not
someone to cross.
"""

SAMPLE_AI_TEXT = """
A tiny dragon hatched in Mira's teacup before dawn.
By noon it had learned her name and curled around her wrist like a bracelet.
By nightfall, they were already planning their first skyward adventure.
"""


def analyze_text(client: TestClient, name: str, text: str) -> None:
    """Analyze a single text and print results."""
    print(f"Analyzing: {name}")
    print("-" * 50)

    try:
        response = client.post("/detect", json={"text": text})

        if response.status_code == 200:
            result = response.json()
            print(f"Verdict:   {result['verdict']}")
            print(f"Score:     {result['final_score']:.4f} (0=Human, 1=AI)")
            print("\nDetailed Metrics:")
            print(f"  • Perplexity:   {result['details']['perplexity']:.2f}")
            print(f"  • Burstiness:   {result['details']['metrics']['burstiness']:.4f}")
            print(f"  • Neural Score: {result['details']['neural_score']:.4f}")
        else:
            print(f"Error: {response.status_code} - {response.text}")
    except Exception as e:
        print(f"Failed to analyze: {e}")

    print("-" * 50 + "\n")


def main(input_file: str | None = None, text_input: str | None = None) -> None:
    """Run AI detection on input text, file, or sample texts."""
    texts_to_analyze: list[tuple[str, str]] = []

    if input_file:
        path = Path(input_file)
        if not path.exists():
            print(f"Error: File '{input_file}' not found.")
            return
        try:
            content = path.read_text(encoding='utf-8')
            texts_to_analyze.append((f"File: {input_file}", content))
        except Exception as e:
            print(f"Error reading file: {e}")
            return
    elif text_input:
        texts_to_analyze.append(("Command Line Input", text_input))
    else:
        texts_to_analyze = [
            ("Sample Human-like", SAMPLE_HUMAN_TEXT),
            ("Sample AI-like", SAMPLE_AI_TEXT),
        ]

    print("\n=== AI Detector Analysis ===")
    print("Initializing system (this may take a moment to load models)...\n")

    with TestClient(app) as client:
        for name, text in texts_to_analyze:
            analyze_text(client, name, text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run AI Detector on text.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--file", "-f",
        type=str,
        help="Path to a text file to analyze",
    )
    parser.add_argument(
        "--text", "-t",
        type=str,
        help="Raw text string to analyze",
    )

    args = parser.parse_args()
    main(input_file=args.file, text_input=args.text)
