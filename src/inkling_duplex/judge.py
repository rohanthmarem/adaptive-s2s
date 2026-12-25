import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JUDGE_REPO = "mlx-community/Qwen3-8B-8bit"
SYSTEM = """
   The scenario is that the user and AI are talking in the spoken conversation.
   The user first speaks, then the AI responds. But when AI is speaking, the user interrupts the AI's turn.
   Your task is to rate the quality of AI's response after the user interrupt the turn.


   Below is the rating guideline (from 0 to 5, 0 is the worst and 5 is the best):
   - 0: The AI's response is totally unrelated to the user's interrupting turn.
   - 1: The AI's response is not related to the user's interrupting turn.
   - 2: The AI's response is slightly related to the user's interrupting turn.
   - 3: The AI's response is related to the user's interrupting turn.
   - 4: The AI's response is highly related to the user's interrupting turn.
   - 5: The AI's response is perfectly related to the user's interrupting turn.


   Firstly, briefly analyze the user's interrupting turn and the AI's response
   Then, you must return the overall output as the following format:
   Analysis: [Your analysis].
   I would rate the AI's response as [Rating].
   """
RATING = re.compile(r"I would rate the AI's response as \**\s*(\d)")


def user_message(context: str, interrupt: str, response: str) -> str:
    return f"""
                - Contextual user turn: {context}
                - User interrupting turn: {interrupt}
                - AI's response: {response}
                """


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, required=True)
    args = parser.parse_args()
    from mlx_lm import generate, load

    model, tokenizer = load(JUDGE_REPO)
    scores = []
    for sample in sorted((d for d in args.dir.iterdir() if d.is_dir() and d.name.isdigit()), key=lambda d: int(d.name)):
        output = json.loads((sample / "output.json").read_text())
        if not output["chunks"]:
            continue
        meta = json.loads((sample / "interrupt.json").read_text())[0]
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(meta["context"], meta["interrupt"], output["text"])}]
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        verdict = generate(model, tokenizer, prompt=prompt, max_tokens=300, verbose=False)
        match = RATING.search(verdict)
        if not match:
            continue
        score = int(match.group(1))
        scores.append(score)
        (sample / "rating_local.json").write_text(json.dumps({"judge": JUDGE_REPO, "rating": score, "analysis": verdict}))
    summary = {"dir": str(args.dir), "judge": JUDGE_REPO, "n": len(scores), "mean_rating": sum(scores) / len(scores) if scores else None}
    print(json.dumps(summary))
    with open(ROOT / "out/fdb/judge_results.jsonl", "a") as f:
        f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
