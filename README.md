# ML-project
Machine learning Project Using Python
"""LLM Log Investigator: explains suspicious SSH logins using retrieval + a local LLM.

Setup:
    pip install scikit-learn
    install Ollama (https://ollama.com), then: ollama pull llama3.2:1b
Run:
    python log_assistant.py                  # evaluate on the test cases
    python log_assistant.py llama3.2         # evaluate another model
    python log_assistant.py llama3.2:1b auth.log   # investigate a log file
"""
import json
import re
import sys
import time
import urllib.request
from collections import defaultdict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Security notes: the knowledge base that gets searched
NOTES = [
    "brute_force: many failed password attempts from one IP against one username, "
    "with no successful login. Action: block the IP and use SSH keys.",
    "password_spraying: one IP fails against many different usernames, only a few "
    "attempts each, with no successful login. Action: block the IP, review accounts.",
    "compromised: many failed password attempts followed by a successful login from the "
    "same IP. Action: lock the account, reset credentials, check the session.",
    "normal: one or two failed attempts on one username, usually followed by a "
    "successful login. This is a typing mistake. Action: none.",
]
LABELS = ["brute_force", "password_spraying", "compromised", "normal"]

LINE = re.compile(
    r"(Failed|Accepted) password for (?:invalid user )?(\S+) from (\S+)"
)


def summarize(lines):
    """Group log lines by IP and count what happened."""
    events = defaultdict(list)
    for line in lines:
        match = LINE.search(line)
        if match:
            status, user, ip = match.groups()
            events[ip].append((status, user))
    result = {}
    for ip, items in events.items():
        failed = [user for status, user in items if status == "Failed"]
        if not failed:
            continue
        success = any(status == "Accepted" for status, _ in items)
        users = len(set(failed))
        volume = "many" if len(failed) >= 5 else "one or two"
        target = "one username" if users == 1 else "many different usernames"
        outcome = "followed by a successful login" if success else "with no successful login"
        result[ip] = (
            f"{volume} failed password attempts ({len(failed)}) against {target} "
            f"({users}), {outcome}"
        )
    return result


def retrieve(query, k=2):
    """Return the k notes most similar to the query (TF-IDF retrieval)."""
    # Match on the description only, not the suggested action
    texts = [note.split("Action:")[0] for note in NOTES]
    matrix = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(texts + [query])
    scores = cosine_similarity(matrix[-1], matrix[:-1])[0]
    return [NOTES[i] for i in scores.argsort()[::-1][:k]]


def ask_llm(model, summary):
    notes = "\n".join(retrieve(summary))
    prompt = (
        "You are a security analyst. Use the notes to classify the activity.\n"
        f"Notes:\n{notes}\n\nActivity: {summary}\n\n"
        f'Reply in JSON with keys "label" (one of {LABELS}) and "reason".'
    )
    body = json.dumps({
        "model": model, "prompt": prompt, "stream": False,
        "format": "json", "options": {"temperature": 0},
    }).encode()
    request = urllib.request.Request(
        "http://localhost:11434/api/generate", body,
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        text = json.load(response)["response"]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"label": "unreadable", "reason": text}


def make_log(failed_users, success_user=None, ip="10.0.0.5"):
    lines = [f"sshd: Failed password for {u} from {ip} port 22" for u in failed_users]
    if success_user:
        lines.append(f"sshd: Accepted password for {success_user} from {ip} port 22")
    return lines


NAMES = ["admin", "test", "oracle", "guest", "ubuntu", "git", "ftp", "pi",
         "backup", "deploy", "mysql", "www"]

# Labelled test cases: (log lines, correct label)
TESTS = [
    (make_log(["root"] * 25), "brute_force"),
    (make_log(["admin"] * 60), "brute_force"),
    (make_log(["ubuntu"] * 15), "brute_force"),
    (make_log(NAMES[:8]), "password_spraying"),
    (make_log(NAMES), "password_spraying"),
    (make_log(NAMES[:6] * 2), "password_spraying"),
    (make_log(["root"] * 20, "root"), "compromised"),
    (make_log(["deploy"] * 9, "deploy"), "compromised"),
    (make_log(["admin"] * 14, "admin"), "compromised"),
    (make_log(["bala"], "bala"), "normal"),
    (make_log(["priya"] * 2, "priya"), "normal"),
    (make_log(["arun"]), "normal"),
]


def evaluate(model):
    correct, seconds = 0, 0.0
    for number, (lines, expected) in enumerate(TESTS, 1):
        summary = next(iter(summarize(lines).values()))
        start = time.time()
        answer = ask_llm(model, summary)
        seconds += time.time() - start
        got = answer.get("label")
        correct += got == expected
        print(f"{number:2}. expected {expected:18} got {got}")
    print(f"\nModel: {model}")
    print(f"Accuracy: {correct}/{len(TESTS)} = {correct / len(TESTS):.0%}")
    print(f"Average time per case: {seconds / len(TESTS):.1f} s")


if __name__ == "__main__":
    model_name = sys.argv[1] if len(sys.argv) > 1 else "llama3.2:1b"
    if len(sys.argv) > 2:
        with open(sys.argv[2], errors="ignore") as log_file:
            for address, activity in summarize(log_file).items():
                print(address, "|", activity)
                print("  ", ask_llm(model_name, activity))
    else:
        evaluate(model_name)