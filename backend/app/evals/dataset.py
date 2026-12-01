from hashlib import sha256
from json import dumps, loads
from pathlib import Path
from unicodedata import normalize

DATASET = Path(__file__).resolve().parents[3] / "examples" / "evaluation-cases.json"


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def load_dataset() -> tuple[list[dict], str]:
    data = DATASET.read_bytes()
    cases = loads(data)
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("评测集为空或存在重复编号。")
    return cases, sha256(data).hexdigest()


def snapshot_digest(cases: list[dict]) -> str:
    return sha256(dumps(cases, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def question_key(question: str) -> str:
    canonical = "".join(char for char in normalize("NFKC", question).casefold() if char.isalnum())
    return sha256(canonical.encode()).hexdigest()


def candidate_case(row) -> dict:
    source = "execution" if row["source_run_id"] is not None else "feedback"
    case = {"id": f"{source}-{row['id']}", "type": source if row["expect"] == "answer" else "no_answer",
            "role": "staff", "question": row["question"], "expect": row["expect"]}
    if row["gold_anchor"] is not None:
        case["gold"] = [row["gold_anchor"]]
    return case
