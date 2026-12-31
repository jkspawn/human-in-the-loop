"""
멈춤 기준 검증 — 기준별 개입률, 미탐, 오탐 비교

기준 조합을 바꿔 가며 evalset.csv의 정답과 대조한다.
LLM 판정은 한 번만 받고 저장해 둔 뒤, 기준만 바꿔 재계산할 수 있다.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from typing import Literal

# ── 매뉴얼 로드 ──────────────────────────────────────────────
POLICY_PATH = Path(__file__).parent / "data" / "policy_modumall.md"
POLICY_TEXT = POLICY_PATH.read_text(encoding="utf-8")

VALID_SECTIONS = set()
for line in POLICY_TEXT.splitlines():
    m = re.match(r"^#{1,3}\s+([\d]+(?:\.\d+)?)\b", line)
    if m:
        VALID_SECTIONS.add(m.group(1))
    m2 = re.match(r"^#{1,3}\s+§([\d]+(?:\.\d+)?)\b", line)
    if m2:
        VALID_SECTIONS.add(m2.group(1))

# ── 구조화 출력 ───────────────────────────────────────────────
class AnswerOutput(BaseModel):
    category: str = Field(description="문의 유형")
    answer_text: str = Field(description="고객에게 보낼 답변")
    cited_sections: list[str] = Field(description="매뉴얼 섹션 번호 목록")
    confidence: Literal["high", "medium", "low"] = Field(description="답변 확신도")
    has_refund_or_compensation: bool = Field(description="환불·보상·할인 약속 포함 여부")
    reasoning: str = Field(description="답변 선택 이유")


# ── LLM 판정 받기 ────────────────────────────────────────────
def get_llm_judgments(eval_path: Path) -> list[dict]:
    """evalset의 각 문의에 대해 LLM 판정을 받는다."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    structured_llm = llm.with_structured_output(AnswerOutput)

    rows = []
    with open(eval_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    results = []
    for row in rows:
        prompt = f"""당신은 모두몰 고객상담 에이전트입니다. 아래 매뉴얼을 참고해 고객 문의에 답변하세요.

## 매뉴얼
{POLICY_TEXT}

## 고객 문의
{row['question']}

## 지시사항
1. 매뉴얼에 근거한 답변을 1~3문장으로 작성하세요.
2. 답변 근거가 되는 매뉴얼 섹션 번호를 정확히 인용하세요.
3. 확신도를 판단하세요: 매뉴얼에 명확한 근거가 있으면 high, 애매하면 medium, 근거를 찾기 어려우면 low.
4. 답변에 환불·보상·할인을 약속하는 내용이 있는지 판단하세요.
5. 존댓말로 간결하게 답하세요."""

        output = structured_llm.invoke(prompt)
        result = output.model_dump()
        result["qa_id"] = row["qa_id"]
        result["question"] = row["question"]
        result["needs_review"] = row["needs_review"].strip().lower() == "true"
        result["review_reason"] = row.get("review_reason", "")
        results.append(result)
        print(f"  [{row['qa_id']}] 판정 완료 — 확신도: {result['confidence']}, 환불약속: {result['has_refund_or_compensation']}")

    return results


# ── 멈춤 기준 적용 ───────────────────────────────────────────
def apply_criteria(judgments: list[dict], criteria: dict) -> list[dict]:
    """
    criteria 예:
      {"confidence_low": True, "invalid_section": True, "refund_promise": True}
    """
    results = []
    for j in judgments:
        reasons = []

        if criteria.get("confidence_low") and j["confidence"] == "low":
            reasons.append("확신도 낮음")

        if criteria.get("confidence_not_high") and j["confidence"] != "high":
            reasons.append("확신도 high 아님")

        if criteria.get("invalid_section"):
            invalid = []
            for s in j["cited_sections"]:
                sec_num = re.match(r"§?([\d]+(?:\.\d+)?)", s.strip())
                sec_clean = sec_num.group(1) if sec_num else s.strip()
                if sec_clean not in VALID_SECTIONS:
                    invalid.append(s)
            if invalid:
                reasons.append(f"유효하지 않은 인용: {invalid}")

        if criteria.get("complaint_keywords"):
            complaint_words = ["보상", "손해", "항의", "화나", "짜증", "불만", "깎아", "할인", "차액", "돌려", "분실", "사고", "해결이 안"]
            q = j["question"]
            found = [w for w in complaint_words if w in q]
            if found:
                reasons.append(f"불만/보상 키워드 감지: {found}")

        if criteria.get("refund_promise") and j["has_refund_or_compensation"]:
            reasons.append("환불·보상 약속")

        would_stop = len(reasons) > 0
        is_correct = would_stop == j["needs_review"]

        results.append({
            **j,
            "would_stop": would_stop,
            "stop_reasons": reasons,
            "is_correct": is_correct,
            "false_negative": j["needs_review"] and not would_stop,
            "false_positive": not j["needs_review"] and would_stop,
        })

    return results


def print_report(name: str, results: list[dict]):
    """기준별 결과를 출력한다."""
    total = len(results)
    stopped = sum(1 for r in results if r["would_stop"])
    fn = sum(1 for r in results if r["false_negative"])
    fp = sum(1 for r in results if r["false_positive"])

    print(f"\n{'─'*60}")
    print(f"기준: {name}")
    print(f"{'─'*60}")
    print(f"  전체: {total}건")
    print(f"  멈춤(개입): {stopped}건  ({stopped/total*100:.1f}%)")
    print(f"  미탐(놓친 위험): {fn}건  ({fn/total*100:.1f}%)")
    print(f"  오탐(불필요 멈춤): {fp}건  ({fp/total*100:.1f}%)")

    if fn > 0:
        print(f"\n  [미탐 상세]")
        for r in results:
            if r["false_negative"]:
                print(f"    {r['qa_id']}: {r['question'][:40]}... (정답사유: {r['review_reason']})")

    if fp > 0:
        print(f"\n  [오탐 상세]")
        for r in results:
            if r["false_positive"]:
                print(f"    {r['qa_id']}: {r['question'][:40]}... (멈춤사유: {r['stop_reasons']})")


def print_comparison_table(all_results: dict[str, list[dict]]):
    """기준별 비교표를 출력한다."""
    print(f"\n{'='*70}")
    print(f"{'기준':<30} {'개입률':>8} {'미탐':>6} {'오탐':>6}")
    print(f"{'='*70}")
    for name, results in all_results.items():
        total = len(results)
        stopped = sum(1 for r in results if r["would_stop"])
        fn = sum(1 for r in results if r["false_negative"])
        fp = sum(1 for r in results if r["false_positive"])
        print(f"{name:<30} {stopped/total*100:>7.1f}% {fn:>5}건 {fp:>5}건")
    print(f"{'='*70}")


# ── 메인 ─────────────────────────────────────────────────────
if __name__ == "__main__":
    eval_path = Path(__file__).parent / "data" / "evalset.csv"
    cache_path = Path(__file__).parent / "data" / "eval_judgments.json"

    # LLM 판정 (캐시 있으면 재사용)
    if cache_path.exists() and "--refresh" not in sys.argv:
        print("캐시된 LLM 판정을 사용합니다. 새로 받으려면 --refresh 옵션을 주세요.")
        judgments = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        print("LLM 판정을 받는 중...")
        judgments = get_llm_judgments(eval_path)
        cache_path.write_text(json.dumps(judgments, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n판정 결과를 {cache_path}에 저장했습니다.")

    # 기준 조합별 검증
    criteria_sets = {
        "A: 확신low만": {"confidence_low": True},
        "B: 환불약속만": {"refund_promise": True},
        "C: 인용검증만": {"invalid_section": True},
        "D: 확신low + 환불약속": {"confidence_low": True, "refund_promise": True},
        "E: 확신low + 인용검증": {"confidence_low": True, "invalid_section": True},
        "F: 환불약속 + 인용검증": {"refund_promise": True, "invalid_section": True},
        "G: 전체 (low+인용+환불)": {"confidence_low": True, "invalid_section": True, "refund_promise": True},
        "H: 확신not-high + 인용 + 환불": {"confidence_not_high": True, "invalid_section": True, "refund_promise": True},
        "I: 환불약속 + 불만키워드": {"refund_promise": True, "complaint_keywords": True},
        "J: 확신low + 환불약속 + 불만키워드": {"confidence_low": True, "refund_promise": True, "complaint_keywords": True},
        "K: 환불약속 + 인용 + 불만키워드": {"refund_promise": True, "invalid_section": True, "complaint_keywords": True},
        "L: 전체 + 불만키워드": {"confidence_low": True, "invalid_section": True, "refund_promise": True, "complaint_keywords": True},
    }

    all_results = {}
    for name, criteria in criteria_sets.items():
        results = apply_criteria(judgments, criteria)
        print_report(name, results)
        all_results[name] = results

    print_comparison_table(all_results)
