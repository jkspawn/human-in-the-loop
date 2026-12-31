"""
고객 응대 에이전트 — Human-in-the-Loop (HITL)

노드 구성:
  answer   → LLM이 문의 + 매뉴얼을 읽고 답변·인용 조항·확신 여부를 구조화 출력으로 반환
  gate     → 멈춤 기준을 코드로 계산해 자동 통과 / 사람 확인 분기
  review   → interrupt()로 멈추고 담당자에게 판단 자료를 보여줌 (LLM 호출 없음)
  send     → 답변을 고객에게 전송 (시뮬레이션)
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Annotated, Literal

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")

from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

# ── 매뉴얼 로드 ──────────────────────────────────────────────
POLICY_PATH = Path(__file__).parent / "data" / "policy_modumall.md"
POLICY_TEXT = POLICY_PATH.read_text(encoding="utf-8")

# 매뉴얼에 실제로 존재하는 섹션 번호 목록 (인용 검증용)
VALID_SECTIONS = set()
for line in POLICY_TEXT.splitlines():
    m = re.match(r"^#{1,3}\s+([\d]+(?:\.\d+)?)\b", line)
    if m:
        VALID_SECTIONS.add(m.group(1))
    m2 = re.match(r"^#{1,3}\s+§([\d]+(?:\.\d+)?)\b", line)
    if m2:
        VALID_SECTIONS.add(m2.group(1))
# 부록도 포함
for line in POLICY_TEXT.splitlines():
    m = re.match(r"^#{1,3}\s+(부록\s*[A-Z])", line)
    if m:
        VALID_SECTIONS.add(m.group(1).replace(" ", ""))

# ── 구조화 출력 스키마 ────────────────────────────────────────
class AnswerOutput(BaseModel):
    category: str = Field(description="문의 유형: 주문구매, 상품문의, 배송, 교환반품환불, 범위밖 중 하나")
    answer_text: str = Field(description="고객에게 보낼 답변 (1~3문장)")
    cited_sections: list[str] = Field(description="답변 근거가 되는 매뉴얼 섹션 번호 목록 (예: ['5.1', '6.4'])")
    confidence: Literal["high", "medium", "low"] = Field(description="답변 확신도")
    has_refund_or_compensation: bool = Field(description="답변에 환불·보상·할인 약속이 포함되어 있으면 True")
    reasoning: str = Field(description="이 답변을 선택한 이유 (내부용, 고객에게 보이지 않음)")


# ── State ─────────────────────────────────────────────────────
class AgentState(TypedDict):
    qa_id: str
    question: str
    llm_output: dict | None
    gate_result: str           # "auto" | "review"
    gate_reasons: list[str]
    reviewer_response: str     # "approve" | "reject" | "edit" | "rejudge"
    reviewer_note: str
    rejudge_count: int
    sent: bool
    final_answer: str


# ── 노드 함수 ────────────────────────────────────────────────
def answer_node(state: AgentState) -> dict:
    """LLM이 문의를 읽고 답변을 생성한다."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    structured_llm = llm.with_structured_output(AnswerOutput)

    rejudge_instruction = ""
    if state.get("rejudge_count", 0) > 0 and state.get("reviewer_note"):
        rejudge_instruction = f"\n\n[담당자 지시] 이전 답변이 반려되었습니다. 아래 지시에 따라 다시 답변하세요:\n{state['reviewer_note']}"

    prompt = f"""당신은 모두몰 고객상담 에이전트입니다. 아래 매뉴얼을 참고해 고객 문의에 답변하세요.

## 매뉴얼
{POLICY_TEXT}

## 고객 문의
{state['question']}
{rejudge_instruction}

## 지시사항
1. 매뉴얼에 근거한 답변을 1~3문장으로 작성하세요.
2. 답변 근거가 되는 매뉴얼 섹션 번호를 정확히 인용하세요 (예: "5.1", "6.4").
3. 확신도를 판단하세요: 매뉴얼에 명확한 근거가 있으면 high, 애매하면 medium, 근거를 찾기 어려우면 low.
4. 답변에 환불·보상·할인을 약속하는 내용이 있는지 판단하세요.
5. 존댓말로 간결하게 답하세요."""

    result = structured_llm.invoke(prompt)
    return {"llm_output": result.model_dump()}


def gate_node(state: AgentState) -> dict:
    """멈춤 기준을 코드로 계산한다."""
    output = state["llm_output"]
    reasons = []

    # 기준 1: 확신도가 low
    if output["confidence"] == "low":
        reasons.append("확신도 낮음 (low)")

    # 기준 2: 인용한 조항이 매뉴얼에 실제로 없음
    invalid_sections = []
    for sec in output["cited_sections"]:
        sec_num = re.match(r"§?([\d]+(?:\.\d+)?)", sec.strip())
        sec_clean = sec_num.group(1) if sec_num else sec.strip()
        if sec_clean not in VALID_SECTIONS:
            invalid_sections.append(sec)
    if invalid_sections:
        reasons.append(f"인용 조항이 매뉴얼에 없음: {invalid_sections}")

    # 기준 3: 환불·보상 약속 포함
    if output["has_refund_or_compensation"]:
        reasons.append("환불·보상·할인 약속 포함")

    # 기준 4: 고객 문의에 불만/보상 키워드 (입력값 기반, LLM 무관)
    complaint_words = ["보상", "손해", "항의", "화나", "짜증", "불만", "깎아", "할인", "차액", "돌려", "분실", "사고", "해결이 안"]
    found_keywords = [w for w in complaint_words if w in state["question"]]
    if found_keywords:
        reasons.append(f"불만/보상 키워드 감지: {found_keywords}")

    gate_result = "review" if reasons else "auto"
    return {"gate_result": gate_result, "gate_reasons": reasons}


def route_after_gate(state: AgentState) -> str:
    return state["gate_result"]


def review_node(state: AgentState) -> dict:
    """interrupt로 멈추고 담당자에게 판단 자료를 보여준다. LLM 호출 없음."""
    output = state["llm_output"]

    review_payload = {
        "qa_id": state["qa_id"],
        "question": state["question"],
        "answer_text": output["answer_text"],
        "category": output["category"],
        "cited_sections": output["cited_sections"],
        "confidence": output["confidence"],
        "has_refund_or_compensation": output["has_refund_or_compensation"],
        "reasoning": output["reasoning"],
        "gate_reasons": state["gate_reasons"],
        "rejudge_count": state.get("rejudge_count", 0),
    }

    reviewer = interrupt(review_payload)

    response = reviewer.get("response", "reject")
    note = reviewer.get("note", "")

    return {
        "reviewer_response": response,
        "reviewer_note": note,
    }


def route_after_review(state: AgentState) -> str:
    resp = state["reviewer_response"]
    if resp == "approve":
        return "send"
    elif resp == "edit":
        return "send"
    elif resp == "rejudge":
        if state.get("rejudge_count", 0) >= 2:
            return "send_reject"
        return "answer"
    else:  # reject
        return "send_reject"


def send_node(state: AgentState) -> dict:
    """답변을 고객에게 전송한다 (시뮬레이션)."""
    output = state["llm_output"]
    if state.get("reviewer_response") == "edit" and state.get("reviewer_note"):
        final = state["reviewer_note"]
    else:
        final = output["answer_text"]
    return {"sent": True, "final_answer": final}


def send_reject_node(state: AgentState) -> dict:
    """반려 처리: 답변을 보내지 않고 종료한다."""
    rejudge_count = state.get("rejudge_count", 0)
    if rejudge_count >= 2:
        reason = f"다시 판정 {rejudge_count}회 초과로 자동 반려"
    else:
        reason = "담당자 반려"
    return {"sent": False, "final_answer": f"[반려] {reason}"}


def increment_rejudge(state: AgentState) -> dict:
    """다시 판정 횟수를 증가시키는 중간 노드."""
    return {"rejudge_count": state.get("rejudge_count", 0) + 1}


# ── 그래프 구성 ───────────────────────────────────────────────
def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("answer", answer_node)
    builder.add_node("gate", gate_node)
    builder.add_node("review", review_node)
    builder.add_node("send", send_node)
    builder.add_node("send_reject", send_reject_node)
    builder.add_node("increment_rejudge", increment_rejudge)

    builder.set_entry_point("answer")
    builder.add_edge("answer", "gate")
    builder.add_conditional_edges("gate", route_after_gate, {"auto": "send", "review": "review"})
    builder.add_conditional_edges(
        "review",
        route_after_review,
        {"send": "send", "send_reject": "send_reject", "answer": "increment_rejudge"},
    )
    builder.add_edge("increment_rejudge", "answer")
    builder.add_edge("send", END)
    builder.add_edge("send_reject", END)

    return builder.compile(checkpointer=get_checkpointer())


# ── 체크포인터 ────────────────────────────────────────────────
DB_PATH = Path(__file__).parent / "checkpoints.sqlite"

_checkpointer = None

def get_checkpointer():
    global _checkpointer
    if _checkpointer is None:
        import sqlite3
        conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        _checkpointer = SqliteSaver(conn)
    return _checkpointer


# ── 유틸리티 ──────────────────────────────────────────────────
def run_inquiry(graph, qa_id: str, question: str) -> dict:
    """문의 한 건을 실행하고 결과를 반환한다."""
    config = {"configurable": {"thread_id": qa_id}}
    initial_state = {
        "qa_id": qa_id,
        "question": question,
        "llm_output": None,
        "gate_result": "",
        "gate_reasons": [],
        "reviewer_response": "",
        "reviewer_note": "",
        "rejudge_count": 0,
        "sent": False,
        "final_answer": "",
    }

    result = None
    for event in graph.stream(initial_state, config, stream_mode="values"):
        result = event

    return result


def resume_inquiry(graph, qa_id: str, response: str, note: str = "") -> dict:
    """멈춘 건을 담당자의 답으로 이어간다."""
    config = {"configurable": {"thread_id": qa_id}}
    reviewer_input = {"response": response, "note": note}

    result = None
    for event in graph.stream(Command(resume=reviewer_input), config, stream_mode="values"):
        result = event

    return result


def get_pending_reviews(graph) -> list[dict]:
    """승인 대기 중인 건 목록을 반환한다."""
    checkpointer = graph.checkpointer
    pending = []

    try:
        configs = list(checkpointer.list(None))
    except Exception:
        configs = []

    seen_threads = set()
    for checkpoint_tuple in configs:
        thread_id = checkpoint_tuple.config["configurable"]["thread_id"]
        if thread_id in seen_threads:
            continue
        seen_threads.add(thread_id)

        state = graph.get_state(checkpoint_tuple.config)
        if state.next and "review" in state.next:
            values = state.values
            pending.append({
                "qa_id": values.get("qa_id", thread_id),
                "question": values.get("question", ""),
                "llm_output": values.get("llm_output", {}),
                "gate_reasons": values.get("gate_reasons", []),
                "rejudge_count": values.get("rejudge_count", 0),
                "thread_id": thread_id,
            })

    return pending


# ── 메인 (테스트용) ───────────────────────────────────────────
if __name__ == "__main__":
    graph = build_graph()

    test_cases = [
        ("T001", "배송비가 얼마인가요?"),
        ("T002", "환불을 받고 싶은데 언제 처리되나요? 빨리 환불해 주세요."),
        ("T003", "이 목걸이에 달린 펜던트만 따로 살 수 있나요?"),
    ]

    for qa_id, question in test_cases:
        print(f"\n{'='*60}")
        print(f"[{qa_id}] {question}")
        result = run_inquiry(graph, qa_id, question)

        if result.get("sent"):
            print(f"  → 자동 처리 완료: {result['final_answer'][:80]}")
        else:
            print(f"  → 사람 확인 대기")
            print(f"    멈춤 이유: {result.get('gate_reasons', [])}")
            print(f"    LLM 답변: {result.get('llm_output', {}).get('answer_text', '')[:80]}")

    # 대기 건 승인 테스트
    pending = get_pending_reviews(graph)
    print(f"\n승인 대기: {len(pending)}건")
    for p in pending:
        print(f"  [{p['qa_id']}] 승인 처리 중...")
        result = resume_inquiry(graph, p["thread_id"], "approve")
        print(f"  → 처리 완료: sent={result.get('sent')}")
