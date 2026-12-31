"""
고객 응대 HITL 에이전트 — Streamlit 데모 화면

기능:
  1. 새 문의 입력 → LLM 판정 → 자동 처리 또는 승인 대기
  2. 승인 대기 목록
  3. 상세 화면: 문의, 답변, 인용 조항, 멈춤 이유, 응답 버튼
  4. 처리 완료 목록
"""

import streamlit as st
import sqlite3
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")

from agent import run_inquiry, resume_inquiry, AgentState, DB_PATH
from langgraph.checkpoint.sqlite import SqliteSaver

st.set_page_config(page_title="모두몰 HITL 에이전트", page_icon="🛒", layout="wide")


@st.cache_resource
def get_graph():
    """SQLite 체크포인터와 그래프를 한 번만 만들어 세션 간 공유한다."""
    import sqlite3
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    from agent import AgentState, answer_node, gate_node, route_after_gate, review_node, route_after_review, send_node, send_reject_node, increment_rejudge
    from langgraph.graph import END, StateGraph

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
    builder.add_conditional_edges("review", route_after_review, {"send": "send", "send_reject": "send_reject", "answer": "increment_rejudge"})
    builder.add_edge("increment_rejudge", "answer")
    builder.add_edge("send", END)
    builder.add_edge("send_reject", END)
    return builder.compile(checkpointer=checkpointer)


graph = get_graph()


# ── 세션 상태 초기화 ─────────────────────────────────────────
if "processed" not in st.session_state:
    st.session_state.processed = []
if "inquiry_counter" not in st.session_state:
    st.session_state.inquiry_counter = 0
if "pending_threads" not in st.session_state:
    st.session_state.pending_threads = {}  # {thread_id: {qa_id, question, ...}}


# ── 사이드바: 새 문의 입력 ───────────────────────────────────
st.sidebar.header("📝 새 문의 입력")
new_question = st.sidebar.text_area("고객 문의를 입력하세요", height=100, placeholder="예: 환불이 아직 안 됐어요...")
if st.sidebar.button("문의 접수", type="primary", use_container_width=True):
    if new_question.strip():
        st.session_state.inquiry_counter += 1
        qa_id = f"Q{st.session_state.inquiry_counter:04d}"
        with st.spinner(f"[{qa_id}] LLM 판정 중..."):
            result = run_inquiry(graph, qa_id, new_question.strip())
        if result.get("sent"):
            st.session_state.processed.append({
                "qa_id": qa_id,
                "question": new_question.strip(),
                "final_answer": result["final_answer"],
                "status": "자동 처리",
            })
            st.sidebar.success(f"[{qa_id}] 자동 처리 완료")
        else:
            st.session_state.pending_threads[qa_id] = {
                "thread_id": qa_id,
                "qa_id": qa_id,
                "question": new_question.strip(),
                "llm_output": result.get("llm_output", {}),
                "gate_reasons": result.get("gate_reasons", []),
                "rejudge_count": result.get("rejudge_count", 0),
            }
            st.sidebar.warning(f"[{qa_id}] 승인 대기에 추가됨")
        st.rerun()
    else:
        st.sidebar.error("문의 내용을 입력하세요")


# ── 대기 건 목록 가져오기 ────────────────────────────────────
def get_pending():
    return list(st.session_state.pending_threads.values())


# ── 메인 영역 ────────────────────────────────────────────────
st.title("🛒 모두몰 고객 응대 HITL 에이전트")

tab1, tab2 = st.tabs(["⏳ 승인 대기", "✅ 처리 완료"])

# ── 탭 1: 승인 대기 ─────────────────────────────────────────
with tab1:
    pending = get_pending()

    if not pending:
        st.info("승인 대기 중인 문의가 없습니다.")
    else:
        st.metric("대기 건수", f"{len(pending)}건")

        for i, item in enumerate(pending):
            output = item["llm_output"]
            with st.expander(
                f"🔴 [{item['qa_id']}] {item['question'][:50]}{'...' if len(item['question']) > 50 else ''}",
                expanded=(i == 0),
            ):
                col1, col2 = st.columns([2, 1])

                with col1:
                    st.subheader("고객 문의")
                    st.write(item["question"])

                    st.subheader("AI 답변 (초안)")
                    st.info(output.get("answer_text", ""))

                    st.subheader("통과시키면 일어나는 일")
                    st.warning("위 AI 답변이 고객에게 그대로 전송됩니다.")

                with col2:
                    st.subheader("판단 근거")
                    st.write(f"**분류:** {output.get('category', '')}")
                    st.write(f"**확신도:** {output.get('confidence', '')}")
                    st.write(f"**인용 조항:** {', '.join(output.get('cited_sections', []))}")
                    st.write(f"**환불/보상 약속:** {'예' if output.get('has_refund_or_compensation') else '아니오'}")
                    st.write(f"**AI 추론:** {output.get('reasoning', '')}")

                    st.subheader("🚫 멈춤 이유")
                    for reason in item["gate_reasons"]:
                        st.error(reason)

                    if item["rejudge_count"] > 0:
                        st.write(f"**다시 판정 횟수:** {item['rejudge_count']}/2")

                st.divider()
                st.subheader("담당자 응답")

                key_prefix = f"{item['thread_id']}_{i}"

                col_a, col_b, col_c, col_d = st.columns(4)

                with col_a:
                    if st.button("✅ 승인", key=f"approve_{key_prefix}", use_container_width=True):
                        result = resume_inquiry(graph, item["thread_id"], "approve")
                        st.session_state.processed.append({
                            "qa_id": item["qa_id"],
                            "question": item["question"],
                            "final_answer": result.get("final_answer", ""),
                            "status": "승인",
                        })
                        st.session_state.pending_threads.pop(item["qa_id"], None)
                        st.rerun()

                with col_b:
                    if st.button("❌ 반려", key=f"reject_{key_prefix}", use_container_width=True):
                        result = resume_inquiry(graph, item["thread_id"], "reject")
                        st.session_state.processed.append({
                            "qa_id": item["qa_id"],
                            "question": item["question"],
                            "final_answer": result.get("final_answer", ""),
                            "status": "반려",
                        })
                        st.session_state.pending_threads.pop(item["qa_id"], None)
                        st.rerun()

                edit_note = st.text_area(
                    "수정 답변 또는 다시 판정 지시",
                    key=f"note_{key_prefix}",
                    height=80,
                    placeholder="수정할 답변을 입력하거나, 다시 판정 시 지시사항을 입력하세요",
                )

                col_e, col_f = st.columns(2)

                with col_e:
                    if st.button("✏️ 수정 후 승인", key=f"edit_{key_prefix}", use_container_width=True):
                        if edit_note.strip():
                            result = resume_inquiry(graph, item["thread_id"], "edit", edit_note.strip())
                            st.session_state.processed.append({
                                "qa_id": item["qa_id"],
                                "question": item["question"],
                                "final_answer": result.get("final_answer", ""),
                                "status": "수정 후 승인",
                            })
                            st.session_state.pending_threads.pop(item["qa_id"], None)
                            st.rerun()
                        else:
                            st.error("수정할 답변을 입력하세요")

                with col_f:
                    rejudge_disabled = item["rejudge_count"] >= 2
                    if st.button(
                        "🔄 다시 판정" + (" (상한 초과)" if rejudge_disabled else ""),
                        key=f"rejudge_{key_prefix}",
                        use_container_width=True,
                        disabled=rejudge_disabled,
                    ):
                        if edit_note.strip():
                            with st.spinner("다시 판정 중..."):
                                result = resume_inquiry(graph, item["thread_id"], "rejudge", edit_note.strip())
                            if result.get("sent") is False and result.get("final_answer", "").startswith("[반려]"):
                                st.session_state.processed.append({
                                    "qa_id": item["qa_id"],
                                    "question": item["question"],
                                    "final_answer": result.get("final_answer", ""),
                                    "status": "다시판정 상한 초과 → 반려",
                                })
                                st.session_state.pending_threads.pop(item["qa_id"], None)
                            elif result.get("sent") is False:
                                st.session_state.pending_threads[item["qa_id"]] = {
                                    "thread_id": item["thread_id"],
                                    "qa_id": item["qa_id"],
                                    "question": item["question"],
                                    "llm_output": result.get("llm_output", {}),
                                    "gate_reasons": result.get("gate_reasons", []),
                                    "rejudge_count": result.get("rejudge_count", 0),
                                }
                            st.rerun()
                        else:
                            st.error("다시 판정 지시사항을 입력하세요")

# ── 탭 2: 처리 완료 ─────────────────────────────────────────
with tab2:
    if not st.session_state.processed:
        st.info("처리 완료된 문의가 없습니다.")
    else:
        st.metric("처리 완료", f"{len(st.session_state.processed)}건")

        for item in reversed(st.session_state.processed):
            status_icon = {"자동 처리": "🤖", "승인": "✅", "반려": "❌", "수정 후 승인": "✏️"}.get(item["status"], "📋")
            with st.expander(f"{status_icon} [{item['qa_id']}] {item['question'][:50]}"):
                st.write(f"**상태:** {item['status']}")
                st.write(f"**최종 답변:** {item['final_answer']}")
