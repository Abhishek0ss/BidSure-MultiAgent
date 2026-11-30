# app.py
import time as tm


#from paddle import div
import streamlit as st
import pandas as pd
import html
import os
import re
import json

def _safe_path_component(name: str, fallback: str = "unnamed") -> str:
    cleaned = os.path.basename(str(name or "").replace("\\", "/")).strip()
    cleaned = re.sub(r"[^A-Za-z0-9._\- ]+", "_", cleaned)
    if not cleaned or cleaned in {".", ".."}:
        return fallback
    return cleaned

from agents.orchestrator import ComplianceOrchestrator
from agents.internal.monitoring import mask_pii_for_presentation
from streamlit_pdf_viewer import pdf_viewer

from database.mongodb import (
    save_tender,
    save_vendor,
    save_evaluation_result,
    get_all_results
)

# 1. Page Config
st.set_page_config(
    page_title="AI Tender Audit System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>

.stApp{
    background:#0B1220;
}

/* Sidebar */

section[data-testid="stSidebar"]{
    background:#111827;
    border-right:1px solid #1F2937;
}

/* Main */

.main-block{
    padding-top:15px;
}

/* Header */

.dashboard-header{
    background:linear-gradient(135deg,#1E3A8A,#2563EB);
    padding:28px;
    border-radius:16px;
    color:white;
    margin-bottom:25px;
    box-shadow:0 10px 35px rgba(0,0,0,.35);
}

/* Cards */

.card{

    background:linear-gradient(180deg,#1A2235,#111827);

    border:1px solid #2B3445;

    border-radius:18px;

    padding:25px;

    min-height:135px;

    transition:.3s;

    box-shadow:0 8px 18px rgba(0,0,0,.35);

}

.card:hover{

    transform:translateY(-6px);

    border:1px solid #3B82F6;

    box-shadow:0 15px 30px rgba(37,99,235,.25);

}

/* Metric */

.metric{

    font-size:34px;

    font-weight:700;

    color:#60A5FA;

    margin-bottom:10px;

}

.metric-title{

    color:#9CA3AF;

    font-size:15px;

}
            
/* Streamlit widget labels */
div[data-testid="stWidgetLabel"] label,
div[data-testid="stWidgetLabel"] p {
    color: #E5E7EB !important;
    font-size: 16px !important;
    font-weight: 600 !important;
    opacity: 1 !important;
}

/* Number input label */
div[data-testid="stNumberInput"] label {
    color: #E5E7EB !important;
}

/* File uploader label */
div[data-testid="stFileUploader"] label {
    color: #E5E7EB !important;
}
/* All markdown headings */
h1, h2, h3, h4, h5, h6 {
    color: #FFFFFF !important;
}

/* Buttons */

.stButton>button{

    width:100%;
    height:52px;

    background:#2563EB;

    color:white;

    border:none;

    border-radius:12px;

    font-weight:600;

}

.stButton>button:hover{

    background:#3B82F6;

}

/* Upload */

[data-testid="stFileUploader"]{

    background:#161B22;

    border-radius:15px;

    border:2px dashed #3B82F6;

    padding:20px;

}

/* Success */

.success{

background:#052E16;

padding:10px;

border-radius:10px;

}

/* Warning */

.warning{

background:#3B1D00;

padding:10px;

border-radius:10px;

}
.status-card{
    background:#161B22;
    border-left:5px solid #22C55E;
    padding:18px;
    border-radius:12px;
    margin:12px 0;
    color:white;
    box-shadow:0 6px 15px rgba(0,0,0,.25);
}

.info-card{
    background:#161B22;
    border-left:5px solid #3B82F6;
    padding:18px;
    border-radius:12px;
    margin:12px 0;
    color:white;
}

.warning-card{
    background:#161B22;
    border-left:5px solid #F59E0B;
    padding:18px;
    border-radius:12px;
    margin:12px 0;
    color:white;
}

.error-card{
    background:#161B22;
    border-left:5px solid #EF4444;
    padding:18px;
    border-radius:12px;
    margin:12px 0;
    color:white;
}
.doc-card{

    background:#161B22;

    border:1px solid #2D3748;

    border-radius:18px;

    padding:20px;

    margin-bottom:18px;

    transition:.3s;

    box-shadow:0 8px 18px rgba(0,0,0,.30);

}

.doc-card:hover{

    transform:translateY(-4px);

    border:1px solid #3B82F6;

}

.doc-title{

    color:white;

    font-size:19px;

    font-weight:700;

    margin-bottom:12px;

}

.doc-category{

    color:#60A5FA;

    font-size:14px;

    margin-bottom:8px;

}

.progress-bar{

    background:#1F2937;

    border-radius:8px;

    height:10px;

    overflow:hidden;

}

.progress-fill{

    background:#3B82F6;

    height:10px;

}

.doc-pages{

    color:#9CA3AF;

    font-size:13px;

    margin-top:10px;

}
.table-card{

    background:#161B22;

    border-radius:18px;

    padding:20px;

    border:1px solid #2D3748;

    margin-top:25px;

}

.table-title{

    color:white;

    font-size:24px;

    font-weight:700;

    margin-bottom:18px;

}

.status-ok{

    background:#16A34A;

    color:white;

    padding:6px 12px;

    border-radius:20px;

    font-size:13px;

    font-weight:600;

}

.status-no{

    background:#DC2626;

    color:white;

    padding:6px 12px;

    border-radius:20px;

    font-size:13px;

    font-weight:600;

}

.page-pill{

    background:#2563EB;

    color:white;

    padding:4px 10px;

    border-radius:15px;

    font-size:12px;

}

</style>
 """, unsafe_allow_html=True)
st.markdown("""
    <div class="dashboard-header">

    <h1>🤖 AI Tender Audit System</h1>

    <h4>
    Intelligent Tender Requirement Extraction &
    Vendor Compliance Verification
    </h4>

    <p>
    OCR • LLM • MongoDB • AI Document Verification
    </p>

    </div>
  
""", unsafe_allow_html=True)

# Initialize persistent session state variables
if "required_documents" not in st.session_state:
    st.session_state["required_documents"] = []
if "processed_tender_name" not in st.session_state:
    st.session_state["processed_tender_name"] = None
if "tender_extraction_done" not in st.session_state:
    st.session_state["tender_extraction_done"] = False
if "last_results" not in st.session_state:
    st.session_state["last_results"] = {}
if "matrix_table_rows" not in st.session_state:
    st.session_state["matrix_table_rows"] = []
if "active_doc_keys" not in st.session_state:
    st.session_state["active_doc_keys"] = []
if "preview" not in st.session_state:
    st.session_state["preview"] = None
if "workflow_state" not in st.session_state:
    st.session_state["workflow_state"] = None

orchestrator = ComplianceOrchestrator()
st.markdown("<br>", unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)
vendor_count = len(st.session_state.get("matrix_table_rows", []))

with col1:
    st.markdown(f"""
    <div class="card">
        <div class="metric">📄 {len(st.session_state["required_documents"])}</div>
        <div class="metric-title">Required Documents</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="card">
        <div class="metric">👥 {vendor_count}</div>
        <div class="metric-title">Vendors</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="card">
        <div class="metric">🤖 AI</div>
        <div class="metric-title">Extraction Ready</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="card">
        <div class="metric">🗄 MongoDB</div>
        <div class="metric-title">Connected</div>
    </div>
    """, unsafe_allow_html=True)

# -----------------------------
# Tender Upload Section
# -----------------------------
st.markdown("## 📄 Upload Tender PDF")
tender_file = st.file_uploader("Tender PDF", type=["pdf"])

if tender_file:
    tender_folder = os.path.join("uploads", "tender")
    os.makedirs(tender_folder, exist_ok=True)
    safe_tender_name = _safe_path_component(tender_file.name, "tender.pdf")
    tender_path = os.path.join(tender_folder, safe_tender_name)

    if st.session_state["processed_tender_name"] != tender_file.name:
        st.session_state["tender_extraction_done"] = False
        st.session_state["required_documents"] = []
        st.session_state["processed_tender_name"] = tender_file.name
        st.session_state["last_results"] = {}
        st.session_state["matrix_table_rows"] = []
        st.session_state["active_doc_keys"] = []
        st.session_state["preview"] = None
        st.session_state["workflow_state"] = None

    if not st.session_state["tender_extraction_done"]:
        with open(tender_path, "wb") as f:
            f.write(tender_file.getbuffer())

        st.markdown("""
            <div class="status-card">

            <h4>✅ Tender Uploaded Successfully</h4>

            Tender document is ready for AI analysis.

            </div>
            """, unsafe_allow_html=True)

        status = st.empty()
        progress = st.progress(0)

        status.markdown("### 📖 Reading Tender PDF...")
        progress.progress(15)

        status.markdown("### 🔍 Running OCR Engine...")
        progress.progress(35)

        status.markdown("### 🤖 AI Extracting Requirements...")
        progress.progress(60)

        workflow_state = orchestrator.run_tender_pipeline(
            tender_name=tender_file.name,
            tender_path=tender_path,
        )

        status.markdown("### ✅ AI Verification Completed")
        tm.sleep(0.5)

        progress.empty()
        status.empty()

        required_documents = list(
            workflow_state.tender_requirements.get("required_documents", [])
        )
        st.session_state["workflow_state"] = workflow_state
        st.session_state["required_documents"] = required_documents
        st.session_state["tender_extraction_done"] = True

        save_tender(
            tender_name=tender_file.name,
            requirements={"required_documents": required_documents}
        )

    st.subheader("📄 Required Documents")

    wf_state = st.session_state.get("workflow_state")
    tender_reqs = (
        wf_state.tender_requirements
        if wf_state is not None and isinstance(getattr(wf_state, "tender_requirements", None), dict)
        else {}
    )
    raw_cand_by_key = {
        str(c.get("key", "")).lower(): c
        for c in tender_reqs.get("raw_candidates", [])
        if isinstance(c, dict) and c.get("key")
    }

    if st.session_state["required_documents"]:

        pill_html = ""

        cols = st.columns(3)

        for i, doc in enumerate(st.session_state["required_documents"]):

            confidence = doc.get("confidence", 0)
            try:
                safe_conf = max(0, min(100, int(float(confidence))))
            except (TypeError, ValueError):
                safe_conf = 0
            pages = ", ".join(map(str, doc.get("pages", [])))
            safe_doc_key = html.escape(str(doc.get("key", "")), quote=True)
            safe_category = html.escape(str(doc.get("category", "Other")), quote=True)
            safe_pages = html.escape(pages if pages else "-", quote=True)

            raw_cand = raw_cand_by_key.get(str(doc.get("key", "")).lower())
            explain_html = ""
            if isinstance(raw_cand, dict):
                cand_status = str(raw_cand.get("status") or "Verified")
                llm_ver = raw_cand.get("llm_verified")
                if cand_status == "Requires Manual Review":
                    t_method = "Human review required"
                    t_reason = "Pass-2 LLM verification was indeterminate or failed; manual review required."
                    badge_color = "#FBBF24"
                elif llm_ver is True:
                    t_method = "LLM-assisted"
                    t_reason = "Deterministic extraction confirmed by Pass-2 LLM verification."
                    badge_color = "#34D399"
                else:
                    t_method = "Deterministic"
                    t_reason = "Matched deterministic extraction rules above auto-accept threshold."
                    badge_color = "#34D399"
                explain_html = (
                    f"<div class='doc-pages' style='color:#D1D5DB;'>"
                    f"Status: <strong style='color:{badge_color};'>{html.escape(cand_status, quote=True)}</strong>"
                    f" | Method: <span style='color:#93C5FD;'>{html.escape(t_method, quote=True)}</span>"
                    f"<br>{html.escape(t_reason, quote=True)}"
                    f"</div>"
                )

            with cols[i % 3]:

                st.markdown(f"""
                <div class="doc-card">

                <div class="doc-title">
                📄 {safe_doc_key}
                </div>

                <div class="doc-category">
                {safe_category}
                </div>

                <div class="progress-bar">
                    <div class="progress-fill"
                        style="width:{safe_conf}%;">
                    </div>
                </div>

                <br>

                <b>{safe_conf}% Confidence</b>

                <div class="doc-pages">

                Pages: {safe_pages}

                </div>

                {explain_html}

                </div>
                """, unsafe_allow_html=True)

        st.markdown(pill_html, unsafe_allow_html=True)

    else:
        st.markdown(f"""
        <div class="warning-card">

        <h4>⚠ Warning</h4>

        No mandatory documents extracted.

        </div>
        """, unsafe_allow_html=True)

    manual_review_tender_docs = [
        m for m in tender_reqs.get("manual_review_documents", []) if isinstance(m, dict) and m.get("key")
    ]
    if manual_review_tender_docs:
        st.markdown("#### ⚠️ Tender Candidates Requiring Manual Review")
        confirmed_keys_lower = {str(k).lower() for k in tender_reqs.get("required_doc_keys", [])}
        selected_confirm_keys = []
        for idx, mr in enumerate(manual_review_tender_docs):
            mr_key = str(mr.get("key", ""))
            safe_mr_key = html.escape(mr_key, quote=True)
            safe_mr_cat = html.escape(str(mr.get("category", "Other")), quote=True)
            mr_pages = ", ".join(map(str, mr.get("pages", []))) or "-"
            try:
                safe_mr_conf = max(0, min(100, int(float(mr.get("confidence_score", 0)))))
            except (TypeError, ValueError):
                safe_mr_conf = 0
            mr_reason = str(
                mr.get("review_reason")
                or (
                    "Pass-2 LLM returned False despite mandatory/alias cues; human confirmation required."
                    if mr.get("llm_verified") is False
                    else "Pass-2 LLM verification was indeterminate or failed; manual review required."
                )
            )
            st.markdown(
                f"<div style='color:#D1D5DB; font-size:14px; margin:6px 0;'>"
                f"<strong>{safe_mr_key}</strong> ({safe_mr_cat}) — Status: <span style='color:#FBBF24;'>Requires Manual Review</span>"
                f" | Method: <span style='color:#93C5FD;'>Human review required</span>"
                f" | Confidence: {safe_mr_conf}% | Pages: {html.escape(mr_pages, quote=True)}"
                f"<br>Reason: {html.escape(mr_reason, quote=True)}"
                f"</div>",
                unsafe_allow_html=True,
            )
            if st.checkbox(
                f"Confirm '{mr_key}' as required document",
                value=(mr_key.lower() in confirmed_keys_lower),
                key=f"confirm_mr_req_{idx}_{mr_key}",
            ):
                selected_confirm_keys.append(mr_key)

        if st.button("✅ Confirm Selected Requirements", key="btn_confirm_manual_reqs"):
            raw_cands = tender_reqs.get("raw_candidates", [])
            v_res = orchestrator._validation_agent.run(
                {
                    "tender_name": tender_file.name,
                    "requirements_json": {"required_documents": raw_cands},
                    "confirmed_manual_keys": selected_confirm_keys,
                }
            )
            updated_reqs = dict(v_res.output)
            if tender_reqs.get("tender_deadline") is not None:
                updated_reqs["tender_deadline"] = tender_reqs.get("tender_deadline")
            wf_state.tender_requirements = updated_reqs
            st.session_state["required_documents"] = list(updated_reqs.get("required_documents", []))
            save_tender(
                tender_name=tender_file.name,
                requirements={"required_documents": st.session_state["required_documents"]},
            )
            st.rerun()

    rejected_tender_docs = [
        r for r in tender_reqs.get("rejected_documents", []) if isinstance(r, dict)
    ]
    if rejected_tender_docs:
        st.markdown("#### 🚫 Rejected Tender Candidates")
        for rej in rejected_tender_docs:
            safe_rej_key = html.escape(str(rej.get("key", "")), quote=True)
            rej_pages = ", ".join(map(str, rej.get("pages", []))) or "-"
            try:
                safe_rej_conf = max(0, min(100, int(float(rej.get("confidence_score", 0)))))
            except (TypeError, ValueError):
                safe_rej_conf = 0
            rej_reason = str(
                rej.get("review_reason")
                or "Candidate was deterministically established as informational, sample/format, or post-award."
            )
            st.markdown(
                f"<div style='color:#D1D5DB; font-size:14px; margin:4px 0;'>"
                f"<strong>{safe_rej_key}</strong> — Status: <span style='color:#F87171;'>Rejected</span>"
                f" | Method: <span style='color:#93C5FD;'>Deterministic</span>"
                f" | Confidence: {safe_rej_conf}% | Pages: {html.escape(rej_pages, quote=True)}"
                f" | Reason: {html.escape(rej_reason, quote=True)}"
                f"</div>",
                unsafe_allow_html=True,
            )


st.write("---")
st.subheader("👥 Vendor Document Upload")

vendors_data = []

num_vendors = st.number_input(
    "Number of Vendors to Audit",
    min_value=1,
    max_value=10,
    value=1
)

for i in range(int(num_vendors)):

    st.markdown(f"### 🏢 Vendor {i+1}")

    col1, col2 = st.columns([1,2])

    with col1:
        st.markdown(
            "<p style='color:white;font-size:16px;font-weight:600;'>🏢 Vendor Name</p>",
            unsafe_allow_html=True
        )

        v_name = st.text_input(
            "Vendor Name",
            key=f"vname_{i}",
            label_visibility="collapsed",
            placeholder="Enter vendor company name"
        ).strip()

    with col2:
        v_files = st.file_uploader(
            "Upload Vendor PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"vfiles_{i}"
        )

    if v_name and v_files:
        vendors_data.append({
            "name": v_name,
            "files": v_files
        })
    st.session_state["vendor_count"] = len(vendors_data)
# -----------------------------
# Process Vendor Evaluation Execution Loop
# -----------------------------
if st.button("🚀 Run Bulk Compliance Audit", type="primary"):
    if not tender_file:
        st.error("❌ Please upload the Tender PDF first at the top of the page.")
    elif len(vendors_data) == 0:
        st.markdown(f"""
        <div class="error-card">

        <h4>❌ Error</h4>

        Please make sure to fill out at least one Vendor Name and upload its corresponding PDFs.

        </div>
        """, unsafe_allow_html=True)
    else:
        required_documents = st.session_state.get("required_documents", [])
        workflow_state = st.session_state.get("workflow_state")

        if not required_documents:
            st.error("Tender requirements missing. Please re-upload or check your tender file extraction.")
        elif workflow_state is None or workflow_state.tender_id != tender_file.name:
            st.error("Tender workflow state missing or mismatched. Please re-upload the tender PDF.")
        else:
            try:
                orchestrator.prepare_vendor_audit(
                    tender_name=tender_file.name,
                    state=workflow_state,
                )

                for vendor in vendors_data:
                    current_name = vendor["name"]
                    current_files = vendor["files"]

                    safe_vendor_name = _safe_path_component(current_name, "vendor")
                    vendor_folder = os.path.join("uploads", "vendors", safe_vendor_name)
                    os.makedirs(vendor_folder, exist_ok=True)

                    for file in current_files:
                        safe_file_name = _safe_path_component(file.name, "document.pdf")
                        save_path = os.path.join(vendor_folder, safe_file_name)
                        with open(save_path, "wb") as f:
                            f.write(file.getbuffer())

                    save_vendor(
                        vendor_name=current_name,
                        tender_name=tender_file.name,
                        pdf_path=vendor_folder
                    )

                    with st.spinner(f"Analyzing {len(current_files)} files for {current_name}..."):
                        eval_payload = orchestrator.run_vendor_step(
                            vendor_name=current_name,
                            vendor_folder=vendor_folder,
                            state=workflow_state,
                        )

                    result = eval_payload["document_results"]

                    # Debug
                    print(f"\n===== {current_name} =====")
                    print("Result Keys:")
                    for k in result.keys():
                        print(k)

                    save_evaluation_result(
                        vendor_name=eval_payload["vendor_name"],
                        tender_name=eval_payload["tender_name"],
                        status=eval_payload["status"],
                        score=eval_payload["score"],
                        document_results=eval_payload["document_results"]
                    )

                report_output = workflow_state.agent_results["ReportingAgent"]["output"]
                st.session_state["last_results"] = report_output["compiled_results"]
                st.session_state["matrix_table_rows"] = report_output["matrix_table_rows"]
                st.session_state["active_doc_keys"] = report_output["active_doc_keys"]
                st.session_state["preview"] = report_output["initial_preview"]
                #st.balloons()
                st.success("✅ Compliance audit completed successfully.")
            except ValueError as state_err:
                st.error(str(state_err))
vendor_count = len(st.session_state["matrix_table_rows"])
doc_count = len(st.session_state["active_doc_keys"])

avg_score = 0
if vendor_count:
    scores = []
    for r in st.session_state["matrix_table_rows"]:
        score = str(r["Compliance Score"]).replace("%","")
        try:
            scores.append(float(score))
        except:
            pass

    if scores:
        avg_score = round(sum(scores)/len(scores),1)

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown(f"""
    <div class="card">
        <div class="metric-title">👥 Vendors</div>
        <div class="metric">{vendor_count}</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="card">
        <div class="metric-title">📄 Required Documents</div>
        <div class="metric">{doc_count}</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="card">
        <div class="metric-title">✅ Avg Compliance</div>
        <div class="metric">{avg_score}%</div>
    </div>
    """, unsafe_allow_html=True)
# -----------------------------
# Render AI Vendor Compliance Dashboard (AgGrid)
# -----------------------------

from st_aggrid import AgGrid, GridOptionsBuilder


if st.session_state["matrix_table_rows"]:

    st.write("---")

    st.markdown("""
    <div class="table-card">
        <div class="table-title">
        📊 AI Vendor Compliance Dashboard
        </div>
    </div>
    """, unsafe_allow_html=True)


    df = pd.DataFrame(
        st.session_state["matrix_table_rows"]
    )


    gb = GridOptionsBuilder.from_dataframe(df)
    gb.configure_selection(selection_mode="single", use_checkbox=True)


    # Default settings
    gb.configure_default_column(
        resizable=True,
        sortable=True,
        filter=True,
        wrapText=True,
        autoHeight=True,
        minWidth=180
    )


    # Document columns width
    for col in st.session_state["active_doc_keys"]:
        gb.configure_column(
            col,
            width=250,
            minWidth=250,
            wrapText=True
        )


    # Vendor column
    gb.configure_column(
        "Vendor",
        width=180,
        minWidth=180
    )


    # Score column
    gb.configure_column(
        "Compliance Score",
        width=150,
        minWidth=150
    )


    grid = AgGrid(
        df,
        gridOptions=gb.build(),
        height=550,
        fit_columns_on_grid_load=False,
        allow_unsafe_jscode=False,
        theme="streamlit"
    )

    selected = grid.get("selected_rows")

    if selected is not None and not selected.empty:
        first_row = selected.iloc[0]
        st.session_state["selected_vendor"] = first_row["Vendor"]
    
    if "selected_vendor" in st.session_state and st.session_state["selected_vendor"]:
        selected_vendor = st.session_state["selected_vendor"]

        st.success(f"Selected Vendor: {selected_vendor}")
        st.markdown("---")
        st.subheader("📂 Available Evidence")

        vendor_data = st.session_state["last_results"].get(selected_vendor, {})

        for doc, info in vendor_data.items():
            if not info.get("page"):
                continue

            safe_doc = html.escape(str(doc), quote=True)
            safe_page = html.escape(str(info['page']), quote=True)
            safe_file = html.escape(str(info.get('file') or '-'), quote=True)
            doc_status_raw = str(info.get("status") or "").strip()
            doc_status = doc_status_raw.lower()
            default_method = (
                "Human review required"
                if doc_status in ("unreadable", "requires manual review", "requires_review", "manual_review")
                else "Deterministic"
            )
            decision_method = str(info.get("decision_method") or default_method)
            reason_text = mask_pii_for_presentation(str(info.get("reason") or "").strip())
            conf_val = info.get("confidence_percentage")
            manual_flag = bool(
                info.get("manual_review_required")
                or doc_status in ("unreadable", "requires manual review", "requires_review", "manual_review")
            )

            meta_parts = [
                f"Page <strong style='color:#FFFFFF;'>{safe_page}</strong>",
                f"File: <span style='color:#E5E7EB;'>{safe_file}</span>",
                f"Method: <span style='color:#93C5FD;'>{html.escape(decision_method, quote=True)}</span>",
            ]
            if conf_val is not None:
                try:
                    safe_doc_conf = max(0, min(100, int(float(conf_val))))
                    meta_parts.append(f"Confidence: <span style='color:#E5E7EB;'>{safe_doc_conf}%</span>")
                except (TypeError, ValueError):
                    pass
            if manual_flag:
                meta_parts.append("<span style='color:#FBBF24; font-weight:600;'>Manual Review Required</span>")

            reason_html = (
                f"<div style='color:#D1D5DB; font-size:13px; margin-top:4px;'>Reason: {html.escape(reason_text, quote=True)}</div>"
                if reason_text
                else ""
            )

            c1, c2, c3 = st.columns([5, 1, 1])
            with c1:
                st.markdown(f"""
                    <div style="color: #FFFFFF; font-size: 16px; margin-bottom: 4px;">
                        📄 <strong style="color: #60A5FA;">{safe_doc}</strong>
                    </div>
                    <div style="color: #9CA3AF; font-size: 14px;">
                        {" &nbsp;|&nbsp; ".join(meta_parts)}
                    </div>
                    {reason_html}
                    """, unsafe_allow_html=True)
            with c2:
                if doc_status in ("present", "verified"):
                    st.success("Found")
                elif doc_status == "unreadable":
                    st.warning("Unreadable")
                elif doc_status in ("requires manual review", "requires_review", "manual_review"):
                    st.warning("Requires Manual Review")
                else:
                    st.error("Missing")
            with c3:
                if st.button("🔍 Open", key=f"btn_open_{selected_vendor}_{doc}"):
                    st.session_state["preview"] = {
                        "vendor": selected_vendor,
                        "doc": doc,
                        "file": info["file"],
                        "page": info["page"]
                    }
                    st.rerun()

        missing_docs = [
            (doc, info)
            for doc, info in vendor_data.items()
            if isinstance(info, dict) and not info.get("page")
        ]
        if missing_docs:
            st.markdown("#### 📋 Missing / Unmatched Document Explanations")
            for doc, info in missing_docs:
                safe_doc = html.escape(str(doc), quote=True)
                status_label = str(info.get("status") or "Missing")
                method_label = str(info.get("decision_method") or "Deterministic")
                reason_label = mask_pii_for_presentation(str(info.get("reason") or "No matching evidence found in uploaded vendor PDFs."))
                st.markdown(
                    f"<div style='color:#D1D5DB; font-size:14px; margin:4px 0;'>"
                    f"<strong>{safe_doc}</strong> — Status: <span style='color:#F87171;'>{html.escape(status_label, quote=True)}</span>"
                    f" | Method: <span style='color:#93C5FD;'>{html.escape(method_label, quote=True)}</span>"
                    f" | Reason: {html.escape(reason_label, quote=True)}"
                    f"</div>",
                    unsafe_allow_html=True,
                )

# -----------------------------
# Dynamic Session State File Inspector Viewport
# -----------------------------
if st.session_state.get("preview") is not None:
    preview = st.session_state["preview"]
    target_vendor = preview["vendor"]
    target_doc = preview["doc"]
    target_file = preview["file"]
    target_page = int(preview["page"])  # Ensure integer type
    
    st.write("---")
    st.subheader(f"🔍 Document Target Evidence Viewport: {target_doc}")
    
    resolved_pdf_path = os.path.join(
        "uploads",
        "vendors",
        _safe_path_component(target_vendor, "vendor"),
        _safe_path_component(target_file, "document.pdf"),
    )
    
    col1, col2 = st.columns([1, 3])
    with col1:
        safe_target_vendor = html.escape(str(target_vendor), quote=True)
        safe_target_file = html.escape(str(target_file), quote=True)
        # FIX: Explicit white and bright blue styling for column 1 metrics
        st.markdown(f"""
        <div style="margin-bottom: 15px;">
            <div style="color: #9CA3AF; font-size: 14px; font-weight: 500;">Selected Vendor</div>
            <div style="color: #FFFFFF; font-size: 24px; font-weight: 700; margin-top: 2px;">{safe_target_vendor}</div>
        </div>
        <div style="margin-bottom: 15px;">
            <div style="color: #9CA3AF; font-size: 14px; font-weight: 500;">Target Document Source</div>
            <div style="color: #60A5FA; font-size: 16px; font-weight: 600; word-break: break-all; margin-top: 2px;">{safe_target_file}</div>
        </div>
        <div style="margin-bottom: 20px;">
            <div style="color: #9CA3AF; font-size: 14px; font-weight: 500;">Verified Target Page</div>
            <div style="color: #FFFFFF; font-size: 20px; font-weight: 700; margin-top: 2px;">Page {target_page}</div>
        </div>
        """, unsafe_allow_html=True)
        
        info = st.session_state["last_results"][target_vendor][target_doc]
        info_status = str(info.get("status") or "Unknown")
        info_method = str(info.get("decision_method") or ("Human review required" if info_status.lower() == "unreadable" else "Deterministic"))
        info_reason = mask_pii_for_presentation(str(info.get("reason") or "").strip())
        info_conf = info.get("confidence_percentage")
        conf_line = f"\n\n**Confidence:** {int(float(info_conf))}%" if isinstance(info_conf, (int, float)) else ""
        reason_line = f"\n\n**Reason:** {info_reason}" if info_reason else ""
        st.info(f"**Status:** {info_status} | **Method:** {info_method}{conf_line}{reason_line}")
        snippet = mask_pii_for_presentation(info.get("snippet") or info.get("evidence"))
        if snippet:
            st.warning(f"📌 **Target Evidence on Page {target_page}:**\n\n\"{snippet}\"")
        
        if st.button("❌ Close Preview", key="btn_close_preview"):
            st.session_state["preview"] = None
            st.rerun()

    with col2:
        if os.path.exists(resolved_pdf_path):
            with open(resolved_pdf_path, "rb") as pdf_file:
                pdf_bytes = pdf_file.read()

            st.download_button(
                label=f"⬇️ Download {target_file}",
                data=pdf_bytes,
                file_name=target_file,
                mime="application/pdf"
            )

            # FIX: High visibility info banner text
            st.markdown(f"""
            <div style="background: #1E293B; border-left: 4px solid #3B82F6; padding: 12px; border-radius: 6px; margin-bottom: 15px; color: #60A5FA;">
                📜 Full PDF loaded. Highlighting evidence page: <strong>Page {target_page}</strong>
            </div>
            """, unsafe_allow_html=True)

            # -----------------------------
            # Target Page Highlight Box
            # -----------------------------
            # FIX: Switched from <h4> to <span> with inline text color to bypass the global white !important rule
            st.markdown(
                f"""
                <div style="
                    border: 2px solid #22c55e;
                    border-radius: 12px;
                    padding: 14px;
                    margin-bottom: 15px;
                    background: #f0fdf4;
                ">
                <span style="color: #166534 !important; font-weight: 700; font-size: 18px; display: block;">
                🎯 Evidence Located - Page {target_page}
                </span>
                </div>
                """,
                unsafe_allow_html=True
            )

            # -----------------------------
            # Full PDF Viewer (Target Page Level Highlight Only)
            # -----------------------------
            # Injecting CSS to target ONLY the active page div inside the viewer
            st.markdown(f"""
                <style>
                /* Remove any previous block level borders if they persist */
                div[data-testid="stVerticalBlock"] > div:has(embed[type="application/pdf"]),
                div[data-testid="stVerticalBlock"] > div:has(iframe) {{
                    border: none !important;
                    box-shadow: none !important;
                    padding: 0 !important;
                }}
                
                /* Target only the specific active canvas page node */
                div.pdf-viewer-container div.pdf-page-container:nth-child({target_page}),
                div[id^="pdf-viewer"] canvas:nth-of-type({target_page}),
                .pdf-viewer-page:nth-of-type({target_page}) {{
                    border: 4px solid #22c55e !important;
                    border-radius: 8px !important;
                    box-shadow: 0 0 20px rgba(34, 197, 94, 0.4) !important;
                    position: relative !important;
                }}

                /* Render a page counter badge inside the viewport stream */
                .pdf-page-indicator-badge {{
                    background: #22c55e;
                    color: #FFFFFF;
                    font-weight: 700;
                    font-size: 13px;
                    padding: 4px 12px;
                    border-radius: 20px;
                    margin-bottom: 8px;
                    display: inline-block;
                }}
                </style>
                
                <div class="pdf-page-indicator-badge">🖥️ Displaying Document Focus: Page {target_page}</div>
            """, unsafe_allow_html=True)

            pdf_viewer(
                input=pdf_bytes,
                width="100%",
                height=700,
                scroll_to_page=target_page,
                scroll_behavior="smooth"
            )
        else:
            st.error(f"Could not locate PDF: {resolved_pdf_path}")