"""Northbridge Bank - Credit Risk Query Engine (Streamlit app)."""

import hmac
import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import sqlparse
import streamlit as st
from langchain_openai import ChatOpenAI

st.set_page_config(page_title="Credit Risk Query Engine", page_icon="🏦", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "credit_risk_portfolio.db"
TEST_CSV_PATH = BASE_DIR / "test_queries.csv"
CONFIG_PATH = BASE_DIR / "config.json"
AUDIT_PATH = BASE_DIR / "audit_log.jsonl"


# ---------------------------------------------------------------------------
# Database schema (provided to the LLM)
# ---------------------------------------------------------------------------
database_schema = """
sector_master:
  sector_code (TEXT, PK): internal sector identifier (e.g., SEC_RE, SEC_INFRA)
  sector_name (TEXT): human-readable sector name (e.g., Real Estate, Infrastructure)
  naics_code (TEXT): NAICS industry classification code
  naics_description (TEXT): NAICS code description
  is_sensitive_sector (INTEGER): 1 if sensitive sector, 0 otherwise

loan_master:
  loan_account_number (TEXT, PK): unique loan identifier
  borrower_id (TEXT): borrower identifier (joins to borrower_rating.borrower_id)
  borrower_name (TEXT): registered legal name of the borrower
  borrower_type (TEXT): entity type (C-Corporation, S-Corporation, LLC, LP, Partnership, Sole Proprietorship)
  group_name (TEXT): business group affiliation, NULL if standalone
  state (TEXT): state of registered office
  product_type (TEXT): Term Loan, Working Capital, Cash Credit, Overdraft, Bill Discounting, Letter of Credit
  loan_category (TEXT): Corporate, Mid-Corporate, SME
  sector_code (TEXT, FK): joins to sector_master.sector_code
  sanctioned_amount (REAL): original approved loan amount in USD
  disbursed_amount (REAL): total amount disbursed in USD
  outstanding_principal (REAL): current principal outstanding in USD
  outstanding_interest (REAL): accrued interest outstanding in USD
  total_outstanding (REAL): outstanding_principal + outstanding_interest in USD
  interest_rate (REAL): current interest rate as percentage
  rate_type (TEXT): Fixed, Floating, MCLR-linked, Repo-linked
  sanction_date (DATE): date of original sanction
  maturity_date (DATE): contractual maturity date
  repayment_frequency (TEXT): Monthly, Quarterly, Bullet
  branch_code (TEXT): originating branch identifier
  branch_name (TEXT): originating branch name
  relationship_manager (TEXT): assigned relationship manager name
  is_consortium (INTEGER): 1 if consortium loan, 0 otherwise
  is_restructured (INTEGER): 1 if restructured, 0 otherwise
  restructuring_date (DATE): date of last restructuring, NULL if not restructured
  is_secured (INTEGER): 1 if secured, 0 if unsecured
  days_past_due (INTEGER): current maximum days past due for the loan
  asset_classification (TEXT): Pass, Special Mention, Substandard, Doubtful, Loss
  classification_date (DATE): date current classification was assigned

borrower_rating:
  rating_id (INTEGER, PK): auto-increment identifier
  borrower_id (TEXT, FK): joins to loan_master.borrower_id
  rating_date (DATE): date of rating assessment
  internal_rating (TEXT): bank's internal rating grade (AAA through D, 18-grade scale)
  previous_rating (TEXT): rating grade from prior assessment
  rating_direction (TEXT): Upgraded, Downgraded, Maintained
  external_rating_agency (TEXT): S&P, Moody's, Fitch, DBRS Morningstar, Kroll, or NULL
  external_rating (TEXT): external agency rating
  pd_estimate (REAL): probability of default (decimal, e.g., 0.02 for 2%)
  rating_model_version (TEXT): internal rating model version

provisioning:
  provision_id (INTEGER, PK): auto-increment identifier
  loan_account_number (TEXT, FK): joins to loan_master.loan_account_number
  reporting_date (DATE): quarter-end reporting date
  ifrs9_stage (INTEGER): IFRS 9 stage (1, 2, or 3)
  stage_rationale (TEXT): reason for stage assignment
  pd_12_month (REAL): 12-month probability of default
  pd_lifetime (REAL): lifetime probability of default
  lgd_estimate (REAL): loss given default (decimal)
  ead_amount (REAL): exposure at default in USD
  ecl_amount (REAL): expected credit loss in USD
  provision_held (REAL): provision amount held in USD
  provision_coverage_ratio (REAL): provision_held / total_outstanding * 100
  is_individually_assessed (INTEGER): 1 if individually assessed, 0 if modeled

Available reporting_date values in provisioning: 2024-12-31, 2025-03-31, 2025-06-30, 2025-09-30
Available rating_date values in borrower_rating: 2024-09-30, 2024-12-31, 2025-03-31, 2025-06-30, 2025-09-30
Latest reporting_date: 2025-09-30
Latest rating_date: 2025-09-30
NPA definition: asset_classification IN ('Substandard', 'Doubtful', 'Loss')
"""


# ---------------------------------------------------------------------------
# Verified Query Template Library
# ---------------------------------------------------------------------------
sql_1 = """SELECT
    s.sector_name,
    ROUND(SUM(l.total_outstanding) / 1000000.0, 2) AS total_outstanding_millions,
    ROUND(SUM(CASE WHEN l.asset_classification IN ('Substandard', 'Doubtful', 'Loss') THEN l.total_outstanding ELSE 0 END) / 1000000.0, 2) AS npa_outstanding_millions
FROM loan_master l
JOIN sector_master s ON l.sector_code = s.sector_code
GROUP BY s.sector_name
ORDER BY total_outstanding_millions DESC"""

sql_2 = """SELECT
    loan_category,
    ROUND(SUM(total_outstanding) / 1000000.0, 2) AS total_outstanding_millions,
    COUNT(loan_account_number) AS loan_count
FROM loan_master
GROUP BY loan_category
ORDER BY total_outstanding_millions DESC"""

sql_3 = """SELECT
    ifrs9_stage,
    COUNT(loan_account_number) AS loan_count,
    ROUND(SUM(ead_amount) / 1000000.0, 2) AS total_ead_millions,
    ROUND(SUM(ecl_amount) / 1000000.0, 2) AS total_ecl_millions
FROM provisioning
WHERE reporting_date = '2025-09-30'
GROUP BY ifrs9_stage"""

sql_4 = """SELECT
    s.sector_name,
    ROUND(AVG(p.provision_coverage_ratio), 2) AS average_provision_coverage_ratio
FROM provisioning p
JOIN loan_master l ON p.loan_account_number = l.loan_account_number
JOIN sector_master s ON l.sector_code = s.sector_code
WHERE p.reporting_date = '2025-09-30'
GROUP BY s.sector_name
ORDER BY average_provision_coverage_ratio DESC"""

sql_5 = """SELECT
    l.borrower_name,
    s.sector_name,
    ROUND(l.total_outstanding / 1000000.0, 2) AS total_outstanding_millions,
    l.asset_classification
FROM loan_master l
JOIN sector_master s ON l.sector_code = s.sector_code
ORDER BY total_outstanding_millions DESC
LIMIT 10"""

sql_6 = """SELECT
    group_name,
    COUNT(loan_account_number) AS loan_count,
    ROUND(SUM(total_outstanding) / 1000000.0, 2) AS total_outstanding_millions
FROM loan_master
WHERE group_name IS NOT NULL AND group_name != ''
GROUP BY group_name
ORDER BY total_outstanding_millions DESC
LIMIT 5"""

sql_7 = """SELECT
    l.loan_account_number,
    l.borrower_name,
    s.sector_name,
    ROUND(l.total_outstanding / 1000000.0, 2) AS total_outstanding_millions,
    l.days_past_due,
    l.asset_classification
FROM loan_master l
JOIN sector_master s ON l.sector_code = s.sector_code
WHERE l.days_past_due > 0
ORDER BY l.days_past_due DESC"""

sql_8 = """SELECT
    CASE
        WHEN days_past_due = 0 THEN '0 (Current)'
        WHEN days_past_due BETWEEN 1 AND 30 THEN '1-30'
        WHEN days_past_due BETWEEN 31 AND 60 THEN '31-60'
        WHEN days_past_due BETWEEN 61 AND 90 THEN '61-90'
        WHEN days_past_due > 90 THEN '90+'
    END AS dpd_bucket,
    COUNT(loan_account_number) AS loan_count,
    ROUND(SUM(total_outstanding) / 1000000.0, 2) AS total_outstanding_millions
FROM loan_master
GROUP BY dpd_bucket
ORDER BY
    CASE dpd_bucket
        WHEN '0 (Current)' THEN 1
        WHEN '1-30' THEN 2
        WHEN '31-60' THEN 3
        WHEN '61-90' THEN 4
        WHEN '90+' THEN 5
    END"""

sql_9 = """SELECT
    borrower_id,
    previous_rating,
    internal_rating,
    pd_estimate
FROM borrower_rating
WHERE rating_date = '2025-09-30'
  AND rating_direction = 'Downgraded'
ORDER BY pd_estimate DESC"""

sql_10 = """SELECT
    reporting_date,
    ROUND(SUM(ecl_amount) / 1000000.0, 2) AS total_ecl_millions
FROM provisioning
GROUP BY reporting_date
ORDER BY reporting_date ASC"""

verified_query_library = {
    'VQ1': {'description': 'Sector-wise total outstanding and NPA amount breakdown across all sectors', 'sql': sql_1},
    'VQ2': {'description': 'Total portfolio outstanding broken down by loan category (Corporate, Mid-Corporate, SME)', 'sql': sql_2},
    'VQ3': {'description': 'IFRS 9 stage-wise summary showing loan count, exposure at default, and expected credit loss for the latest quarter', 'sql': sql_3},
    'VQ4': {'description': 'Average provision coverage ratio by sector for the latest reporting quarter', 'sql': sql_4},
    'VQ5': {'description': 'Top 10 largest loan exposures by outstanding amount at the borrower level', 'sql': sql_5},
    'VQ6': {'description': 'Top 5 largest exposures aggregated at the business group level', 'sql': sql_6},
    'VQ7': {'description': 'All overdue loan accounts with their days past due and asset classification', 'sql': sql_7},
    'VQ8': {'description': 'Distribution of loans across days-past-due buckets showing aging profile of the portfolio', 'sql': sql_8},
    'VQ9': {'description': 'Borrowers whose internal rating was downgraded in the latest rating cycle', 'sql': sql_9},
    'VQ10': {'description': 'Expected credit loss trend across all reporting quarters showing provisioning movement over time', 'sql': sql_10},
}


# ---------------------------------------------------------------------------
# Configuration, access control and resources
# ---------------------------------------------------------------------------
def get_setting(name):
    """Looks in Streamlit secrets, then environment variables, then config.json."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:  # no secrets file present
        pass
    if os.environ.get(name):
        return os.environ[name]
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text()).get(name)
    return None


def require_password():
    """Optional access gate, active only when APP_PASSWORD is configured."""
    password = get_setting("APP_PASSWORD")
    if not password or st.session_state.get("authenticated"):
        return
    entered = st.text_input("App password", type="password")
    if entered and hmac.compare_digest(entered.encode(), str(password).encode()):
        st.session_state["authenticated"] = True
        st.rerun()
    if entered:
        st.error("Incorrect password.")
    st.stop()


@st.cache_resource
def get_llms(api_key, base_url):
    common = {"api_key": api_key, "base_url": base_url or None, "temperature": 0.0}
    # Principal LLM: intent classification, SQL generation, narrative
    principal = ChatOpenAI(model="gpt-4o-mini", **common)
    # Evaluator LLM: relevance validation
    evaluator = ChatOpenAI(model="gpt-4o", **common)
    return principal, evaluator


def get_connection():
    """Opens a new read-only connection (SQLite connections are thread-bound)."""
    return sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------
def classify_intent(user_question, query_library):
    '''Routes the question to a verified template or to fresh SQL generation.'''

    library_descriptions = '\n'.join(
        [f"{qid}: {entry['description']}" for qid, entry in query_library.items()]
    )

    classification_prompt = f"""
System Prompt: You are a routing assistant for a bank's credit risk database query engine.
Your task is to match the user's natural language question to the most appropriate pre-approved SQL template ID from the provided library.
If the question can be fully or mostly answered by running one of the verified templates (even if it is a bit broader and returns more columns/rows than requested), you must select "route": "verified" and return the corresponding query ID.
If the user's query asks for something completely different that is not covered by any existing templates, select "route": "generated" and return null for the query_id.

User Question:
{user_question}

Available Verified Queries:
{library_descriptions}

### OUTPUT
Return ONLY a valid JSON dictionary with these exact keys:
{{
  "route": "verified" or "generated",
  "query_id": "VQ1" or "VQ2" ... "VQ10" or null,
  "match_reason": "one short sentence explaining the decision"
}}
Do not include any other text, markdown blocks, or commentary.
"""

    response = llm.invoke(classification_prompt).content.strip()
    # Extract JSON from potential markdown blocks
    json_match = re.search(r'\{.*\}', response, re.DOTALL)
    if json_match:
        return json.loads(json_match.group())
    return {"route": "generated", "query_id": None, "match_reason": "Could not parse classification"}


def strip_fences(sql):
    sql = re.sub(r'^```sql\s*|\s*```$', '', sql, flags=re.IGNORECASE | re.MULTILINE).strip()
    return re.sub(r'^```\s*|\s*```$', '', sql, flags=re.MULTILINE).strip()


def generate_query(user_question, schema_context):
    '''Generates a candidate SQL query for a novel question.'''

    generation_prompt = f"""
System Prompt: You are an expert SQL assistant writing high-quality, read-only SELECT queries for an SQLite database.
Write a single, valid, syntax-correct, and fully functional SQLite query that accurately answers the user's question.
Do not write write-operations. Only select columns from the tables described in the schema.
Make sure you follow any special definitions provided in the schema context (such as NPA definition or date formats).

User Question:
{user_question}

Database Schema:
{schema_context}

Your output must be ONLY the raw SQL code. Do not wrap it in markdown formatting, code fences, or write explanations.
"""

    return strip_fences(llm.invoke(generation_prompt).content.strip())


def validate_query(user_question, candidate_sql, db_connection, query_library, query_id=None):
    '''Validates a candidate SQL query through five checks before execution.'''

    result = {
        'passed': False,
        'failed_check': None,
        'details': '',
        'relevance_confidence': None
    }

    candidate_sql = candidate_sql.strip().rstrip(';').strip()

    # Check 1: Read-only shape check
    sql_upper = candidate_sql.upper()
    forbidden_keywords = ['DROP', 'DELETE', 'UPDATE', 'INSERT', 'ALTER', 'TRUNCATE', 'REPLACE', 'ATTACH']
    if not (sql_upper.startswith('SELECT') or sql_upper.startswith('WITH')):
        result['failed_check'] = 'read_only_shape'
        result['details'] = 'Query must start with SELECT or WITH'
        return result
    for kw in forbidden_keywords:
        if re.search(r'\b' + kw + r'\b', sql_upper):
            result['failed_check'] = 'read_only_shape'
            result['details'] = f'Forbidden keyword detected: {kw}'
            return result

    # Ensure no secondary statement remains
    if ';' in candidate_sql:
        result['failed_check'] = 'read_only_shape'
        result['details'] = 'Multiple statements are not allowed'
        return result

    # Check 2: Schema conformance check
    cur = db_connection.cursor()
    real_tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    real_columns = set()
    for t in real_tables:
        for col_info in cur.execute(f"PRAGMA table_info({t})").fetchall():
            real_columns.add(col_info[1].lower())
    parsed = sqlparse.parse(candidate_sql)[0]
    tokens = [str(t).strip().lower() for t in parsed.flatten() if t.ttype is None or 'Name' in str(t.ttype)]
    referenced_identifiers = re.findall(r'\b[a-z_][a-z0-9_]*\b', candidate_sql.lower())
    sql_keywords = {'select','from','where','and','or','group','by','order','having','limit','join','on','as','case',
                    'when','then','else','end','sum','count','avg','min','max','round','desc','asc','left','right',
                    'inner','outer','distinct','null','is','not','in','like','with','union','all','between','coalesce'}
    # As in the notebook, this list is computed but does not fail the query.
    # Unknown tables and columns are rejected by the EXPLAIN check below.
    unknown = [tok for tok in referenced_identifiers
               if tok not in sql_keywords and tok not in real_columns and tok not in real_tables
               and not tok.isdigit() and tok not in ('s', 'l', 'p', 'r', 'e6')]

    # Check 3: Parse-and-plan dry run using EXPLAIN
    try:
        cur.execute(f"EXPLAIN {candidate_sql}")
        cur.fetchall()
    except sqlite3.Error as e:
        result['failed_check'] = 'parse_plan_dry_run'
        result['details'] = f'SQL failed to parse or plan: {str(e)}'
        return result

    # Check 4: LLM relevance check
    is_verified_track = query_id is not None and query_id in query_library
    track_context = (
        "This SQL is a pre-approved VERIFIED TEMPLATE. It is intentionally broad "
        "(e.g., it may return all sectors/categories/stages rather than filtering to "
        "just what the user asked). A separate response-generation step will filter and "
        "highlight the relevant rows afterward. Do NOT fail this query for lacking a "
        "WHERE clause that narrows to the user's specific sector/category/stage — judge "
        "only whether the underlying metric, tables, and aggregation logic match the "
        "question's intent."
        if is_verified_track else
        "This SQL was freshly generated for this specific question and should be "
        "appropriately scoped/filtered to answer it directly."
    )

    relevance_prompt = f"""
System Prompt: You are a strict database evaluation gatekeeper.
Determine if the provided SQL query is semantically relevant and correct for answering the user's question, given the context.

Context on SQL Track:
{track_context}

User Question:
{user_question}

Candidate SQL Query:
{candidate_sql}

### OUTPUT
Return ONLY a JSON dictionary:
{{
  "verdict": "yes" or "no",
  "confidence": 0.0 to 1.0,
  "reason": "one short sentence"
}}
Do not include any other text.
"""
    relevance_response = evaluator_llm.invoke(relevance_prompt).content.strip()
    json_match = re.search(r'\{.*\}', relevance_response, re.DOTALL)
    if json_match:
        relevance_json = json.loads(json_match.group())
        result['relevance_confidence'] = relevance_json.get('confidence', 0.0)
        if relevance_json.get('verdict') == 'no' or relevance_json.get('confidence', 0.0) < 0.6:
            result['failed_check'] = 'llm_relevance'
            result['details'] = f"Relevance check failed: {relevance_json.get('reason', 'unknown')}"
            return result

    # Check 5: Verified template integrity check (verified track only)
    if query_id and query_id in query_library:
        expected_sql = query_library[query_id]['sql'].strip().rstrip(';').strip()
        try:
            # Subquery wrapper: appending "LIMIT 0" directly is a syntax error
            # for templates that already end in LIMIT (VQ5, VQ6).
            expected_cols = [d[0] for d in cur.execute(f"SELECT * FROM ({expected_sql}) LIMIT 0").description]
            actual_cols = [d[0] for d in cur.execute(f"SELECT * FROM ({candidate_sql}) LIMIT 0").description]
            if len(expected_cols) != len(actual_cols):
                result['failed_check'] = 'template_integrity'
                result['details'] = f'Expected {len(expected_cols)} columns, got {len(actual_cols)}'
                return result
        except sqlite3.Error as e:
            result['failed_check'] = 'template_integrity'
            result['details'] = f'Template integrity check failed: {str(e)}'
            return result

    result['passed'] = True
    result['details'] = 'All validation checks passed'
    return result


def retry_generation(user_question, failed_sql, error_message, schema_context):
    '''Regenerates SQL after a validation failure.'''

    retry_prompt = f"""
System Prompt: You are a database expert resolving a failed SQL validation check.
Modify the failed SQL query so it addresses the specific validation error details, while still answering the original user question.
Ensure your final output is a single, valid, read-only SELECT query.

User Question:
{user_question}

Failed SQL:
{failed_sql}

Validation Error:
{error_message}

Database Schema:
{schema_context}

Your output must be ONLY the corrected raw SQL query. Do not wrap in markdown or write conversational explanations.
"""

    return strip_fences(llm.invoke(retry_prompt).content.strip())


def execute_query(validated_sql, db_connection):
    '''Executes a gate-passed query and runs reasonableness checks.'''

    result = {'dataframe': None, 'reasonable': True, 'warnings': []}

    df = pd.read_sql_query(validated_sql, db_connection)
    result['dataframe'] = df

    if df.empty:
        result['warnings'].append('Query returned an empty result')

    for col in df.select_dtypes(include='number').columns:
        if (df[col] < 0).any() and 'deviation' not in col.lower() and 'change' not in col.lower():
            result['warnings'].append(f'Column {col} contains negative values')
        if df[col].isnull().any():
            null_count = df[col].isnull().sum()
            if null_count > len(df) * 0.5:
                result['warnings'].append(f'Column {col} has {null_count} null values')

    if len(result['warnings']) > 2:
        result['reasonable'] = False

    return result


def generate_response(user_question, dataframe, route, query_id=None):
    '''Generates a focused narrative and escapes dollar signs.'''

    response_prompt = f"""
System Prompt: You are a financial analyst summarizing loan portfolio metrics for a bank executive.
Formulate a professional, high-fidelity business summary that answers the user's specific question using only the facts and figures present in the dataframe below.
Highlight key insights, exact values, and percentages. If the dataframe was from a broad verified template, filter or focus strictly on the specific rows or sectors requested in the user question.
Do not fabricate or extrapolate information.

User Question:
{user_question}

Query Result Data:
{dataframe.to_string()}

Narrative Summary:
"""

    narrative = llm.invoke(response_prompt).content.strip()
    return narrative.replace("$", "\\$")


# ---------------------------------------------------------------------------
# Pipeline orchestration
# ---------------------------------------------------------------------------
def run_pipeline(user_question, db_connection, query_library, schema_context, report=None):
    '''Runs the complete pipeline. `report` receives progress messages.'''

    report = report or (lambda message: None)

    log = {
        'user_question': user_question,
        'route': None,
        'query_id': None,
        'match_reason': None,
        'candidate_sql': None,
        'gate_result': None,
        'retry_used': False,
        'escalated': False,
        'executed_sql': None,
        'row_count': None,
        'confidence': None,
        'narrative': None,
        'warnings': []
    }

    # Step 1: Intent classification
    classification = classify_intent(user_question, query_library)
    log['route'] = classification['route']
    log['query_id'] = classification.get('query_id')
    log['match_reason'] = classification.get('match_reason')
    report(f"[1] Intent Classification: route={log['route']}, query_id={log['query_id']}")
    report(f"Reason: {log['match_reason']}")

    # Step 2: Query construction
    if log['route'] == 'verified' and log['query_id'] in query_library:
        candidate_sql = query_library[log['query_id']]['sql']
        report("[2] Query Construction: loaded from library")
    else:
        candidate_sql = generate_query(user_question, schema_context)
        report("[2] Query Construction: generated fresh SQL")
    log['candidate_sql'] = candidate_sql

    # Step 3: Validation gate
    gate = validate_query(user_question, candidate_sql, db_connection, query_library, log['query_id'])
    log['gate_result'] = gate
    report(f"[3] Validation Gate: passed={gate['passed']}, relevance_confidence={gate.get('relevance_confidence')}")

    # Step 4: Retry once on the generated track
    if not gate['passed'] and log['route'] == 'generated':
        report(f"Retrying: {gate['details']}")
        candidate_sql = retry_generation(user_question, candidate_sql, gate['details'], schema_context)
        log['candidate_sql'] = candidate_sql
        log['retry_used'] = True
        gate = validate_query(user_question, candidate_sql, db_connection, query_library, None)
        log['gate_result'] = gate
        report(f"Retry Validation Gate: passed={gate['passed']}, relevance_confidence={gate.get('relevance_confidence')}")

    # Step 5: Escalate if still failing
    if not gate['passed']:
        log['escalated'] = True
        log['narrative'] = f"Query could not be reliably resolved. Escalated to human analyst. Failure: {gate['details']}"
        log['confidence'] = 'ESCALATED'
        report(f"[!] Escalated to human: {gate['details']}")
        return {'log': log, 'dataframe': None, **log}

    # Step 6: Execute (same normalisation the validator applied)
    log['executed_sql'] = candidate_sql
    exec_result = execute_query(candidate_sql.strip().rstrip(';').strip(), db_connection)
    df = exec_result['dataframe']
    log['row_count'] = len(df)
    log['warnings'] = exec_result['warnings']
    report(f"[4] Execute: {len(df)} rows returned")

    # Step 7: Response generation
    log['narrative'] = generate_response(user_question, df, log['route'], log['query_id'])
    log['confidence'] = gate.get('relevance_confidence')
    report(f"[5] Response Generation: confidence={log['confidence']}")

    return {'log': log, 'dataframe': df, **log}


# ---------------------------------------------------------------------------
# Audit trail
# ---------------------------------------------------------------------------
def write_audit(log, dataframe=None):
    record = {
        'timestamp_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        **log,
        'result_data': None if dataframe is None else dataframe.to_json(orient='split'),
    }
    st.session_state.setdefault('audit', []).append(record)
    try:
        with AUDIT_PATH.open('a', encoding='utf-8') as f:
            f.write(json.dumps(record, default=str) + '\n')
    except OSError as e:
        st.warning(f"Audit record could not be saved to disk: {e}")


def answer_question(question, report=None):
    """Runs the pipeline and records the outcome, including failures."""
    conn = get_connection()
    try:
        result = run_pipeline(question, conn, verified_query_library, database_schema, report)
    except Exception as e:
        write_audit({'user_question': question, 'escalated': True, 'confidence': 'ERROR',
                     'narrative': f'Pipeline error: {type(e).__name__}: {e}'})
        raise
    finally:
        conn.close()
    write_audit(result['log'], result['dataframe'])
    return result


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def show_result(result):
    st.subheader("Response")
    st.caption(result['user_question'])

    c1, c2, c3, c4 = st.columns(4)
    confidence = result['confidence']
    c1.metric("Confidence", f"{confidence:.2f}" if isinstance(confidence, (int, float)) else (confidence or "N/A"))
    c2.metric("Route", str(result['route']).title())
    c3.metric("Query ID", result['query_id'] or "—")
    c4.metric("Rows returned", "—" if result['row_count'] is None else result['row_count'])

    if result['escalated']:
        st.error(result['narrative'])
        st.markdown(f"**Failed check:** `{result['gate_result']['failed_check']}`")
        st.markdown("**Candidate SQL (not executed)**")
        st.code(result['candidate_sql'], language="sql")
        return

    st.markdown(result['narrative'])
    for warning in result['warnings']:
        st.warning(warning)

    st.markdown("**Executed SQL**")
    st.code(result['executed_sql'], language="sql")
    st.markdown("**Result data**")
    st.dataframe(result['dataframe'], hide_index=True)
    st.download_button("Download result (CSV)", result['dataframe'].to_csv(index=False),
                       "query_result.csv", "text/csv")


def load_ground_truth():
    return pd.read_csv(TEST_CSV_PATH) if TEST_CSV_PATH.exists() else None


def ask_tab(ground_truth):
    examples = [
        'How much of our book is in real estate, and how much of that is non-performing?',
        'List every restructured loan, flag which are impaired, and show the overall impaired percentage.',
    ]
    if ground_truth is not None:
        examples = ground_truth['User Query'].tolist() + examples

    def use_example():
        if st.session_state['example']:
            st.session_state['question'] = st.session_state['example']

    st.selectbox("Example questions (test cases listed first)", [""] + examples,
                 key="example", on_change=use_example)
    question = st.text_area("Ask a question about the commercial lending portfolio", key="question")

    if st.button("Run query", type="primary"):
        st.session_state.pop('last_result', None)
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            try:
                with st.status("Running pipeline...", expanded=True) as status:
                    st.session_state['last_result'] = answer_question(question.strip(), st.text)
                    status.update(label="Pipeline complete", state="complete", expanded=False)
            except Exception as e:
                st.error(f"The query could not be completed. Please refer it to an analyst. "
                         f"({type(e).__name__}: {e})")

    if 'last_result' in st.session_state:
        show_result(st.session_state['last_result'])


def evaluation_tab(ground_truth):
    if ground_truth is None:
        st.info("Add test_queries.csv to the app folder to enable evaluation.")
        return

    st.dataframe(ground_truth, hide_index=True)

    if st.button("Run all test cases"):
        rows = []
        progress = st.progress(0.0)
        for i, (_, gt) in enumerate(ground_truth.iterrows()):
            try:
                tr = answer_question(gt['User Query'])
            except Exception as e:
                st.error(f"{gt['Test Case']}: {type(e).__name__}: {e}")
                tr = {'route': None, 'query_id': None, 'confidence': 'ERROR', 'row_count': None}
            rows.append({
                'Test Case': gt['Test Case'],
                'Expected Route': gt['Expected Route'],
                'Actual Route': tr['route'],
                'Route Match': tr['route'] == gt['Expected Route'],
                'Expected Query ID': gt['Expected Query ID'],
                'Actual Query ID': tr['query_id'],
                'Query ID Match': (
                    pd.isna(gt['Expected Query ID']) and pd.isna(tr['query_id'])
                ) or tr['query_id'] == gt['Expected Query ID'],
                'Confidence': tr['confidence'],
                'Rows Returned': tr['row_count']
            })
            progress.progress((i + 1) / len(ground_truth))
        st.session_state['evaluation'] = pd.DataFrame(rows)

    if 'evaluation' not in st.session_state:
        return

    evaluation_df = st.session_state['evaluation']
    path_accuracy = evaluation_df['Route Match'].mean() * 100
    verified = evaluation_df['Expected Route'].str.strip().str.lower() == 'verified'
    query_accuracy = evaluation_df.loc[verified, 'Query ID Match'].mean() * 100
    average_confidence = pd.to_numeric(evaluation_df['Confidence'], errors='coerce').mean()

    c1, c2, c3 = st.columns(3)
    c1.metric("Selected Path Accuracy", f"{path_accuracy:.1f}%")
    c2.metric("Selected Query Accuracy", f"{query_accuracy:.1f}%")
    c3.metric("Average Confidence Score", f"{average_confidence:.2f}")
    # Confidence mixes numbers and text, so display it as text
    st.dataframe(evaluation_df.astype({'Confidence': str}), hide_index=True)


def audit_tab():
    records = st.session_state.get('audit', [])
    if not records:
        st.info("No queries have been run in this session.")
        return
    columns = ['timestamp_utc', 'user_question', 'route', 'query_id', 'confidence',
               'retry_used', 'escalated', 'row_count']
    table = pd.DataFrame(records).reindex(columns=columns)
    st.dataframe(table.astype({'confidence': str}), hide_index=True)
    st.download_button("Download full audit trail (JSON)",
                       json.dumps(records, indent=2, default=str),
                       "audit_trail.json", "application/json")


def reference_tab():
    st.subheader("Verified query library")
    for qid, entry in verified_query_library.items():
        with st.expander(f"{qid}: {entry['description']}"):
            st.code(entry['sql'], language="sql")

    st.subheader("Table previews")
    conn = get_connection()
    try:
        tables = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table';", conn)['name'].tolist()
        for table in tables:
            with st.expander(table):
                st.dataframe(pd.read_sql_query(f"SELECT * FROM {table} LIMIT 5;", conn), hide_index=True)
    finally:
        conn.close()

    st.subheader("Schema provided to the LLM")
    st.code(database_schema, language="text")


# ---------------------------------------------------------------------------
# App entry point
# ---------------------------------------------------------------------------
st.title("🏦 Northbridge Bank: Credit Risk Query Engine")
st.caption("Read-only natural-language queries on the commercial lending portfolio. "
           "AI-generated outputs should be reviewed before use.")

require_password()

api_key = get_setting("OPENAI_API_KEY")
if not api_key:
    st.error("OPENAI_API_KEY is not configured. Add it to Streamlit secrets.")
    st.stop()
if not DB_PATH.exists():
    st.error(f"Database not found. Place {DB_PATH.name} in the same folder as app.py.")
    st.stop()

llm, evaluator_llm = get_llms(api_key, get_setting("OPENAI_API_BASE"))
ground_truth = load_ground_truth()

tab_ask, tab_eval, tab_audit, tab_ref = st.tabs(["Ask", "Evaluation", "Audit trail", "Library & data"])
with tab_ask:
    ask_tab(ground_truth)
with tab_eval:
    evaluation_tab(ground_truth)
with tab_audit:
    audit_tab()
with tab_ref:
    reference_tab()
