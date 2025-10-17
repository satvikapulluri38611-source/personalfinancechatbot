# app.py
import os
import json
import pandas as pd
import streamlit as st
import requests
from dotenv import load_dotenv
from datetime import datetime
from io import StringIO 

load_dotenv()

# Config from env
IBM_API_URL = os.getenv("IBM_API_URL")  # Must be set by user
IBM_API_KEY = os.getenv("IBM_API_KEY")
IBM_MODEL = os.getenv("IBM_MODEL", "ibm-granite-3.3-2b-instruct")
HF_API_TOKEN = os.getenv("HF_API_TOKEN")  # optional

st.set_page_config(page_title="Personal Finance Chatbot (IBM Granite + HF)", layout="wide")

# --------------------
# Helper: IBM Granite call
# --------------------
def call_ibm_granite(system_prompt: str, user_prompt: str, max_tokens=512, temperature=0.2):
    """
    Generic POST caller for IBM Granite-style generative endpoints.
    IMPORTANT: adapt IBM_API_URL and payload keys to match the exact IBM API you're using.
    """
    if not IBM_API_URL or not IBM_API_KEY:
        raise RuntimeError("IBM_API_URL and IBM_API_KEY must be set in environment variables.")

    headers = {
        "Authorization": f"Bearer {IBM_API_KEY}",
        "Content-Type": "application/json",
    }

    # Example payload shape — you may need to tweak to match IBM's API specification.
    payload = {
        "model": IBM_MODEL,
        "input": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    resp = requests.post(IBM_API_URL, headers=headers, json=payload, timeout=30)
    if resp.status_code not in (200, 201):
        st.error(f"IBM API error {resp.status_code}: {resp.text}")
        return None

    try:
        data = resp.json()
    except Exception:
        return resp.text

    # Response parsing: depends on API. Try common patterns:
    # - data["choices"][0]["message"]["content"]
    # - data["output"][0]["content"][0]["text"]
    text = None
    if isinstance(data, dict):
        # Try a few known keys
        if "choices" in data:
            try:
                text = data["choices"][0]["message"]["content"]
            except Exception:
                pass
        if not text and "output" in data:
            try:
                # IBM sometimes uses 'output' -> list of dicts
                text_parts = []
                for item in data["output"]:
                    if isinstance(item, dict):
                        c = item.get("content")
                        if isinstance(c, list):
                            for sub in c:
                                if isinstance(sub, dict) and "text" in sub:
                                    text_parts.append(sub["text"])
                        elif isinstance(c, str):
                            text_parts.append(c)
                text = "\n".join(text_parts).strip()
            except Exception:
                pass
    if not text:
        # fallback: stringify
        text = json.dumps(data)[:4000]
    return text

# --------------------
# HF optional small tool: get sentiment or short embedding if needed (uses HF Inference API)
# --------------------
def hf_sentiment(text):
    if not HF_API_TOKEN:
        return None
    url = "https://api-inference.huggingface.co/models/distilbert-base-uncased-finetuned-sst-2-english"
    headers = {"Authorization": f"Bearer {HF_API_TOKEN}"}
    payload = {"inputs": text}
    r = requests.post(url, headers=headers, json=payload, timeout=20)
    if r.status_code != 200:
        return None
    return r.json()

# --------------------
# Transaction parsing & summary generation (local)
# --------------------
def parse_transactions_csv(uploaded_file):
    try:
        df = pd.read_csv(uploaded_file)
    except Exception:
        uploaded_file.seek(0)
        text = uploaded_file.read().decode("utf-8")
        df = pd.read_csv(StringIO(text))
    # basic expected columns: date, description, amount, category (optional)
    # normalize columns
    cols = {c.lower(): c for c in df.columns}
    new_cols = {}
    for want in ("date", "description", "amount", "category"):
        for c in df.columns:
            if c.lower() == want:
                new_cols[c] = want
                break
    df = df.rename(columns=new_cols)
    # convert date and amount
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if "amount" in df.columns:
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    return df

def local_budget_summary(df: pd.DataFrame):
    # safe local summary without calling model
    res = {}
    if "amount" not in df.columns:
        return {"error": "No 'amount' column in uploaded data."}
    total_spent = df["amount"].sum()
    avg = df["amount"].mean()
    top_desc = df.groupby("description")["amount"].sum().nlargest(5).reset_index()
    by_cat = pd.DataFrame()
    if "category" in df.columns:
        by_cat = df.groupby("category")["amount"].sum().reset_index().sort_values("amount", ascending=False)
    res["total_spent"] = float(total_spent)
    res["avg_txn"] = float(avg) if not pd.isna(avg) else 0.0
    res["top_items"] = top_desc.to_dict(orient="records")
    res["by_category"] = by_cat.to_dict(orient="records") if not by_cat.empty else []
    return res

# --------------------
# Prompt templates
# --------------------
SYSTEM_TEMPLATE_STUDENT = (
    "You are a friendly, simple, and encouraging personal finance assistant geared toward "
    "students. Use simple language, short sentences, and practical examples. "
    "Give concrete steps and low-cost suggestions."
)

SYSTEM_TEMPLATE_PROFESSIONAL = (
    "You are a concise, professional personal finance assistant for working professionals. "
    "Use formal language, provide brief but thorough explanations, include percentages where relevant, "
    "and suggest investment/tax-savvy options typical for professionals."
)

def build_prompt_for_budget_summary(profile: dict, transactions_text: str, user_question: str):
    system = SYSTEM_TEMPLATE_STUDENT if profile["user_type"] == "Student" else SYSTEM_TEMPLATE_PROFESSIONAL
    ctx = (
        f"User profile:\nName: {profile.get('name','-')}\nAge: {profile.get('age','-')}\n"
        f"Occupation: {profile.get('occupation','-')}\nMonthly income: {profile.get('income','-')}\n\n"
    )
    ctx += "Transactions (recent rows):\n" + transactions_text + "\n\n"
    # instruct the model to create a clear budget summary and 3 actionable insights
    usr = (
        f"{user_question}\n\n"
        "Based on the transactions and the user's profile, produce:\n"
        "1) A short budget summary (3-6 sentences).\n"
        "2) 5 categorized spending highlights (top categories or merchants).\n"
        "3) 5 specific actionable suggestions to optimize monthly spending (numbered list).\n"
        "Be mindful of the user's profile and adjust tone accordingly."
    )
    return system, ctx + usr

# --------------------
# Streamlit UI
# --------------------
st.title("💬 Personal Finance Chatbot — IBM Granite + HuggingFace (example)")

with st.sidebar:
    st.header("User profile")
    name = st.text_input("Name", value="Satvika Pulluri")
    user_type = st.selectbox("User type", options=["Student", "Professional"])
    age = st.number_input("Age", min_value=13, max_value=120, value=21)
    occupation = st.text_input("Occupation", value="Student" if user_type=="Student" else "Professional")
    income = st.text_input("Monthly income (optional)", value="10000")
    st.markdown("---")
    st.header("IBM / HF keys")
    st.write("These can be set via environment variables (`IBM_API_URL`, `IBM_API_KEY`, `IBM_MODEL`, `HF_API_TOKEN`).")
    if not IBM_API_URL or not IBM_API_KEY:
        st.warning("Set IBM_API_URL and IBM_API_KEY in environment to enable model calls.")
    if HF_API_TOKEN:
        st.info("Hugging Face token detected (optional).")

profile = {"name": name, "user_type": user_type, "age": age, "occupation": occupation, "income": income}

# Transaction upload
st.subheader("Upload transactions (CSV) or paste sample")
uploaded = st.file_uploader("Upload transactions CSV (columns recommended: date, description, amount, category)", type=["csv"])
transactions_df = None
if uploaded:
    try:
        transactions_df = parse_transactions_csv(uploaded)
        st.success("Transactions loaded — showing first 5 rows:")
        st.dataframe(transactions_df.head())
    except Exception as e:
        st.error(f"Failed to parse CSV: {e}")

st.markdown("---")
st.subheader("Chat / Ask your finance assistant")
st.write("Ask anything: budget summary, savings tips, tax questions, investment ideas. Use the 'Include transactions' checkbox to let the assistant use uploaded transactions for better insights.")

# Chat input
include_txn = st.checkbox("Include transactions in context", value=True if transactions_df is not None else False)
user_message = st.text_area("Your question", value="Please generate a monthly budget summary and 5 spending insights.", height=120)
send = st.button("Send to Assistant")

# Show optional local summary
if include_txn and transactions_df is not None:
    st.info("Local quick summary (computed without model):")
    local_sum = local_budget_summary(transactions_df)
    if "error" in local_sum:
        st.error(local_sum["error"])
    else:
        st.write(f"Total spent: {local_sum['total_spent']:.2f}")
        st.write(f"Average transaction: {local_sum['avg_txn']:.2f}")
        if local_sum["by_category"]:
            st.write("Spending by category (top):")
            st.table(pd.DataFrame(local_sum["by_category"]).head())

# Chat flow
if send:
    try:
        # Prepare transactions_text snippet
        transactions_text = ""
        if include_txn and transactions_df is not None:
            sample = transactions_df.head(40).copy()
            # create a compact textual table
            transactions_text = "\n".join(
                sample.apply(lambda r: f"{r.get('date','')}\t{r.get('description','')}\t{r.get('amount','')}\t{r.get('category','')}", axis=1).tolist()
            )

        system_prompt, final_user_prompt = build_prompt_for_budget_summary(profile, transactions_text, user_message)

        st.markdown("**Assistant is thinking...**")
        # call the model
        model_response = call_ibm_granite(system_prompt, final_user_prompt, max_tokens=600, temperature=0.3)
        if model_response is None:
            st.error("No response from IBM Granite — check logs / keys / endpoint.")
        else:
            st.markdown("### 💡 Assistant response")
            st.write(model_response)

            # If HF available, also attempt a sentiment analysis of response (optional)
            if HF_API_TOKEN:
                st.markdown("**Optional sentiment on assistant reply (via Hugging Face)**")
                sent = hf_sentiment(model_response[:1000])
                if sent:
                    st.write(sent)
    except Exception as e:
        st.error(f"Error while calling model: {e}")

st.markdown("---")
st.subheader("Developer notes & tips")
st.markdown(
    """
- The exact payload & response parsing for IBM Granite may differ — update `call_ibm_granite` to match IBM's endpoint schema (some IBM endpoints return `choices`, others `output`).  
- Keep API keys secret. For production, put them in a secure secret store or server-side only.  
- For better results: 1) create short system prompts for each demographic (we included two templates), 2) pass summarized transactions (or embeddings + vector search) for long histories.  
- You can add a simple SQLite logging layer to store chats and user profiles for personalization (get user consent!).  
- To add interactive visuals: compute category totals and plot with `matplotlib` or `plotly`.  
"""
)

st.caption(f"Generated on {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}")
