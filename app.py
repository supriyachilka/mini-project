import streamlit as st
from openai import OpenAI
import time
from collections import Counter

st.set_page_config(page_title="Complaint Classifier — Prompting Strategy Demo", page_icon="📋", layout="centered")

CATEGORIES = ["Bank Account/Service", "Credit Card", "Credit Reporting", "Debt Collection", "Mortgage"]

FEW_SHOT_EXAMPLES = [
    ("Bank Account/Service", "SunTrust Bank has still not sent out 1099 forms. The legal deadline has passed."),
    ("Credit Card", "Fraud charges have been filed, talked to agent multiple times with no resolution."),
    ("Credit Reporting", "I filed a dispute regarding an incorrect entry on my credit report, no response."),
    ("Debt Collection", "I've tried explaining to this company that the debt is not mine, they keep calling."),
    ("Mortgage", "I had a fire claim and the insurance funds meant for repairs were mishandled by my mortgage servicer."),
]

st.title("📋 Customer Complaint Classifier")
st.caption("Is Reasoning Worth the Cost? — Comparing prompting strategies for LLM-based complaint classification")

with st.sidebar:
    st.header("Setup")
    api_key = st.text_input("Groq API Key", type="password", help="Get a free key at console.groq.com")
    st.caption("🔒 This demo requires your own free Groq API key (console.groq.com). Your key is used only in your browser session and is never stored or logged.")
    model_name = st.selectbox("Model", ["openai/gpt-oss-120b"], index=0)
    st.markdown("---")
    st.markdown("**Categories used:**")
    for c in CATEGORIES:
        st.markdown(f"- {c}")

mode = st.selectbox(
    "Prompting Strategy",
    ["Zero-shot", "Few-shot", "Chain-of-Thought (CoT)", "Self-consistency"],
    help="Choose which prompting technique to use for classification"
)

complaint_text = st.text_area(
    "Paste a customer complaint here",
    height=150,
    placeholder="e.g. I was charged twice for my subscription this month and support has not responded..."
)

n_samples = 5
if mode == "Self-consistency":
    n_samples = st.slider("Number of samples (votes)", min_value=3, max_value=7, value=5)

classify_clicked = st.button("Classify", type="primary", use_container_width=True)


def get_client(key):
    return OpenAI(base_url="https://api.groq.com/openai/v1", api_key=key)


def build_few_shot_block():
    lines = []
    for cat, text in FEW_SHOT_EXAMPLES:
        lines.append(f'Complaint: "{text}"\nCategory: {cat}\n')
    return "\n".join(lines)


def classify_zero_shot(client, text):
    prompt = (
        f"Classify this customer complaint into exactly one of these categories: {CATEGORIES}.\n\n"
        f'Complaint: "{text}"\n\n'
        f"Reply with ONLY the category name, nothing else."
    )
    start = time.time()
    resp = client.chat.completions.create(
        model=model_name, max_tokens=200, reasoning_effort="low",
        messages=[{"role": "user", "content": prompt}]
    )
    elapsed = time.time() - start
    return resp.choices[0].message.content.strip(), None, elapsed, resp.usage.total_tokens


def classify_few_shot(client, text):
    block = build_few_shot_block()
    prompt = (
        f"Here are some examples of customer complaints and their correct category:\n\n"
        f"{block}\n"
        f"Now classify this new complaint into exactly one of these categories: {CATEGORIES}.\n\n"
        f'Complaint: "{text}"\n\n'
        f"Reply with ONLY the category name, nothing else."
    )
    start = time.time()
    resp = client.chat.completions.create(
        model=model_name, max_tokens=200, reasoning_effort="low",
        messages=[{"role": "user", "content": prompt}]
    )
    elapsed = time.time() - start
    return resp.choices[0].message.content.strip(), None, elapsed, resp.usage.total_tokens


def classify_cot(client, text):
    prompt = (
        f"Classify this customer complaint into exactly one of these categories: {CATEGORIES}.\n\n"
        f'Complaint: "{text}"\n\n'
        f"First, think step by step about which category fits best and briefly explain your reasoning in 1-2 sentences. "
        f"Then, on a new final line, write EXACTLY: 'Final Category: <category name>'."
    )
    start = time.time()
    resp = client.chat.completions.create(
        model=model_name, max_tokens=300, reasoning_effort="low",
        messages=[{"role": "user", "content": prompt}]
    )
    elapsed = time.time() - start
    full_text = resp.choices[0].message.content.strip()
    prediction = None
    for line in full_text.splitlines():
        if line.strip().lower().startswith("final category:"):
            prediction = line.split(":", 1)[1].strip()
    if prediction is None:
        prediction = full_text.strip().splitlines()[-1]
    return prediction, full_text, elapsed, resp.usage.total_tokens


def classify_self_consistency(client, text, n=5):
    preds, explanations = [], []
    total_time, total_tokens = 0, 0
    for _ in range(n):
        pred, expl, t, tok = classify_cot(client, text)
        preds.append(pred)
        explanations.append(expl)
        total_time += t
        total_tokens += tok
    votes = Counter(preds)
    majority = votes.most_common(1)[0][0]
    combined_explanation = "\n\n---\n\n".join(
        [f"Sample {i+1} ({p}): {e}" for i, (p, e) in enumerate(zip(preds, explanations))]
    )
    return majority, combined_explanation, total_time, total_tokens, votes


def groundedness_check(complaint, explanation):
    """Simple automated proxy: keyword overlap between complaint and explanation."""
    if not explanation:
        return None
    complaint_words = set(w.lower().strip(".,!?\"'") for w in complaint.split() if len(w) > 4)
    explanation_words = set(w.lower().strip(".,!?\"'") for w in explanation.split() if len(w) > 4)
    if not complaint_words:
        return None
    overlap = complaint_words & explanation_words
    score = len(overlap) / max(len(complaint_words), 1)
    return score


if classify_clicked:
    if not api_key:
        st.error("Please enter your Groq API key in the sidebar.")
    elif not complaint_text.strip():
        st.error("Please paste a complaint to classify.")
    else:
        client = get_client(api_key)
        with st.spinner(f"Running {mode}..."):
            try:
                if mode == "Zero-shot":
                    pred, expl, elapsed, tokens = classify_zero_shot(client, complaint_text)
                    votes = None
                elif mode == "Few-shot":
                    pred, expl, elapsed, tokens = classify_few_shot(client, complaint_text)
                    votes = None
                elif mode == "Chain-of-Thought (CoT)":
                    pred, expl, elapsed, tokens = classify_cot(client, complaint_text)
                    votes = None
                else:
                    pred, expl, elapsed, tokens, votes = classify_self_consistency(client, complaint_text, n_samples)

                st.success(f"**Predicted Category: {pred}**")

                col1, col2 = st.columns(2)
                col1.metric("Time", f"{elapsed:.2f}s")
                col2.metric("Tokens Used", tokens)

                if votes:
                    st.markdown("**Vote breakdown:**")
                    st.json(dict(votes))

                if expl:
                    st.markdown("**Model's Explanation:**")
                    st.info(expl)

                    score = groundedness_check(complaint_text, expl if mode != "Self-consistency" else expl.split("---")[0])
                    if score is not None:
                        st.markdown("**Groundedness Signal (approximate, automated):**")
                        if score > 0.15:
                            st.success(f"Explanation appears grounded in the complaint text (keyword overlap: {score:.0%})")
                        else:
                            st.warning(f"Explanation may not be well-grounded — review manually (keyword overlap: {score:.0%})")
                        st.caption("⚠️ This is an approximate automated signal, not a verified faithfulness score. See our paper's human-reviewed faithfulness analysis for the validated results.")

            except Exception as e:
                st.error(f"Error: {e}")

st.markdown("---")
st.caption("Built as part of a research mini-project comparing prompting strategies for LLM-based text classification. Model: Groq / openai-gpt-oss-120b.")
