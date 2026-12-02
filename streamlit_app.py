import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_model as load_safetensors_model

from moe_lm.model import GPT, GPTConfig
from moe_lm.tokenizer import BPETokenizer

st.set_page_config(page_title="MoE-LM", page_icon="⚡")

st.title("MoE-LM: Sparse Mixture-of-Experts Language Model")
st.markdown(
    "Autoregressive text generation from a custom Sparse MoE decoder trained on ML arXiv abstracts."
)


@st.cache_resource
def load_model():
    config = GPTConfig(
        block_size=256,
        vocab_size=50304,
        n_layer=4,
        n_head=4,
        n_kv_head=2,
        n_embd=256,
        n_experts=8,
        num_experts_per_tok=2,
    )
    model = GPT(config)

    model_path = hf_hub_download(
        repo_id="deepakj111/moe-lm", filename="model.safetensors"
    )
    load_safetensors_model(model, model_path)
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    tokenizer = BPETokenizer("gpt2")
    return model, tokenizer, device


model, tokenizer, device = load_model()

prompt = st.text_area("Prompt", value="Title: Scaling Laws for ", height=140)
col1, col2, col3 = st.columns(3)
with col1:
    max_new_tokens = st.slider("Max New Tokens", 10, 250, 120, 10)
with col2:
    temperature = st.slider("Temperature", 0.1, 2.0, 0.8, 0.1)
with col3:
    top_k = st.slider("Top-K (0 to disable)", 0, 200, 50, 1)

if st.button("Generate", type="primary"):
    with st.spinner("Generating..."):
        prompt_text = prompt if prompt else "\n"
        idx = torch.tensor(
            tokenizer.encode(prompt_text), dtype=torch.long, device=device
        ).unsqueeze(0)

        with torch.no_grad():
            out_idx = model.generate(
                idx,
                max_new_tokens=int(max_new_tokens),
                temperature=temperature,
                top_k=int(top_k) if top_k > 0 else None,
            )

        generated_text = tokenizer.decode(out_idx[0].tolist())
        st.subheader("Output")
        st.text(generated_text)
