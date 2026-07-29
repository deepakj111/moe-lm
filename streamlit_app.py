import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from src.tiny_shakespeare_gpt.model import GPT, GPTConfig
from src.tiny_shakespeare_gpt.tokenizer import BPETokenizer

st.set_page_config(page_title="Tiny Shakespeare GPT", page_icon="📝")

st.title("Tiny Shakespeare GPT (MoE)")
st.markdown(
    "Interactive generation for the custom Mixture of Experts GPT model trained on Tiny Shakespeare."
)


@st.cache_resource
def load_model():
    config = GPTConfig(
        block_size=256,
        n_layer=4,
        n_head=4,
        n_kv_head=2,
        n_embd=128,
        n_experts=8,
        num_experts_per_tok=2,
    )
    model = GPT(config)

    # Download weights
    model_path = hf_hub_download(
        repo_id="deepakj111/tiny-shakespeare-gpt", filename="model.safetensors"
    )
    state_dict = load_file(model_path)
    model.load_state_dict(state_dict)
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    tokenizer = BPETokenizer()
    return model, tokenizer, device


model, tokenizer, device = load_model()

# UI elements
prompt = st.text_area("Prompt", value="ROMEO:\n", height=150)
col1, col2, col3 = st.columns(3)
with col1:
    max_new_tokens = st.slider("Max New Tokens", 10, 500, 100, 10)
with col2:
    temperature = st.slider("Temperature", 0.1, 2.0, 1.0, 0.1)
with col3:
    top_k = st.slider("Top-K (0 to disable)", 0, 100, 50, 1)

if st.button("Generate Text", type="primary"):
    with st.spinner("Generating..."):
        if not prompt:
            prompt = "\n"
        idx = torch.tensor(
            tokenizer.encode(prompt), dtype=torch.long, device=device
        ).unsqueeze(0)

        with torch.no_grad():
            out_idx = model.generate(
                idx,
                max_new_tokens=int(max_new_tokens),
                temperature=temperature,
                top_k=int(top_k) if top_k > 0 else None,
            )

        generated_text = tokenizer.decode(out_idx[0].tolist())
        st.subheader("Result")
        st.text(generated_text)
