"""
LLaVA Mons Fuse — modernized Streamlit front end.

UI-layer renovation only. Model / inference logic lives in INFERENCE.py,
fuser.py, llava_utils.py and friends; this app imports heavy ML packages
lazily and degrades gracefully when weights are missing.
"""

import os
from pathlib import Path

import streamlit as st

# ----------------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="LLaVA Mons Fuse · Multimodal Demo",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://github.com/Jup33Q/llava_mons_fuse",
        "Report a bug": "https://github.com/Jup33Q/llava_mons_fuse/issues",
        "About": (
            "LLaVA Mons Fuse — fusing CLIP vision encoders with ready LLMs "
            "(e.g. Qwen2.5) into the LLaVA / LLaVA-Next architecture using "
            "native 🤗 Transformers components."
        ),
    },
)

# ----------------------------------------------------------------------------
# Custom CSS — dark, modern "AI lab" look
# ----------------------------------------------------------------------------
st.markdown(
    """
<style>
    /* ---------- global ---------- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    code, pre, .stCode, [data-testid="stCodeBlock"] {
        font-family: 'JetBrains Mono', monospace !important;
    }

    .main .block-container {
        padding-top: 2.5rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    /* ---------- hero header ---------- */
    .hero {
        background: linear-gradient(135deg, rgba(99,102,241,.18) 0%, rgba(168,85,247,.14) 45%, rgba(59,130,246,.12) 100%);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 18px;
        padding: 2rem 2.2rem 1.6rem;
        margin-bottom: 1.6rem;
        position: relative;
        overflow: hidden;
    }
    .hero::after {
        content: "";
        position: absolute;
        top: -60px; right: -60px;
        width: 220px; height: 220px;
        background: radial-gradient(circle, rgba(168,85,247,.25) 0%, transparent 70%);
        pointer-events: none;
    }
    .hero h1 {
        margin: 0 0 .4rem 0;
        font-size: 2.1rem;
        font-weight: 700;
        background: linear-gradient(90deg, #a5b4fc, #c4b5fd 50%, #93c5fd);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
    }
    .hero p {
        margin: 0;
        color: #94a3b8;
        font-size: 1.02rem;
        max-width: 760px;
    }
    .hero-badges {
        margin-top: .9rem;
        display: flex;
        gap: .5rem;
        flex-wrap: wrap;
    }
    .hero-badges span {
        font-size: .78rem;
        padding: .22rem .7rem;
        border-radius: 999px;
        border: 1px solid rgba(148,163,184,.28);
        color: #cbd5e1;
        background: rgba(30,41,59,.5);
    }

    /* ---------- section cards ---------- */
    .panel {
        background: rgba(30, 41, 59, 0.35);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 1rem;
    }
    .panel-title {
        font-weight: 600;
        font-size: .95rem;
        letter-spacing: .02em;
        color: #a5b4fc;
        text-transform: uppercase;
        margin-bottom: .6rem;
    }

    /* ---------- tabs ---------- */
    .stTabs [data-baseweb="tab-list"] {
        gap: .4rem;
        background: rgba(15, 23, 42, 0.4);
        padding: .35rem;
        border-radius: 12px;
        border: 1px solid rgba(148,163,184,.12);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: .45rem 1.1rem;
        color: #94a3b8;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(99,102,241,.22) !important;
        color: #e0e7ff !important;
    }

    /* ---------- chat ---------- */
    [data-testid="stChatMessage"] {
        background: rgba(30, 41, 59, 0.4);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 14px;
        padding: .8rem 1rem;
    }

    /* ---------- metrics ---------- */
    [data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.4);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: .8rem 1rem;
    }

    /* ---------- buttons & uploader ---------- */
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #6366f1, #8b5cf6);
        border: none;
        border-radius: 10px;
        font-weight: 600;
    }
    [data-testid="stFileUploader"] {
        border: 1px dashed rgba(148,163,184,.35);
        border-radius: 14px;
        padding: .6rem;
    }

    /* ---------- sidebar ---------- */
    section[data-testid="stSidebar"] > div {
        background: linear-gradient(180deg, #0f172a 0%, #111c33 100%);
    }
    section[data-testid="stSidebar"] .block-container { padding-top: 2rem; }
    .sidebar-status {
        border-radius: 12px;
        padding: .7rem .9rem;
        font-size: .85rem;
        border: 1px solid rgba(148,163,184,.2);
        margin-top: .4rem;
    }
    .sidebar-status.ok  { background: rgba(16,185,129,.12); border-color: rgba(16,185,129,.35); color: #6ee7b7; }
    .sidebar-status.warn { background: rgba(245,158,11,.10); border-color: rgba(245,158,11,.35); color: #fcd34d; }

    .footer-note {
        margin-top: 2.5rem;
        text-align: center;
        color: #64748b;
        font-size: .82rem;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Constants & helpers
# ----------------------------------------------------------------------------
DEFAULT_MODEL_PATH = os.environ.get(
    "LLAVA_MODEL_PATH",
    r"C:\Users\lenov\PycharmProjects\DRL\llm\cache\qwen2_5vl_8B",
)


def looks_like_model_dir(path: str) -> bool:
    """Cheap local sanity check before attempting a heavy model load."""
    if not path:
        return False
    p = Path(path)
    if not p.is_dir():
        return False
    has_config = (p / "config.json").exists()
    has_weights = any(
        p.glob("*.safetensors")
    ) or (p / "pytorch_model.bin").exists() or any(
        p.glob("pytorch_model-*.bin")
    )
    return has_config and has_weights


@st.cache_resource(show_spinner=False)
def load_llava_model(model_path: str):
    """
    Attempt to load the fused LLaVA-Next model.

    Heavy dependencies (torch / transformers) are imported lazily so the UI
    starts even in environments without them. Any failure is surfaced to the
    caller as an exception instead of crashing the app.
    """
    try:
        import torch  # noqa: F401
        from transformers import (
            LlavaNextForConditionalGeneration,
            LlavaNextProcessor,
        )
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            f"Missing Python dependency: {exc.name}. Install the packages in "
            "requirements.txt to enable live inference."
        ) from exc

    if not looks_like_model_dir(model_path):
        raise FileNotFoundError(
            f"'{model_path}' does not look like a saved model directory "
            "(expected config.json plus .safetensors / pytorch_model.bin files)."
        )

    import torch

    processor = LlavaNextProcessor.from_pretrained(model_path)
    model = LlavaNextForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
    )
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return processor, model, device


def run_inference(processor, model, device, image, user_prompt: str, max_new_tokens: int) -> str:
    """Single-turn image+text generation, mirroring INFERENCE.py."""
    import torch

    conversation = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "please recognise the information in the picture"},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user_prompt},
            ],
        },
    ]
    prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(image, prompt, return_tensors="pt").to(device)
    output = model.generate(inputs["input_ids"], max_new_tokens=max_new_tokens)
    return processor.decode(output[0], skip_special_tokens=False)


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🔮 LLaVA Mons Fuse")
    st.caption("Vision-language fusion playground")

    st.markdown("---")
    st.markdown("#### ⚙️ Model settings")
    model_path = st.text_input(
        "Model directory",
        value=DEFAULT_MODEL_PATH,
        help="Path to the fused model saved with `model.save_pretrained(...)`.",
    )
    max_new_tokens = st.slider("Max new tokens", 16, 512, 128, step=16)

    st.markdown("---")
    st.markdown("#### 📚 Docs")
    st.markdown(
        "- [transformers.LlavaConfig](https://huggingface.co/docs/transformers/main/en/model_doc/llava#transformers.LlavaConfig)\n"
        "- [transformers.LlavaNextConfig](https://huggingface.co/docs/transformers/main/en/model_doc/llava_next#transformers.LlavaNextConfig)\n"
        "- [GitHub repo](https://github.com/Jup33Q/llava_mons_fuse)"
    )

# ----------------------------------------------------------------------------
# Model loading (graceful degradation)
# ----------------------------------------------------------------------------
model_ready = False
model_error = None
with st.spinner("Checking model weights…"):
    try:
        processor, model, device = load_llava_model(model_path)
        model_ready = True
    except Exception as exc:  # noqa: BLE001 - any load failure should degrade, not crash
        model_error = exc

with st.sidebar:
    if model_ready:
        st.markdown(
            f'<div class="sidebar-status ok">🟢 Model ready · device <b>{device}</b></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="sidebar-status warn">🟡 Demo mode — model weights unavailable</div>',
            unsafe_allow_html=True,
        )

# ----------------------------------------------------------------------------
# Hero
# ----------------------------------------------------------------------------
st.markdown(
    """
<div class="hero">
  <h1>🔮 LLaVA / LLaVA-Next Fusion Lab</h1>
  <p>
    Build multimodal LLMs with native 🤗 Transformers components — fuse CLIP vision
    encoders with ready-made LLMs (Qwen2.5-7B as the example), then run inference and
    SFT fine-tuning. Explore the docs below, or try the live demo with your own image.
  </p>
  <div class="hero-badges">
    <span>🧩 CLIP + Qwen2.5</span>
    <span>🤗 Transformers native</span>
    <span>🖼️ Multimodal chat</span>
    <span>🎯 LoRA-SFT friendly</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

if not model_ready:
    st.warning(
        "**Model weights not found — running in demo mode.**\n\n"
        "The interactive demo below is read-only until you provide a fused model.\n\n"
        "**To enable live inference:**\n"
        "1. Follow the *Model Fusion* tab to build & save your fused LLaVA model.\n"
        "2. Set the model path in the sidebar (or the `LLAVA_MODEL_PATH` env var).\n"
        f"3. Details: `{model_error}`",
        icon="⚠️",
    )

# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
tab_demo, tab_fuse, tab_infer, tab_sft = st.tabs(
    ["💬 Live Demo", "🧩 Model Fusion", "⚡ Inference", "🎯 SFT Training"]
)

# ============================== Live Demo ====================================
with tab_demo:
    col_left, col_right = st.columns([5, 7], gap="large")

    with col_left:
        st.markdown('<div class="panel"><div class="panel-title">🖼️ Input</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Upload an image",
            type=["png", "jpg", "jpeg", "webp"],
            help="Supported formats: PNG / JPG / WEBP.",
        )
        image = None
        if uploaded is not None:
            try:
                from PIL import Image

                image = Image.open(uploaded).convert("RGB")
                st.image(image, caption="Uploaded image", use_container_width=True)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not open the uploaded image: {exc}")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="panel"><div class="panel-title">📊 Session</div>', unsafe_allow_html=True)
        m1, m2 = st.columns(2)
        m1.metric("Model", "Ready ✅" if model_ready else "Demo ⚠️")
        m2.metric("Max tokens", max_new_tokens)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="panel"><div class="panel-title">💬 Conversation</div>', unsafe_allow_html=True)

        if "messages" not in st.session_state:
            st.session_state.messages = []

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                if msg.get("image_preview"):
                    st.image(msg["image_preview"], width=260)
                st.markdown(msg["content"])

        prompt = st.chat_input(
            "Ask something about the image…",
            disabled=not model_ready,
        )

        if not model_ready:
            st.info(
                "💡 The chat input is disabled in demo mode. Configure a valid model "
                "directory in the sidebar to start chatting with your fused LLaVA model.",
                icon="ℹ️",
            )
        elif prompt:
            if image is None:
                st.warning("Please upload an image first — this is a multimodal model.", icon="🖼️")
            else:
                st.session_state.messages.append(
                    {"role": "user", "content": prompt, "image_preview": image}
                )
                with st.chat_message("user"):
                    st.image(image, width=260)
                    st.markdown(prompt)
                with st.chat_message("assistant"):
                    with st.spinner("Generating…"):
                        try:
                            reply = run_inference(
                                processor, model, device, image, prompt, max_new_tokens
                            )
                        except Exception as exc:  # noqa: BLE001
                            reply = None
                            st.error(f"Inference failed: {exc}")
                    if reply:
                        st.markdown(reply)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": reply}
                        )
        elif image is None and model_ready and not st.session_state.messages:
            st.info("Upload an image on the left, then ask a question to start.", icon="👈")

        if st.session_state.messages:
            if st.button("🧹 Clear conversation"):
                st.session_state.messages = []
                st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)

# ============================ Model Fusion ===================================
with tab_fuse:
    st.markdown(
        """
## Get the models fused into a LLaVA structure

This document describes using native 🤗 Transformers components to apply the
LLaVA architecture (with OpenAI CLIP) on ready LLMs like Llama and Qwen —
here **Qwen2.5-7B** is used as the example.

### 1. Preparations

Download the base models — a CLIP vision encoder, the LLM, and a chat
template donor (Qwen2-VL):
"""
    )
    st.code(
        '''from transformers import CLIPModel, CLIPProcessor

# downloading a CLIP model (must support CLIPModel and CLIPVision config)
model = CLIPModel.from_pretrained(
    "openai/clip-vit-large-patch14-336",
    cache_dir="/root/model_playground/cache",
)

# alternative from ModelScope (same base model, defaults to CLIPConfig())
from modelscope import snapshot_download
model = snapshot_download("thomas/clip-vit-base-patch32", cache_dir="/root/model_playground/cache")

# the LLM and the chat-template donor
model = snapshot_download("Qwen/Qwen2.5-7B-Instruct", cache_dir="/root/model_playground/cache")  # 14B+ for better results
model = snapshot_download("Qwen/Qwen2-VL-2B-Instruct", cache_dir="/root/model_playground/cache")
''',
        language="python",
    )

    with st.expander("🧪 Test that your CLIP model works"):
        st.code(
            '''import torch
import requests
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

device = "cuda"
model = CLIPModel.from_pretrained("path/to/your/clip/model")
processor = CLIPProcessor.from_pretrained("path/to/your/clip/model")

url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = Image.open(requests.get(url, stream=True).raw)

inputs = processor(
    text=["a photo of a cat", "a photo of a dog"],
    images=image, return_tensors="pt", padding=True,
).to(device)

with torch.no_grad(), torch.autocast(device):
    outputs = model(**inputs)

logits_per_image = outputs.logits_per_image  # image-text similarity
probs = logits_per_image.softmax(dim=1)
print(probs)  # tensor([[0.9946, 0.0052]], device="cuda:0", dtype=torch.float16)
''',
            language="python",
        )

    st.markdown("### 2. Get parts ready — configs, processor and tokenizers")
    st.code(
        '''from transformers import (
    AutoConfig, AutoTokenizer,
    CLIPVisionConfig, CLIPImageProcessor,
)

# this tokenizer from Qwen2-VL contains a chat_template applicable to Qwen2.5
vl_tokeniser = AutoTokenizer.from_pretrained("/root/model_playground/cache/Qwen/Qwen2-VL-2B-Instruct")

llm_config = AutoConfig.from_pretrained("/root/model_playground/cache/Qwen/Qwen2___5-7B-Instruct")
clip_config = CLIPVisionConfig.from_pretrained("openai/clip-vit-large-patch14",
                                               cache_dir="/root/model_playground/cache")

llm_tokeniser = AutoTokenizer.from_pretrained("/root/model_playground/cache/Qwen/Qwen2___5-7B-Instruct")
clip_processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14",
                                                    cache_dir="/root/model_playground/cache")
''',
        language="python",
    )

    st.markdown("### 3. ✨ The magic — fuse everything into LLaVA")
    st.code(
        '''from transformers import LlavaConfig, LlavaProcessor

# 1. build the fused LLaVA config
llava_config = LlavaConfig(text_config=llm_config, vision_config=clip_config)

# 2. fuse your CLIP processor & tokenizer, and "steal" a chat template
processor = LlavaProcessor(clip_processor, llm_tokeniser)
processor.chat_template = vl_tokeniser.chat_template

# 3. save the fused model & processor
model.save_pretrained("/root/model_playground/cache/qwen2_5vl_8B")
processor.save_pretrained("/root/model_playground/cache/qwen2_5vl_8B")
''',
        language="python",
    )

# ============================== Inference ====================================
with tab_infer:
    st.markdown(
        """
## Inference

How your fused *llava-mons* answers image + text prompts.
See `INFERENCE.py` for a standalone script version.
"""
    )
    st.markdown("#### Load the model")
    st.code(
        '''import torch
from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration

processor = LlavaNextProcessor.from_pretrained("path/to/your/fused/model")
model = LlavaNextForConditionalGeneration.from_pretrained(
    "path/to/your/fused/model", torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
)
model.to("cuda:0")
''',
        language="python",
    )

    st.markdown("#### Get an image — from the web …")
    st.code(
        '''import requests
from PIL import Image

url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = Image.open(requests.get(url, stream=True).raw)
''',
        language="python",
    )

    st.markdown("#### … or from a dataset")
    st.code(
        '''from datasets import load_dataset

_dataset = load_dataset(path="path/to/coco_2014_caption", split="train[:20]")
example = _dataset[2]
image = example["image"]
''',
        language="python",
    )

    st.markdown("#### Apply the chat template & generate")
    st.code(
        '''conversation = [
    {
        "role": "system",
        "content": [
            {"type": "text", "text": "please recognise the information in the picture"},
        ],
    },
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": "What is shown in this image?"},
        ],
    },
]

# make sure the processor has a multimodal chat template
prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
inputs = processor(image, prompt, return_tensors="pt").to("cuda:0")

output = model.generate(inputs["input_ids"], max_new_tokens=100)
print(processor.decode(output[0], skip_special_tokens=False))
''',
        language="python",
    )

# ================================ SFT ========================================
with tab_sft:
    st.markdown(
        """
## SFT training

The model's output right after fusing is almost unusable — fine-tuning is
recommended. Since the images are not necessarily part of the predictions,
**SFT / LoRA-SFT** is the better candidate for training.
"""
    )

    st.markdown("#### Imports & model")
    st.code(
        '''import torch
from transformers import LlavaProcessor, LlavaForConditionalGeneration
from trl import SFTConfig, SFTTrainer, DataCollatorForCompletionOnlyLM
from datasets import load_dataset

processor = LlavaProcessor.from_pretrained("/root/model_playground/cache/qwen2_5vl_8B")
model = LlavaForConditionalGeneration.from_pretrained(
    "/root/model_playground/cache/qwen2_5vl_8B",
    torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
)
''',
        language="python",
    )

    st.markdown("#### Preprocess datasets — pick a sample")
    s1, s2 = st.tabs(["Sample 1 · llava-instruct-mix-vsft", "Sample 2 · coco_2014_caption"])
    with s1:
        st.code(
            '''# raw_datasets = load_dataset("HuggingFaceH4/llava-instruct-mix-vsft")
train_dataset = load_dataset("HuggingFaceH4/llava-instruct-mix-vsft", split="train[:15000]")
# eval_dataset = load_dataset("HuggingFaceH4/llava-instruct-mix-vsft", split="test[:1000]")

def preprocess_dataset(data):
    text = processor.apply_chat_template(
        data["messages"], tokenize=False, add_generation_prompt=False
    )
    image = data["images"][0]
    return {"text": text, "image": image}

train_dataset = train_dataset.map(preprocess_dataset, remove_columns=train_dataset.column_names)
train_dataset = train_dataset.shuffle()
''',
            language="python",
        )
    with s2:
        st.code(
            '''ds = load_dataset("path/to/coco_2014_caption", split="train[:500]")

def preprocess_dataset(data):
    conversation = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "please recognise the information in the picture"}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": "What is shown in this image?"},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": f"{data['caption']}"}],
        },
    ]
    text = processor.apply_chat_template(
        conversation, tokenize=False, add_generation_prompt=False
    )
    image = data["image"]
    return {"text": text, "image": image}

train_dataset = ds.map(preprocess_dataset, remove_columns=ds.column_names)
train_dataset = train_dataset.shuffle()
''',
            language="python",
        )

    st.markdown("#### Training config")
    st.code(
        r'''_training_args = SFTConfig(
    output_dir=r"cache/checkpoints/SFT",
    report_to="tensorboard",
    dataset_text_field="text",
    max_seq_length=512,
    per_device_train_batch_size=3,
    gradient_accumulation_steps=1,
    num_train_epochs=250,
    save_steps=150,
    logging_steps=5,
    adam_beta1=0.85,
    adam_beta2=0.95,
)
_response_template = "<|im_start|>assistant\n"
_collator = DataCollatorForCompletionOnlyLM(_response_template, tokenizer=processor.tokenizer)
''',
        language="python",
    )

    st.markdown("#### Trainer & train")
    st.code(
        '''trainer = SFTTrainer(
    model=model,
    tokenizer=processor.tokenizer,
    args=_training_args,
    train_dataset=train_dataset,
    data_collator=_collator,
)

if __name__ == "__main__":
    trainer.train()
''',
        language="python",
    )

# ----------------------------------------------------------------------------
# Datasets note + footer
# ----------------------------------------------------------------------------
with st.expander("📦 Example datasets"):
    st.code(
        '''# sample 1 — COCO captions via ModelScope
from modelscope.msdatasets import MsDataset
ds = MsDataset.load("coco_2014_caption", namespace="modelscope", split="train")

# sample 2 — LLaVA instruct mix
from datasets import load_dataset
raw_datasets = load_dataset("HuggingFaceH4/llava-instruct-mix-vsft")
''',
        language="python",
    )

st.markdown(
    '<div class="footer-note">LLaVA Mons Fuse · built with Streamlit · '
    "<a href='https://github.com/Jup33Q/llava_mons_fuse'>GitHub</a></div>",
    unsafe_allow_html=True,
)
