# Running HuggingFace models on Spyre

Most models people want to run on Spyre already exist as stock
[HuggingFace Transformers](https://github.com/huggingface/transformers)
checkpoints. The
[hf-adapters](https://github.com/torch-spyre/hf-adapters) project lets you
run those checkpoints on the Spyre device without forking the model or
writing a custom class. Each adapter monkey-patches the standard HF model at
load time and replaces only the operations Spyre cannot execute natively:
RoPE precomputation, RMSNorm, LM-head padding, KV cache management, and the
generation loop. Weights, tokenizer, and config come straight from
`transformers`.

hf-adapters is a separate Apache-2.0 project in the same
[torch-spyre](https://github.com/torch-spyre) GitHub organization. It depends
on `torch_spyre` for the Spyre device. The `spyre` dependency group resolves
`torch-spyre` from Git at the ref set in the hf-adapters `pyproject.toml`
`[tool.uv.sources]` table, which is currently the `main` branch. Because
`main` is a moving ref, a `uv sync` resolves to whatever `torch-spyre` commit
is at the tip of `main` at that time, and the adapters track the current
`torch-spyre` API rather than any single tagged release. A separate local
Torch-Spyre checkout is not used by default. For a reproducible resolve, set
that entry to an immutable commit SHA; for development against a specific
Torch-Spyre revision, point it at your local checkout with a uv source
override. See [Installation](../getting_started/installation.md) for the
Torch-Spyre install options.

![How hf-adapters runs a stock HuggingFace checkpoint on Spyre: the loader selects an adapter by config type, keeps weights, tokenizer, embeddings, projections, and the MLP from transformers, and replaces only the operations Spyre cannot run natively.](../_static/images/hf-adapters/fig-hf-adapters-approach.svg)

The loader reads the checkpoint's config, picks the adapter for that model
family, and patches one live HF model instance. Everything Spyre executes
natively stays as it is in `transformers`. Only the operations Spyre cannot
run natively are swapped: RoPE becomes a precomputed rotation matmul because
Spyre has no native `sin`/`cos` instruction, RMSNorm is patched to compute in the model's device
dtype rather than the float32 upcast stock HF uses, the LM head is padded to a
stick-aligned vocab so work division fits the 256 MB per-core span limit, the
decoder blocks become compiled `block_forward` functions with raw-tensor KV
caches, the attention mask is built on CPU as a `float16` tensor, and
`generate()` is a 64-block padded decode loop. The per-operation rationale is
documented in the project's
[ARCHITECTURE.md](https://github.com/torch-spyre/hf-adapters/blob/main/ARCHITECTURE.md#how-the-adapters-work).

Coverage spans four kinds of model: generative causal-LMs, embedding models
through sentence-transformers, vision-language models that take an image and
produce text, and speculative-decoding drafters. That is Llama, Qwen, Granite,
Mistral, Phi, Gemma, OLMo, and GPT decoders; BERT, XLM-RoBERTa, MPNet, and
ModernBERT encoders; and the Granite Vision, Mistral3 Vision, and Gemma 4
multimodal models. A multimodal checkpoint registers under two entry points:
`AutoSpyreModelForImageTextToText` loads the full VLM and prepares both the
vision tower and the text decoder for Spyre, so it accepts image input;
`AutoSpyreModelForCausalLM` loads only the text backbone and discards the
vision tower, for text-only inference on the same checkpoint. The canonical
per-adapter list of verified checkpoints is in the project's
[ARCHITECTURE.md](https://github.com/torch-spyre/hf-adapters/blob/main/ARCHITECTURE.md#verified-checkpoints).

## Weight loading and on-device layout

Importing `torch_spyre` installs a wrapper around `safetensors.safe_open`
(and the `get_tensor`/`get_tensors` accessors it returns). When a checkpoint
is opened with `device="spyre"`, the wrapper assigns each weight a
Spyre-aware on-device layout as it is read, rather than materializing a
default-layout tensor on the host and restickifying it later. The layout is
selected from the tensor's role, which the wrapper infers from its
checkpoint key and shape:

- Two-dimensional embedding weights whose hidden dimension is a multiple of
  the dtype's stick width receive a gather-optimal layout for indirect access.
  Tables that are not stick-aligned instead receive the default Spyre layout.
- Two-dimensional Linear weights receive a matmul-optimal layout with
  `dim_order=[1, 0]`.
- Every other tensor receives the default Spyre layout.

Weights load in `torch.float16` by default, which the host-to-device
transfer requires. Pass an explicit `target_dtype` to override it. Because
this path is on by default, a stock `transformers` or hf-adapters loader that
opens a safetensors checkpoint with `device="spyre"` gets these layouts with
no further configuration.

FP8 tensors from a pre-quantized checkpoint (`torch.float8_e4m3fn`) are not
cast to `target_dtype`. They load as FP8 in the default Spyre layout, with
their checkpoint shape. Their scales are ordinary float tensors and follow
`target_dtype`. To read FP8 Linear weights in the QFP8WT layout that the FP8
matmul uses, pass `fp8_weight_layout="kernel"` to `safe_open` or `load_file`.
Each such weight is then returned transposed, `[in, out]` rather than the
checkpoint's `[out, in]`: the same tensor that `load_fp8_model_to_spyre`
produces. The weight's `in` dimension must be divisible by 2 and its `out`
dimension by 64.

## Install

hf-adapters uses [uv](https://docs.astral.sh/uv/) for dependency management.
Clone it alongside your Torch-Spyre checkout. On a host with Spyre hardware,
sync the `spyre` group, which pulls in `torch_spyre`, together with the `test`
group, which provides `pytest`:

```bash
git clone https://github.com/torch-spyre/hf-adapters.git
cd hf-adapters
uv sync --group spyre --group test
```

`uv sync` is exact by default and prunes anything outside the groups you name,
so both groups must be listed in a single command. The CPU accuracy tests,
which compare an adapter against stock HF, need no accelerator. To set up a
CPU-only host for those tests, sync just the `test` group:

```bash
uv sync --group test
```

## Generative models

Load a causal-LM with `AutoSpyreModelForCausalLM`. It reads the checkpoint's
config, selects the matching adapter, prepares the model for Spyre, and moves
it to the device. The tokenizer is the stock HF one. See the
[HuggingFace model example](https://github.com/torch-spyre/torch-spyre/blob/main/docs/source/user_guide/examples/hf_model.py) for a runnable version of
the script below.

```python
from hf_adapters import AutoSpyreModelForCausalLM
from transformers import AutoTokenizer

model_id = "ibm-granite/granite-3.3-8b-instruct"
model = AutoSpyreModelForCausalLM.from_pretrained(model_id)
tokenizer = AutoTokenizer.from_pretrained(model_id)

inputs = tokenizer(["What is 2+2?"], return_tensors="pt", padding=True)
sequences = model.generate(**inputs, max_new_tokens=128)
outputs = tokenizer.batch_decode(
    sequences[:, inputs["input_ids"].shape[1] :],
    skip_special_tokens=True,
)
print(outputs[0])
```

The only change from a stock Hugging Face script is the model class:
`AutoSpyreModelForCausalLM` replaces `AutoModelForCausalLM`. Tokenization,
generation arguments, and decoding follow the stock API. `model.generate()`
takes pre-tokenized `input_ids` and an optional `attention_mask`, and returns a
token tensor containing the input prefix followed by the generated tokens.
`hf_adapters.encode_prompts()` is also available for model-aware tokenization;
it applies the checkpoint's chat template for instruct models. See
[docs/generate_vs_stock_hf.md](https://github.com/torch-spyre/hf-adapters/blob/main/docs/generate_vs_stock_hf.md)
in the project for the supported generation features and remaining differences
from `transformers.generate`.

## Embedding models

For embedding models, use `sentence-transformers` with `backend="spyre"`.
Importing `hf_adapters.st_backend` registers the backend, after which
`SentenceTransformer` applies the right Spyre adapter when it loads the model.

```python
import hf_adapters.st_backend  # registers the Spyre backend
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", backend="spyre")
embeddings = model.encode(["hello world", "how are you"])
```

The standard `SentenceTransformer` methods, `encode()`, `similarity()`, and
the rest, work unchanged.

## Vision-language models

For image-text-to-text models, use `AutoSpyreModelForImageTextToText`. It
loads the full VLM through `AutoModelForImageTextToText`, prepares both the
vision tower and the text decoder for Spyre, and attaches a multimodal
`generate`. Pair it with the checkpoint's `AutoProcessor`, which tokenizes the
prompt and produces the image tensors.

```python
from hf_adapters import AutoSpyreModelForImageTextToText
from transformers import AutoProcessor
from PIL import Image

model = AutoSpyreModelForImageTextToText.from_pretrained(
    "ibm-granite/granite-vision-4.1-4b"
)
processor = AutoProcessor.from_pretrained("ibm-granite/granite-vision-4.1-4b")
processor.tokenizer.padding_side = "left"  # matches the decode loop

# Build the batch through the chat template, which tokenizes the prompt and
# expands the image tokens in one call. The two-step text/images path
# mis-tiles anyres images, so the single-call path is used instead.
image = Image.open("cat.jpg").convert("RGB")
conversation = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "Briefly describe this image."},
        ],
    }
]
batch = processor.apply_chat_template(
    conversation,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
)

sequences = model.generate(**batch, max_new_tokens=64)
prompt_length = batch["input_ids"].shape[1]
texts = processor.batch_decode(
    sequences[:, prompt_length:],
    skip_special_tokens=True,
)
print(texts[0])
```

The multimodal `generate` takes the processor's tokenized batch as keyword
arguments and returns token sequences, following the same input and output
conventions as the text path. Forward the entire batch so the model receives
the inputs appropriate to that checkpoint, then decode the generated
continuation with the processor. To run only the text backbone of a multimodal
checkpoint, load it with `AutoSpyreModelForCausalLM` instead, which discards
the vision tower.

## A note on numerical accuracy

Greedy decoding on Spyre can diverge from the same checkpoint run with stock
HuggingFace on CPU. Even single-token decode can produce a greedy-token
mismatch: prefill and the first decode token often match, but they are not
guaranteed to, and once one token differs the rest of the sequence can drift
and become incoherent. The cause is not a single missing feature. Spyre uses
dtype conversions that differ slightly from CPU, and greedy decoding is
sensitive to small numerical differences: a tiny gap in the logits flips the
argmax, and the error compounds token by token. Because the `torch_spyre`
stack changes often, both the severity and the set of affected models shift
over time, so it is worth comparing output against the same checkpoint on CPU
before you rely on it.

The hf-adapters test suite accounts for this. The causal-LM accuracy tests
assert the same top-1 token at each step against stock HF, and the embedding
tests assert a per-token cosine floor rather than exact equality. For which
checkpoints have been verified and in which mode, use the per-adapter list in
[ARCHITECTURE.md](https://github.com/torch-spyre/hf-adapters/blob/main/ARCHITECTURE.md#verified-checkpoints),
which is kept current as the stack moves.

## Learn more about the approach

The hf-adapters project documents its design in detail:

- [ARCHITECTURE.md](https://github.com/torch-spyre/hf-adapters/blob/main/ARCHITECTURE.md)
  covers how the adapters work, the per-operation deviations from stock
  HuggingFace, per-model adaptations, and the verified checkpoint list.
- [generate_vs_stock_hf.md](https://github.com/torch-spyre/hf-adapters/blob/main/docs/generate_vs_stock_hf.md)
  explains how the Spyre `generate()` differs from `transformers.generate`.

## See Also

- [Running Models](running_models.md) for compiling your own models with
  `torch.compile`
- [Supported Operations](supported_operations.md)
- [hf-adapters on GitHub](https://github.com/torch-spyre/hf-adapters)
