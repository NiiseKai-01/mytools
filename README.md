# mytools — Generative AI Practical Library

A small Python reference library based on the nine experiments in the *Fundamentals of Generative Artificial Intelligence* lab manual. Each function **prints** the corresponding practical code, pseudocode, procedure, or stepwise theory. The practical code is printed for study and copy/paste; it is not executed by the library.

## Repository structure

```text
mytools/
├── mytools/
│   ├── __init__.py
│   └── functions.py
├── README.md
└── pyproject.toml
```

## Installation

Install directly from the public GitHub repository (replace the owner if you use a different account):

```bash
pip install git+https://github.com/NiiseKai-01/mytools.git
```

Or install a local clone:

```bash
git clone https://github.com/NiiseKai-01/mytools.git
cd mytools
pip install .
```

For development/editable installation:

```bash
pip install -e .
```

## Import

```python
import mytools
```

## Function naming convention

Each practical provides four functions:

- `mytools.practName()` — prints the practical's Python code.
- `mytools.practName_pseudo()` — prints beginner-friendly pseudocode with `START` and `STOP`.
- `mytools.practName_steps()` — prints the practical procedure in the order given in the manual.
- `mytools.practName_theory()` — prints stepwise theory explaining the concepts used in the practical.

`mytools.getpract()` prints all function names grouped by practical in directly copyable form.

## Practical index and examples

### 1. Text generation and sentiment analysis — `textgenSentiment`

```python
mytools.textgenSentiment()
mytools.textgenSentiment_pseudo()
mytools.textgenSentiment_steps()
mytools.textgenSentiment_theory()
```

Uses GPT-2 to generate text and DistilBERT to classify sentiment and visualize class confidence scores.

### 2. Basic prompt engineering — `promptEngGPT`

```python
mytools.promptEngGPT()
mytools.promptEngGPT_pseudo()
mytools.promptEngGPT_steps()
mytools.promptEngGPT_theory()
```

Loads DistilGPT-2, tokenizes a basic prompt, generates a continuation and decodes the output.

### 3. Chain-of-Thought and role-based prompting with Gemini — `COTgeminiAPI`

```python
mytools.COTgeminiAPI()
mytools.COTgeminiAPI_pseudo()
mytools.COTgeminiAPI_steps()
mytools.COTgeminiAPI_theory()
```

Uses the Gemini API to compare basic, step-by-step and role-based prompts and collect manual ratings/comments.

### 4. Variational Autoencoder — `VAE`

```python
mytools.VAE()
mytools.VAE_pseudo()
mytools.VAE_steps()
mytools.VAE_theory()
```

Builds and trains a PyTorch VAE on MNIST and compares original and reconstructed digits.

### 5. Generative Adversarial Network — `GAN`

```python
mytools.GAN()
mytools.GAN_pseudo()
mytools.GAN_steps()
mytools.GAN_theory()
```

Builds a DCGAN-style generator, feeds it random noise and visualizes 32 generated samples. As in the manual, this generator is not trained, so its output is not expected to be meaningful.

### 6. Stable Diffusion — `stableDiffusion`

```python
mytools.stableDiffusion()
mytools.stableDiffusion_pseudo()
mytools.stableDiffusion_steps()
mytools.stableDiffusion_theory()
```

Loads Stable Diffusion v1.5 and generates images from prompts, including a comparison of cartoon and realistic styles.

### 7. LoRA fine-tuning of DistilBERT — `LoRABERT`

```python
mytools.LoRABERT()
mytools.LoRABERT_pseudo()
mytools.LoRABERT_steps()
mytools.LoRABERT_theory()
```

Applies LoRA to selected DistilBERT attention layers for a small sentiment-classification dataset.

### 8. LangChain chatbot — `Langchain`

```python
mytools.Langchain()
mytools.Langchain_pseudo()
mytools.Langchain_steps()
mytools.Langchain_theory()
```

Connects a quantized LLaMA-2 text-generation pipeline to LangChain using a prompt template and interactive chat loop.

### 9. Gradio deployment and FID evaluation — `deployGradio`

```python
mytools.deployGradio()
mytools.deployGradio_pseudo()
mytools.deployGradio_steps()
mytools.deployGradio_theory()
```

Deploys Stable Diffusion through Gradio with a safety check and compares generated images with real images using FID.

## List all functions

```python
mytools.getpract()
```

The output is grouped by practical and prints calls such as `mytools.textgenSentiment()` so they can be copied directly.

## Important notes

- The library functions only print reference code; they do not install dependencies, download models, access APIs, train models or launch interfaces.
- Run the printed practical code in a notebook/runtime with the required packages, compute resources and model access.
- Practical 3 requires a Gemini API key. Practical 7 requires a Hugging Face token and access to the gated LLaMA-2 repository. Practicals 4–6 and 9 may benefit from a GPU.
- The GAN practical follows the manual's untrained-generator demonstration. It does not include discriminator training or trained weights.
- The Gradio practical uses `share=True`; keep the notebook session running while the temporary share link is in use.
- FID from a very small generated sample is not a reliable quality estimate; the manual itself notes this limitation.

## License

Educational reference project. Add a license file if you intend to distribute the repository publicly.
