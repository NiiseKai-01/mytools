"""Generative AI lab practical reference library."""

from .functions import (
    textgenSentiment, textgenSentiment_pseudo, textgenSentiment_steps, textgenSentiment_theory,
    promptEngGPT, promptEngGPT_pseudo, promptEngGPT_steps, promptEngGPT_theory,
    COTgeminiAPI, COTgeminiAPI_pseudo, COTgeminiAPI_steps, COTgeminiAPI_theory,
    VAE, VAE_pseudo, VAE_steps, VAE_theory,
    GAN, GAN_pseudo, GAN_steps, GAN_theory,
    stableDiffusion, stableDiffusion_pseudo, stableDiffusion_steps, stableDiffusion_theory,
    LoRABERT, LoRABERT_pseudo, LoRABERT_steps, LoRABERT_theory,
    Langchain, Langchain_pseudo, Langchain_steps, Langchain_theory,
    deployGradio, deployGradio_pseudo, deployGradio_steps, deployGradio_theory,
    getpract,
)

__all__ = [
    "textgenSentiment", "textgenSentiment_pseudo", "textgenSentiment_steps", "textgenSentiment_theory",
    "promptEngGPT", "promptEngGPT_pseudo", "promptEngGPT_steps", "promptEngGPT_theory",
    "COTgeminiAPI", "COTgeminiAPI_pseudo", "COTgeminiAPI_steps", "COTgeminiAPI_theory",
    "VAE", "VAE_pseudo", "VAE_steps", "VAE_theory",
    "GAN", "GAN_pseudo", "GAN_steps", "GAN_theory",
    "stableDiffusion", "stableDiffusion_pseudo", "stableDiffusion_steps", "stableDiffusion_theory",
    "LoRABERT", "LoRABERT_pseudo", "LoRABERT_steps", "LoRABERT_theory",
    "Langchain", "Langchain_pseudo", "Langchain_steps", "Langchain_theory",
    "deployGradio", "deployGradio_pseudo", "deployGradio_steps", "deployGradio_theory",
    "getpract",
]
