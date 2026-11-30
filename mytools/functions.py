"""Printable practical reference code for the Generative AI lab manual."""


def _print_code(code):
    print(code.strip())


def _print_pseudocode(title, lines):
    print(f"{title} - PSEUDOCODE")
    print("START")
    for number, line in enumerate(lines, 1):
        print(f"{number}. {line}")
    print("STOP")


def _print_steps(title, lines):
    print(f"{title} - PROCEDURE")
    for number, line in enumerate(lines, 1):
        print(f"{number}. {line}")


def _print_theory(title, sections):
    print(f"{title} - STEPWISE THEORY")
    for number, (heading, explanation) in enumerate(sections, 1):
        print(f"\n{number}. {heading}\n   {explanation}")


# ---------------------------------------------------------------------------
# Practical 1: GPT-2 text generation and DistilBERT sentiment classification
# ---------------------------------------------------------------------------

def textgenSentiment():
    """Print the GPT-2 text generation and DistilBERT sentiment practical code."""
    _print_code(r'''
# Install the required libraries in a notebook if they are not already installed.
# !pip install transformers torch matplotlib

# Import PyTorch, plotting tools, and Hugging Face model utilities.
import torch
import matplotlib.pyplot as plt
from transformers import GPT2LMHeadModel, GPT2Tokenizer, pipeline

# Load the GPT-2 tokenizer and language model.
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# Tokenize the prompt and generate a continuation with sampling.
prompt = "Artificial Intelligence is transforming the world because"
inputs = tokenizer(prompt, return_tensors="pt")
with torch.no_grad():
    outputs = model.generate(
        inputs["input_ids"], max_new_tokens=50,
        num_return_sequences=1, do_sample=True,
        temperature=0.8, top_k=50,
        pad_token_id=tokenizer.eos_token_id
    )
generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print("Input Prompt:", prompt)
print("Generated Text:", generated_text)

# Load the pre-trained DistilBERT sentiment-analysis pipeline.
classifier = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

# Classify one positive and one negative sample sentence.
sentences = [
    "Artificial Intelligence is amazing and useful.",
    "This technology is disappointing and harmful."
]
results = classifier(sentences)
for sentence, result in zip(sentences, results):
    print("Input:", sentence)
    print("Sentiment:", result["label"])
    print("Confidence:", result["score"])

# Obtain both class probabilities for the first sentence and plot them.
classification_results = classifier(sentences, top_k=None)
labels = [item["label"] for item in classification_results[0]]
scores = [item["score"] for item in classification_results[0]]
plt.figure(figsize=(10, 5))
plt.bar(labels, scores, width=0.5)
plt.title("Discriminative Model - Sentiment Classification")
plt.xlabel("Sentiment Categories")
plt.ylabel("Confidence Score")
plt.ylim(0, 1)
plt.grid(axis="y", alpha=0.3)
plt.show()

# Display the generative and discriminative model outputs together.
print("GENERATIVE MODEL (GPT-2):", generated_text)
print("DISCRIMINATIVE MODEL OUTPUT:")
for sentence, result in zip(sentences, results):
    print(sentence, "->", result["label"])
''')


def textgenSentiment_pseudo():
    _print_pseudocode("Practical 1 - GPT-2 and Sentiment Analysis", [
        "Import PyTorch, Matplotlib and Hugging Face Transformers.",
        "Load the GPT-2 tokenizer and pre-trained model.",
        "Set the padding token and tokenize the input prompt.",
        "Generate new text using sampling, temperature and top-k settings.",
        "Decode and display the generated text.",
        "Load the pre-trained DistilBERT sentiment-analysis pipeline.",
        "Classify positive and negative sample sentences and print confidence scores.",
        "Extract class probabilities and plot them as a bar chart.",
        "Display the generative and discriminative outputs together."
    ])


def textgenSentiment_steps():
    _print_steps("Practical 1 - GPT-2 and Sentiment Analysis", [
        "Open Google Colab and install transformers, torch and matplotlib.",
        "Import torch, matplotlib.pyplot, GPT2LMHeadModel, GPT2Tokenizer and pipeline.",
        "Load the pre-trained GPT-2 tokenizer and model using from_pretrained(), then set the padding token to the end-of-sequence token.",
        "Tokenize the prompt 'Artificial Intelligence is transforming the world because' and generate 50 new tokens with do_sample=True, temperature=0.8 and top_k=50.",
        "Decode the generated tokens and print the prompt and generated text.",
        "Load the DistilBERT sentiment pipeline and classify one positive and one negative sentence.",
        "Print each sentence, sentiment label and confidence score.",
        "Request both class probabilities with top_k=None and draw a bar chart using plt.bar().",
        "Display both model outputs, capture the output and note the observations."
    ])


def textgenSentiment_theory():
    _print_theory("Practical 1 - GPT-2 and Sentiment Analysis", [
        ("Generative model", "A generative model learns patterns in training data and produces new content. GPT-2 predicts the next token repeatedly to continue a supplied text prompt."),
        ("Tokenization", "A tokenizer converts text into token IDs that the language model can process. Decoding converts generated token IDs back into readable text."),
        ("Autoregressive generation", "GPT-2 generates one token at a time, appending each prediction to the context before predicting the next token."),
        ("Sampling controls", "do_sample enables sampling; temperature adjusts randomness; top_k restricts each next-token choice to the k most likely tokens."),
        ("Discriminative model", "DistilBERT sentiment analysis assigns an input sentence to learned sentiment classes rather than generating a new passage."),
        ("Confidence and comparison", "The pipeline returns a class label and score. A bar chart visualizes class probabilities and helps contrast text generation with classification.")
    ])


# ---------------------------------------------------------------------------
# Practical 2: Basic prompt engineering with DistilGPT-2
# ---------------------------------------------------------------------------

def promptEngGPT():
    """Print the basic prompt-engineering practical code."""
    _print_code(r'''
# Install the required libraries in a notebook if needed.
# !pip install transformers torch

# Import the tokenizer and causal language-model classes.
from transformers import AutoTokenizer, AutoModelForCausalLM

# Load the pre-trained DistilGPT-2 tokenizer and model.
model_name = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
print("Model loaded successfully!")

# Convert a prompt into tokens, generate a continuation, and decode it.
def generate_text(prompt, max_length=100, temperature=0.7):
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_length=max_length,
        do_sample=True,
        temperature=temperature,
        pad_token_id=tokenizer.eos_token_id
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# Run the basic prompt and display the result.
prompt1 = "Artificial intelligence is"
result1 = generate_text(prompt1)
print("Prompt:")
print(prompt1)
print("Generated Text:")
print(result1)
''')


def promptEngGPT_pseudo():
    _print_pseudocode("Practical 2 - Basic Prompt Engineering", [
        "Import AutoTokenizer and AutoModelForCausalLM.",
        "Load the pre-trained DistilGPT-2 tokenizer and model.",
        "Define a function that accepts a prompt, maximum length and temperature.",
        "Tokenize the prompt and pass the tokens to model.generate().",
        "Generate sampled text and decode the output tokens.",
        "Call the function with 'Artificial intelligence is'.",
        "Print the prompt and generated continuation."
    ])


def promptEngGPT_steps():
    _print_steps("Practical 2 - Basic Prompt Engineering", [
        "Open Google Colab and install transformers and torch.",
        "Import AutoTokenizer and AutoModelForCausalLM.",
        "Load the pre-trained DistilGPT-2 tokenizer and model using from_pretrained().",
        "Create generate_text() to convert the prompt into tokens using the tokenizer.",
        "Generate text with model.generate(), max_length=100, do_sample=True and temperature=0.7.",
        "Convert the generated tokens into text using tokenizer.decode().",
        "Pass the basic prompt 'Artificial intelligence is' and print the prompt and generated text.",
        "Capture the output and note the observations."
    ])


def promptEngGPT_theory():
    _print_theory("Practical 2 - Basic Prompt Engineering", [
        ("Prompt engineering", "Prompt engineering is the process of wording and structuring an input so a generative model is more likely to produce a relevant response."),
        ("Causal language model", "DistilGPT-2 is an autoregressive language model. It predicts the next token based on the preceding tokens."),
        ("Prompt tokenization", "The tokenizer maps the input sentence to token IDs and creates the tensor representation expected by the model."),
        ("Text generation", "model.generate() repeatedly predicts tokens until the length limit or a stopping token is reached."),
        ("Temperature", "Temperature changes the sharpness of the token probability distribution. Lower values tend to be more predictable; higher values increase variation."),
        ("Decoding", "The tokenizer converts the generated token IDs back to readable text. The prompt provides context and influences the continuation.")
    ])


# ---------------------------------------------------------------------------
# Practical 3: Chain-of-Thought and role-based prompting with Gemini API
# ---------------------------------------------------------------------------

def COTgeminiAPI():
    """Print the Gemini API prompting and manual evaluation practical code."""
    _print_code(r'''
# Install the Gemini SDK in a notebook if needed.
# !pip install -q google-genai

# Import the Gemini SDK and secure API-key input helper.
from google import genai
from getpass import getpass
import time

# Read the API key without displaying it and create the Gemini client.
api_key = getpass("Enter your Gemini API Key: ")
client = genai.Client(api_key=api_key)
print("Gemini AI Connected Successfully!")

# Store examples of basic, step-by-step and role-based prompts.
prompts = {
    1: "What is Artificial Intelligence?",
    2: "Explain how Artificial Intelligence is used in education. Give three examples.",
    3: "A student has 5 books, buys 3 and gives 2 away. How many remain?",
    4: "Solve step by step: A student has 15 books, buys 8 and gives 4 away. How many remain?",
    5: "Solve step by step: A 20% discount is applied to a ₹1,500 laptop bag, then ₹100 delivery is added. Find the final amount.",
    6: "You are a friendly mathematics teacher. Explain the 20% discount on a ₹1,500 bag plus ₹100 delivery to a beginner.",
    7: "Act as an experienced mathematics teacher. Solve the laptop-bag discount problem step by step and explain each calculation.",
    8: "A ₹1,500 laptop bag has a 20% discount and ₹100 delivery charge. Clearly state the final amount.",
    9: "Act as a computer science teacher. Explain three uses of AI in education to a first-year student.",
    10: "Explain in steps how AI can predict student performance, from data collection to prediction.",
    11: "As a teacher, explain how AI predicts student performance: data, preparation, learning, prediction, example and one limitation."
}
print("Total Prompts:", len(prompts))

# Select the Gemini Flash model used in the lab manual.
MODEL = "gemini-3.1-flash-lite"

# Send prompts to Gemini and retry temporary 503/unavailable errors.
def generate_response(prompt):
    for attempt in range(5):
        try:
            response = client.models.generate_content(model=MODEL, contents=prompt)
            return response.text
        except Exception as error:
            message = str(error)
            if "503" in message or "UNAVAILABLE" in message:
                wait = 5 * (2 ** attempt)
                print(f"Server busy. Retrying in {wait} seconds...")
                time.sleep(wait)
            else:
                print("Error:", message)
                return "Response generation failed."
    return "Server busy. Please try again later."

# Generate and display a response for every stored prompt.
responses = {}
for number, prompt in prompts.items():
    print("\nQUESTION", number)
    answer = generate_response(prompt)
    responses[number] = answer
    print(answer)

# Compare three prompt styles on the same discount problem.
question = (
    "A shop offers a 20% discount on a ₹1,500 laptop bag. "
    "After the discount, an additional ₹100 delivery charge is added. What is the final amount?"
)
basic_prompt = question
cot_prompt = "Solve this problem step by step. Show the important calculations and final answer.\n" + question
role_prompt = "Act as an experienced mathematics teacher. Explain this to a beginner using simple language and show calculations.\n" + question

techniques = {
    "Basic Prompting": basic_prompt,
    "Step-by-Step Prompting": cot_prompt,
    "Role-Based Prompting": role_prompt
}
comparison = {}
for name, prompt in techniques.items():
    print("\n", name)
    comparison[name] = generate_response(prompt)
    print(comparison[name])

# Collect a manual rating and comment for each response.
evaluation = {}
for number, answer in responses.items():
    print("\nQuestion:", number)
    print("AI Response:", answer)
    rating = input("Rate this answer (1 to 5): ")
    comment = input("Enter your evaluation/comment: ")
    evaluation[number] = {"Rating": rating, "Comment": comment}

# Print the manual evaluation report.
print("\nMANUAL EVALUATION REPORT")
for number, result in evaluation.items():
    print("Question:", number, "Rating:", result["Rating"], "/ 5")
    print("Comment:", result["Comment"])
''')


def COTgeminiAPI_pseudo():
    _print_pseudocode("Practical 3 - Gemini Prompt Techniques", [
        "Install google-genai and import genai and getpass.",
        "Securely read the Gemini API key and create a client.",
        "Prepare a dictionary containing basic, step-by-step and role-based prompts.",
        "Select the Gemini Flash model and define a response function with retry handling.",
        "Generate and print responses for all prompts.",
        "Create basic, Chain-of-Thought and role-based versions of one maths problem.",
        "Generate and compare the three responses.",
        "Ask the user to rate responses and enter comments.",
        "Print the manual evaluation report."
    ])


def COTgeminiAPI_steps():
    _print_steps("Practical 3 - Gemini Prompt Techniques", [
        "Open Google Colab and install google-genai.",
        "Import genai and getpass, enter the Gemini API key securely and connect using genai.Client().",
        "Create a dictionary of 11 basic, step-by-step and role-based prompts and print the prompt count.",
        "List available Gemini Flash models and select gemini-3.1-flash-lite.",
        "Define generate_response() to send a prompt and retry with longer waits for server error 503.",
        "Generate and print responses for all 11 prompts.",
        "Create basic, Chain-of-Thought and role-based prompts for the laptop-bag discount problem and compare their responses.",
        "Rate each response from 1 to 5 and enter a comment using input().",
        "Print the manual evaluation report and note the observations."
    ])


def COTgeminiAPI_theory():
    _print_theory("Practical 3 - Gemini Prompt Techniques", [
        ("Prompt design", "A prompt is the instruction or context supplied to a generative model. Clear wording and constraints help shape the response."),
        ("Basic prompting", "A basic prompt states the question directly without specifying a detailed reasoning format or persona."),
        ("Step-by-step prompting", "This technique asks the model to organize its answer into intermediate steps and calculations, making the explanation easier to inspect."),
        ("Role-based prompting", "A role instruction gives the model a perspective, such as an experienced teacher, and can influence tone, vocabulary and level of explanation."),
        ("Gemini API", "The google-genai client sends prompt content to a selected Gemini model and returns the generated response."),
        ("Retry handling", "Temporary service-unavailable errors can be retried after increasing delays. This is a form of exponential backoff."),
        ("Manual evaluation", "Ratings and comments provide a human assessment of correctness, clarity and usefulness. They are qualitative observations, not an automatic benchmark.")
    ])


# ---------------------------------------------------------------------------
# Practical 4: Variational Autoencoder on MNIST
# ---------------------------------------------------------------------------

def VAE():
    """Print the VAE training and reconstruction practical code."""
    _print_code(r'''
# Import PyTorch, dataset utilities and plotting tools.
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Select the available device and prepare MNIST training and test datasets.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
transform = transforms.ToTensor()
train_dataset = datasets.MNIST("./data", train=True, download=True, transform=transform)
test_dataset = datasets.MNIST("./data", train=False, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

# Display ten sample MNIST digits with their labels.
images, labels = next(iter(train_loader))
plt.figure(figsize=(10, 4))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(images[i].squeeze(), cmap="gray")
    plt.title(f"Digit: {labels[i].item()}")
    plt.axis("off")
plt.tight_layout()
plt.show()

# Define the encoder, latent distribution, reparameterization and decoder.
class VAE(nn.Module):
    def __init__(self, latent_dim=20):
        super().__init__()
        self.fc1 = nn.Linear(784, 400)
        self.fc_mu = nn.Linear(400, latent_dim)
        self.fc_logvar = nn.Linear(400, latent_dim)
        self.fc3 = nn.Linear(latent_dim, 400)
        self.fc4 = nn.Linear(400, 784)

    def encode(self, x):
        hidden = torch.relu(self.fc1(x))
        return self.fc_mu(hidden), self.fc_logvar(hidden)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)
        return mu + epsilon * std

    def decode(self, z):
        hidden = torch.relu(self.fc3(z))
        return torch.sigmoid(self.fc4(hidden))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

# Create the VAE and define reconstruction plus KL-divergence loss.
model = VAE(latent_dim=20).to(device)
print(model)
def vae_loss(reconstruction, x, mu, logvar):
    reconstruction_loss = nn.functional.binary_cross_entropy(
        reconstruction, x, reduction="sum"
    )
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return reconstruction_loss + kl_loss

# Train the model with Adam for ten epochs.
optimizer = optim.Adam(model.parameters(), lr=0.001)
for epoch in range(10):
    model.train()
    total_loss = 0
    for batch_images, _ in train_loader:
        batch_images = batch_images.view(-1, 784).to(device)
        optimizer.zero_grad()
        reconstruction, mu, logvar = model(batch_images)
        loss = vae_loss(reconstruction, batch_images, mu, logvar)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    average_loss = total_loss / len(train_loader.dataset)
    print(f"Epoch [{epoch + 1}/10], Loss: {average_loss:.2f}")

# Reconstruct a test batch and compare original and reconstructed digits.
model.eval()
images, labels = next(iter(test_loader))
images = images.to(device)
with torch.no_grad():
    flat_images = images.view(-1, 784)
    reconstruction, mu, logvar = model(flat_images)
    reconstruction = reconstruction.view(-1, 1, 28, 28)

plt.figure(figsize=(12, 5))
for i in range(10):
    plt.subplot(2, 10, i + 1)
    plt.imshow(images[i].cpu().squeeze(), cmap="gray")
    plt.title("Original")
    plt.axis("off")
    plt.subplot(2, 10, i + 11)
    plt.imshow(reconstruction[i].cpu().squeeze(), cmap="gray")
    plt.title("Reconstructed")
    plt.axis("off")
plt.tight_layout()
plt.show()
''')


def VAE_pseudo():
    _print_pseudocode("Practical 4 - Variational Autoencoder", [
        "Import PyTorch, Torchvision, DataLoader and Matplotlib.",
        "Select CPU or GPU and load MNIST training and test datasets.",
        "Create data loaders and display ten sample digits.",
        "Define an encoder that calculates latent mean and log-variance.",
        "Sample a latent vector using the reparameterization trick.",
        "Define a decoder that reconstructs the 28 by 28 image.",
        "Define VAE loss as reconstruction loss plus KL divergence.",
        "Train with Adam for ten epochs and report average loss.",
        "Reconstruct test images and display originals beside reconstructions."
    ])


def VAE_steps():
    _print_steps("Practical 4 - Variational Autoencoder", [
        "Open Google Colab, import the required libraries and check the PyTorch version and GPU availability.",
        "Download the MNIST training and test datasets using datasets.MNIST() with transforms.ToTensor().",
        "Create data loaders with batch size 128 and display ten sample digits with their labels.",
        "Define the VAE encoder (784 to 400), latent mu and logvar layers (20 values), reparameterization step and decoder (20 to 400 to 784).",
        "Create the model with latent dimension 20 and print its structure.",
        "Define VAE loss as binary cross-entropy reconstruction loss plus KL divergence loss.",
        "Train using Adam with learning rate 0.001 for ten epochs and print each epoch's average loss.",
        "Switch to evaluation mode and reconstruct a test batch using torch.no_grad().",
        "Display original and reconstructed digits and note the observations."
    ])


def VAE_theory():
    _print_theory("Practical 4 - Variational Autoencoder", [
        ("Autoencoder concept", "An autoencoder learns to encode input data into a compact representation and decode that representation to reconstruct the input."),
        ("Variational encoder", "A VAE encoder predicts parameters of a probability distribution in latent space, commonly the mean (mu) and log-variance (logvar)."),
        ("Reparameterization", "A latent sample is formed as z = mu + sigma times epsilon, where epsilon is sampled from a standard normal distribution. This permits gradient-based training."),
        ("Decoder", "The decoder maps a sampled latent vector back to the original data space. For MNIST, the output contains 784 values representing a 28 by 28 image."),
        ("Loss function", "The objective combines reconstruction loss, which measures image mismatch, and KL divergence, which encourages the latent distribution to remain close to a standard normal distribution."),
        ("Training and reconstruction", "The model updates its parameters through backpropagation and Adam. Evaluation compares original test digits with reconstructed digits.")
    ])


# ---------------------------------------------------------------------------
# Practical 5: DCGAN-style generator exploration
# ---------------------------------------------------------------------------

def GAN():
    """Print the DCGAN generator exploration practical code."""
    _print_code(r'''
# Import PyTorch neural-network layers and Matplotlib.
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# Select the available compute device.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define a DCGAN-style generator that upsamples a noise vector to an image.
class Generator(nn.Module):
    def __init__(self, z_dim, img_channels, features_g):
        super().__init__()
        self.gen = nn.Sequential(
            nn.ConvTranspose2d(z_dim, features_g * 8, 4, 1, 0),
            nn.BatchNorm2d(features_g * 8), nn.ReLU(),
            nn.ConvTranspose2d(features_g * 8, features_g * 4, 4, 2, 1),
            nn.BatchNorm2d(features_g * 4), nn.ReLU(),
            nn.ConvTranspose2d(features_g * 4, features_g * 2, 4, 2, 1),
            nn.BatchNorm2d(features_g * 2), nn.ReLU(),
            nn.ConvTranspose2d(features_g * 2, features_g, 4, 2, 1),
            nn.BatchNorm2d(features_g), nn.ReLU(),
            nn.ConvTranspose2d(features_g, img_channels, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, x):
        return self.gen(x)

# Create a generator with a 100-dimensional input noise vector.
z_dim = 100
img_channels = 3
features_g = 64
generator = Generator(z_dim, img_channels, features_g).to(device)
print("Generator created successfully.")

# Create 32 random noise vectors and pass them through the generator.
num_images = 32
noise = torch.randn(num_images, z_dim, 1, 1, device=device)
print("Noise shape:", noise.shape)
generator.eval()
with torch.no_grad():
    generated_images = generator(noise)
print("Generated image tensor shape:", generated_images.shape)

# Move images to CPU and display them in an 8 by 4 grid.
generated_images = generated_images.cpu()
plt.figure(figsize=(10, 10))
for i in range(32):
    plt.subplot(8, 4, i + 1)
    image = generated_images[i].permute(1, 2, 0)
    plt.imshow(image)
    plt.axis("off")
plt.tight_layout()
plt.show()
''')


def GAN_pseudo():
    _print_pseudocode("Practical 5 - DCGAN Generator", [
        "Import PyTorch, neural-network layers and Matplotlib.",
        "Select the available CPU or GPU device.",
        "Define a Generator class using transposed convolutions, batch normalization, ReLU and Tanh.",
        "Set latent dimension to 100, image channels to 3 and generator features to 64.",
        "Create the generator and 32 random noise tensors.",
        "Pass the noise through the generator without calculating gradients.",
        "Print the generated tensor shape.",
        "Move generated images to CPU and display them in an 8 by 4 grid."
    ])


def GAN_steps():
    _print_steps("Practical 5 - DCGAN Generator", [
        "Open Google Colab, import torch, torch.nn and matplotlib.pyplot, and check the PyTorch version and device.",
        "Define a DCGAN Generator using ConvTranspose2d, BatchNorm2d and ReLU layers with a final Tanh layer to produce a 64 by 64 colour image.",
        "Set z_dim=100, img_channels=3 and features_g=64, then create the generator.",
        "Create 32 random noise vectors of shape (32, 100, 1, 1) using torch.randn().",
        "Switch the generator to evaluation mode and generate images inside torch.no_grad(); print the output tensor shape.",
        "Move images to CPU, rearrange channels using permute() and display 32 images in an 8 by 4 grid.",
        "Capture the outputs and note the observations."
    ])


def GAN_theory():
    _print_theory("Practical 5 - DCGAN Generator", [
        ("GAN architecture", "A Generative Adversarial Network normally contains a generator and a discriminator trained in opposition. The generator creates samples and the discriminator distinguishes generated samples from real data."),
        ("Generator input", "The generator receives a random latent noise vector. Different noise vectors can produce different outputs after the generator has learned the data distribution."),
        ("Transposed convolution", "ConvTranspose2d layers increase spatial dimensions. A sequence of these layers expands a small latent tensor into a larger image."),
        ("Normalization and activation", "BatchNorm2d helps stabilize intermediate activations, ReLU adds non-linearity, and Tanh maps final pixel values to the range -1 to 1."),
        ("Inference", "The model is placed in evaluation mode and generated under torch.no_grad() to avoid gradient tracking during sample creation."),
        ("Important limitation in this experiment", "The manual creates the generator but does not train it or load pre-trained weights. Its output is therefore random and is not expected to contain meaningful images.")
    ])


# ---------------------------------------------------------------------------
# Practical 6: Stable Diffusion text-to-image generation
# ---------------------------------------------------------------------------

def stableDiffusion():
    """Print the Stable Diffusion text-to-image practical code."""
    _print_code(r'''
# Install Diffusers dependencies in a notebook if needed.
# !pip install -q diffusers transformers accelerate safetensors

# Import PyTorch, the Stable Diffusion pipeline and image display helper.
import torch
from diffusers import StableDiffusionPipeline
from IPython.display import display

# Select GPU when available and choose a compatible floating-point type.
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32
model_id = "stable-diffusion-v1-5/stable-diffusion-v1-5"

# Load the pre-trained Stable Diffusion v1.5 pipeline.
pipe = StableDiffusionPipeline.from_pretrained(
    model_id, torch_dtype=dtype, use_safetensors=True
)
pipe.to(device)
print("Stable Diffusion model loaded successfully!")

# Generate and save the first image from a text prompt.
prompt = "A cute small robot reading a book in a library, digital art"
image = pipe(prompt, num_inference_steps=25, guidance_scale=7.5).images[0]
display(image)
image.save("practical6_robot.png")
print("Image size:", image.size)

# Generate further examples to observe how subjects and styles affect output.
prompts = [
    "A peaceful green garden with colorful flowers, a small wooden bench, morning sunlight, digital art",
    "A cute orange cat sitting under a tree, cartoon illustration, bright colors",
    "A realistic mountain landscape with a lake, snow-covered peaks, morning sunlight, nature photography",
    "A peaceful village beside a river, watercolor painting, soft pastel colors",
    "A futuristic university campus with green gardens, students, modern buildings, digital art",
    "A cute baby elephant playing in a green meadow, 3D cartoon style, soft lighting",
    "A golden retriever puppy playing on green grass, realistic fur texture, morning sunlight",
    "A beautiful little house surrounded by colourful flowers and trees, watercolor painting"
]
for index, prompt_text in enumerate(prompts, start=2):
    generated = pipe(
        prompt_text, num_inference_steps=25, guidance_scale=7.5
    ).images[0]
    display(generated)
    generated.save(f"practical6_image_{index}.png")

# Compare the same flower-garden subject in two different visual styles.
prompt_A = "A beautiful flower garden, cartoon illustration"
prompt_B = "A beautiful flower garden, realistic photography"
image_A = pipe(prompt_A, num_inference_steps=25, guidance_scale=7.5).images[0]
image_B = pipe(prompt_B, num_inference_steps=25, guidance_scale=7.5).images[0]
display(image_A)
display(image_B)
''')


def stableDiffusion_pseudo():
    _print_pseudocode("Practical 6 - Stable Diffusion", [
        "Check whether a GPU is available and select the device and data type.",
        "Import StableDiffusionPipeline and image display utilities.",
        "Load the pre-trained Stable Diffusion v1.5 model and move it to the device.",
        "Write a text prompt describing the desired image.",
        "Generate an image using 25 inference steps and guidance scale 7.5.",
        "Display and save the generated image.",
        "Repeat generation for prompts with different subjects and styles.",
        "Generate the same subject with cartoon and realistic styles and compare the results."
    ])


def stableDiffusion_steps():
    _print_steps("Practical 6 - Stable Diffusion", [
        "Open Google Colab, select a GPU runtime and check GPU availability.",
        "Install diffusers, transformers, accelerate and safetensors.",
        "Import torch, StableDiffusionPipeline and display from IPython.display.",
        "Load the pre-trained Stable Diffusion v1.5 pipeline with float16 precision and move it to the GPU.",
        "Use the first prompt about a small robot reading a book in a library; generate with 25 inference steps and guidance scale 7.5, display and save it.",
        "Repeat generation for eight more prompts covering a garden, cat, mountain, village, campus, elephant, puppy and house.",
        "Compare two prompts with the same subject but different styles: cartoon illustration and realistic photography.",
        "Capture the generated images and note the observations."
    ])


def stableDiffusion_theory():
    _print_theory("Practical 6 - Stable Diffusion", [
        ("Diffusion model", "A diffusion model learns to generate data by learning to reverse a gradual noising process. During generation it starts from random noise and iteratively denoises it."),
        ("Text conditioning", "A text encoder converts the prompt into conditioning information. The denoising process uses this information to guide the image toward the described subject and style."),
        ("Stable Diffusion pipeline", "The Diffusers pipeline coordinates text encoding, latent denoising and decoding the final latent representation into an image."),
        ("Inference steps", "The number of inference steps controls how many denoising updates are performed. More steps can increase computation time and may affect image quality."),
        ("Guidance scale", "Guidance scale controls how strongly generation is conditioned on the prompt. The manual uses a value of 7.5."),
        ("Prompt wording", "Subject, setting, lighting and style terms influence the generated image. Comparing prompts with the same subject but different styles demonstrates this effect."),
        ("GPU and precision", "A GPU accelerates the matrix operations used in diffusion. float16 can reduce memory use on supported GPUs; float32 is used for CPU compatibility in the reference code.")
    ])


# ---------------------------------------------------------------------------
# Practical 7: DistilBERT fine-tuning with LoRA
# ---------------------------------------------------------------------------

def LoRABERT():
    """Print the DistilBERT and LoRA fine-tuning practical code."""
    _print_code(r'''
# Install the required Hugging Face and PEFT libraries in a notebook if needed.
# !pip install -q transformers datasets peft accelerate

# Import PyTorch, Dataset, Transformers training utilities and PEFT.
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, DataCollatorWithPadding
)
from peft import LoraConfig, TaskType, get_peft_model

# Prepare a small labelled dataset containing positive and negative sentences.
texts = [
    "The teaching was excellent and very helpful",
    "I really enjoyed this lecture",
    "The explanation was clear and simple",
    "This was a wonderful learning experience",
    "The lecture was confusing and boring",
    "I did not understand the explanation",
    "The session was disappointing",
    "The teaching was not helpful"
]
labels = [1, 1, 1, 1, 0, 0, 0, 0]
dataset = Dataset.from_dict({"text": texts, "label": labels})

# Load the DistilBERT tokenizer and tokenize each text sample.
model_name = "distilbert/distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
def tokenize_function(batch):
    return tokenizer(batch["text"], truncation=True)
tokenized_dataset = dataset.map(tokenize_function, batched=True)

# Load DistilBERT for two-class sequence classification.
model = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=2
)

# Configure LoRA for the query and value projection layers.
lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=4,
    lora_alpha=8,
    lora_dropout=0.1,
    target_modules=["q_lin", "v_lin"],
    modules_to_save=["pre_classifier", "classifier"]
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Prepare training columns, padding collator and training configuration.
train_dataset = tokenized_dataset.remove_columns(["text"])
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=16,
    num_train_epochs=5,
    learning_rate=2e-4,
    logging_steps=1,
    save_strategy="no",
    report_to="none",
    seed=42
)

# Fine-tune the model with the Trainer API.
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    data_collator=data_collator
)
trainer.train()

# Predict sentiment for two new sentences.
model.eval()
test_texts = [
    "The teacher explained everything clearly",
    "The lecture was disappointing"
]
inputs = tokenizer(
    text=test_texts, padding=True, truncation=True, return_tensors="pt"
)
device = next(model.parameters()).device
inputs = {key: value.to(device) for key, value in inputs.items()}
with torch.no_grad():
    outputs = model(**inputs)
    predictions = torch.argmax(outputs.logits, dim=1).tolist()
for text, prediction in zip(test_texts, predictions):
    sentiment = "Positive" if prediction == 1 else "Negative"
    print(f"Text: {text}")
    print(f"Prediction: {sentiment} ({prediction})\n")
''')


def LoRABERT_pseudo():
    _print_pseudocode("Practical 7 - LoRA Fine-Tuning of DistilBERT", [
        "Install Transformers, Datasets, PEFT and Accelerate.",
        "Create eight teaching-related text samples with positive and negative labels.",
        "Load the DistilBERT tokenizer and tokenize the dataset.",
        "Load DistilBERT for two-class sequence classification.",
        "Create a LoRA configuration for selected attention layers and apply it to the model.",
        "Print the trainable parameter count.",
        "Prepare the dataset, data collator and training arguments.",
        "Fine-tune the model using Trainer.",
        "Run predictions on two new sentences and print their sentiment labels."
    ])


def LoRABERT_steps():
    _print_steps("Practical 7 - LoRA Fine-Tuning of DistilBERT", [
        "Open Google Colab and install transformers, datasets, peft and accelerate.",
        "Import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, DataCollatorWithPadding and the required PEFT classes.",
        "Create eight teaching-related sentences (four positive and four negative) with labels 1 and 0 using Dataset.from_dict().",
        "Load the DistilBERT tokenizer, tokenize the dataset using dataset.map() and display the first tokenized sample.",
        "Load the pre-trained distilbert-base-uncased model for sequence classification with two labels.",
        "Configure LoRA with r=4, lora_alpha=8 and lora_dropout=0.1 for q_lin and v_lin; apply it and print trainable parameters.",
        "Prepare the training dataset and data collator; set batch size 16, five epochs and learning rate 2e-4.",
        "Fine-tune the model using Trainer and trainer.train().",
        "Test two new sentences, print predicted sentiments, capture outputs and note observations."
    ])


def LoRABERT_theory():
    _print_theory("Practical 7 - LoRA Fine-Tuning of DistilBERT", [
        ("Transfer learning", "A pre-trained language model has already learned general language representations. Fine-tuning adapts those representations to a specific task such as sentiment classification."),
        ("Sequence classification", "DistilBERT converts tokenized text into contextual representations and a classification head maps the representation to class scores."),
        ("Parameter-efficient fine-tuning", "PEFT methods adapt a large model while keeping most of its original parameters frozen, reducing the number of parameters that need updating."),
        ("LoRA principle", "Low-Rank Adaptation represents a weight update using a product of smaller low-rank matrices. These trainable matrices are added to selected model layers while the base weights remain frozen."),
        ("LoRA configuration", "The rank r controls the low-rank update size; lora_alpha scales the update; lora_dropout regularizes the adapter. The manual targets DistilBERT q_lin and v_lin attention projections."),
        ("Training", "The Trainer uses labelled examples, a padding collator and training arguments to optimize the trainable parameters."),
        ("Inference and limitation", "The fine-tuned model predicts labels for new sentences. The manual uses only eight training examples, so it demonstrates the workflow rather than establishing strong generalization performance.")
    ])


# ---------------------------------------------------------------------------
# Practical 8: LLaMA-2 chatbot with LangChain
# ---------------------------------------------------------------------------

def Langchain():
    """Print the LLaMA-2 and LangChain chatbot practical code."""
    _print_code(r'''
# Install the required libraries in a notebook if needed.
# !pip install -q transformers accelerate bitsandbytes langchain langchain-core langchain-huggingface huggingface_hub

# Import secure token input and Hugging Face authentication utilities.
from huggingface_hub import login
from getpass import getpass
import torch

# Authenticate with a Hugging Face token that has access to the model.
hf_token = getpass("Enter your Hugging Face token: ")
login(token=hf_token)

# Configure 4-bit quantization and load the LLaMA-2 tokenizer and model.
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, pipeline
model_id = "meta-llama/Llama-2-7b-chat-hf"
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=quantization_config,
    device_map="auto"
)
print("Llama-2 model and tokenizer loaded successfully")

# Create a text-generation pipeline and connect it to LangChain.
text_generator = pipeline(
    "text-generation", model=model, tokenizer=tokenizer,
    max_new_tokens=150, do_sample=True, temperature=0.7,
    return_full_text=False
)
from langchain_huggingface import HuggingFacePipeline
llm = HuggingFacePipeline(pipeline=text_generator)

# Create an instruction-format prompt template and compose the chain.
from langchain_core.prompts import PromptTemplate
prompt_template = PromptTemplate.from_template(
    "<s>[INST] You are a helpful educational assistant. "
    "Answer the following questions in simple language: "
    "{question} [/INST]"
)
chatbot_chain = prompt_template | llm

# Ask an initial question and print the response.
question = "What is Generative AI? Explain with an example"
response = chatbot_chain.invoke({"question": question})
print("User:", question)
print("Chatbot:", response)

# Continue chatting until the user types exit.
print("Welcome to LLaMA-2 Chatbot! Type 'exit' to stop.")
while True:
    question = input("User: ")
    if question.lower() == "exit":
        break
    response = chatbot_chain.invoke({"question": question})
    print("Chatbot:", response)
''')


def Langchain_pseudo():
    _print_pseudocode("Practical 8 - LangChain Chatbot", [
        "Check that a GPU runtime is available.",
        "Install Transformers, Accelerate, BitsAndBytes, LangChain packages and Hugging Face Hub.",
        "Securely enter the Hugging Face token and authenticate.",
        "Configure 4-bit quantization and load the LLaMA-2 tokenizer and model.",
        "Create a text-generation pipeline and wrap it with HuggingFacePipeline.",
        "Create a PromptTemplate using the LLaMA instruction format.",
        "Combine the prompt and language model into a LangChain chain.",
        "Ask an initial question and display the response.",
        "Run a chat loop until the user enters exit."
    ])


def Langchain_steps():
    _print_steps("Practical 8 - LangChain Chatbot", [
        "Open Google Colab, select a GPU runtime and check that the GPU is available.",
        "Install transformers, accelerate, bitsandbytes, langchain, langchain-core, langchain-huggingface and huggingface_hub.",
        "Enter the Hugging Face token securely using getpass() and log in using login().",
        "Configure 4-bit quantization with BitsAndBytesConfig and load the tokenizer and meta-llama/Llama-2-7b-chat-hf model.",
        "Create a Hugging Face text-generation pipeline with max_new_tokens=150 and temperature=0.7.",
        "Connect the pipeline to LangChain using HuggingFacePipeline.",
        "Create a PromptTemplate in LLaMA-2 instruction format with the {question} placeholder.",
        "Create the chain by combining the prompt template and model, then ask 'What is Generative AI? Explain with an example'.",
        "Run an input() chat loop until the user types exit; capture outputs and note observations."
    ])


def Langchain_theory():
    _print_theory("Practical 8 - LangChain Chatbot", [
        ("Large language model", "LLaMA-2 is a pre-trained autoregressive language model that generates text based on preceding context."),
        ("Quantization", "Quantization stores model weights using lower-precision representations. The manual uses 4-bit quantization to reduce GPU memory requirements for a 7-billion-parameter model."),
        ("Hugging Face pipeline", "A text-generation pipeline packages the model and tokenizer with generation settings such as maximum new tokens and temperature."),
        ("LangChain integration", "LangChain provides components for connecting prompts and language models into reusable application workflows."),
        ("Prompt template", "A PromptTemplate defines a reusable prompt structure with variables. Here, {question} is inserted into the LLaMA-2 instruction format."),
        ("Chain composition", "The pipe operator combines the prompt template and language model so that a question is formatted before being passed to the model."),
        ("Interactive chatbot", "A loop repeatedly accepts user questions, invokes the chain and prints the answer until the exit command is entered."),
        ("Generation limit", "max_new_tokens limits the length of generated output. Short limits can cause an answer to stop before a sentence is complete.")
    ])


# ---------------------------------------------------------------------------
# Practical 9: Stable Diffusion deployment with Gradio and FID evaluation
# ---------------------------------------------------------------------------

def deployGradio():
    """Print the Stable Diffusion Gradio deployment and FID evaluation code."""
    _print_code(r'''
# Install the deployment and evaluation dependencies in a notebook if needed.
# !pip install -q diffusers transformers accelerate gradio clean-fid safetensors datasets

# Import PyTorch, Gradio, Diffusers, PIL and file utilities.
import torch
import gradio as gr
from diffusers import StableDiffusionPipeline
import os

# Check the GPU and load Stable Diffusion v1.5 with its safety checker.
print("GPU Available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU Name:", torch.cuda.get_device_name(0))
model_id = "stable-diffusion-v1-5/stable-diffusion-v1-5"
pipe = StableDiffusionPipeline.from_pretrained(
    model_id, torch_dtype=torch.float16
).to("cuda")
if pipe.safety_checker is None:
    raise RuntimeError("Safety checker is not available.")
print("Stable Diffusion model and safety checker loaded.")

# Generate and save a test image.
test_prompt = "A cute orange cat sitting under a tree, cartoon illustration, bright colors"
test_result = pipe(test_prompt, num_inference_steps=25, guidance_scale=7.5)
test_result.images[0].save("generated_cat.png")

# Define generation logic and return a warning if the safety checker flags content.
def generate_image(prompt):
    if not prompt.strip():
        return None, "Please enter a prompt."
    result = pipe(prompt, num_inference_steps=25, guidance_scale=7.5)
    generated_image = result.images[0]
    safety_flags = result.nsfw_content_detected
    if safety_flags and safety_flags[0]:
        return None, "Safety filter detected potentially unsafe content."
    return generated_image, "Image generated successfully!"

# Build and launch the Gradio user interface.
with gr.Blocks() as demo:
    gr.Markdown("# Stable Diffusion Image Generator")
    gr.Markdown("Enter a text prompt to generate an image.")
    prompt_input = gr.Textbox(label="Enter Your Prompt")
    generate_btn = gr.Button("Generate Image")
    output_image = gr.Image(label="Generated Image")
    status = gr.Textbox(label="Status")
    generate_btn.click(
        fn=generate_image,
        inputs=prompt_input,
        outputs=[output_image, status]
    )
demo.launch(share=True)

# Create folders for real and generated image samples.
os.makedirs("real_images", exist_ok=True)
os.makedirs("generated_images", exist_ok=True)

# Download 100 real cat images from the DataCat1k dataset.
from datasets import load_dataset
dataset = load_dataset("debugdll/DataCat1k", split="train")
for i in range(100):
    image = dataset[i]["image"]
    image.save(f"real_images/cat_{i + 1}.jpg")

# Generate five cat images, skipping any result flagged by the safety checker.
prompts = [
    "A realistic orange cat sitting in a garden",
    "A realistic white cat playing with a ball",
    "A realistic black cat sitting near a window",
    "A realistic kitten sleeping on a sofa",
    "A realistic cat sitting under a tree"
]
for i, prompt_text in enumerate(prompts):
    result = pipe(prompt_text, num_inference_steps=25, guidance_scale=7.5)
    flags = result.nsfw_content_detected
    if flags and flags[0]:
        print("Image", i + 1, "blocked by safety checker")
        continue
    result.images[0].save(f"generated_images/image_{i + 1}.png")
    print("Image", i + 1, "generated and saved")

# Calculate FID between the real and generated image folders.
from cleanfid import fid
score = fid.compute_fid("real_images", "generated_images", mode="clean")
print("FID Score:", score)
print("Real Cat Images:", len(os.listdir("real_images")))
print("Generated Cat Images:", len(os.listdir("generated_images")))
print("FID Evaluation Completed!")
''')


def deployGradio_pseudo():
    _print_pseudocode("Practical 9 - Gradio Deployment and FID", [
        "Check GPU availability and install Diffusers, Gradio and evaluation dependencies.",
        "Load Stable Diffusion v1.5 on the GPU and verify that its safety checker is available.",
        "Generate and save a sample image.",
        "Define a function that generates an image and checks the safety flag.",
        "Build a Gradio interface with a prompt input, generate button, image output and status field.",
        "Launch the interface and obtain its share link.",
        "Create folders and download real cat images from DataCat1k.",
        "Generate five cat images and skip any blocked by the safety checker.",
        "Compute FID between the real and generated image folders and print the counts."
    ])


def deployGradio_steps():
    _print_steps("Practical 9 - Gradio Deployment and FID", [
        "Open Google Colab, select a GPU runtime and check that the GPU is available.",
        "Install diffusers, transformers, accelerate, gradio, clean-fid and safetensors, then import them.",
        "Load the pre-trained Stable Diffusion v1.5 pipeline with float16 precision, move it to the GPU and check the safety checker.",
        "Generate a test image of a cute orange cat under a tree using 25 inference steps and guidance scale 7.5, then save it as PNG.",
        "Define generate_image() to generate an image and return a warning instead if nsfw_content_detected flags unsafe content.",
        "Create a Gradio Blocks interface with a prompt textbox, Generate Image button, image output and status box; launch with share=True.",
        "Create real_images and generated_images folders and download 100 real cat images from DataCat1k into real_images.",
        "Generate five cat images from realistic prompts, skip images blocked by the safety checker and save the rest in generated_images.",
        "Calculate FID between the two folders using clean-fid, print image counts, capture outputs and note observations."
    ])


def deployGradio_theory():
    _print_theory("Practical 9 - Gradio Deployment and FID", [
        ("Model deployment", "Deployment makes a trained or pre-trained model accessible through an application interface instead of requiring users to run notebook code directly."),
        ("Stable Diffusion inference", "The Diffusers pipeline accepts a text prompt and generates an image through iterative denoising. The practical uses Stable Diffusion v1.5."),
        ("Safety checker", "The safety checker examines generated output for potentially unsafe content. The application withholds the image and displays a warning when the result is flagged."),
        ("Gradio interface", "Gradio Blocks groups interface components such as a textbox, button, image display and status field. A button event calls the Python generation function."),
        ("Public sharing", "Launching with share=True creates a temporary shareable link to the running interface. The notebook session must remain active for the app to remain available."),
        ("Evaluation dataset", "FID compares feature distributions of real and generated image sets. In the manual, real cat images are downloaded from DataCat1k and generated cat images are stored in separate folders."),
        ("Frechet Inception Distance", "FID measures the distance between feature distributions extracted by an Inception network. Lower scores generally indicate closer distributions, but results depend on sample size and dataset quality."),
        ("Evaluation limitation", "The manual compares 100 real images with only five generated images. Such a small generated sample makes the FID estimate unreliable and should be interpreted cautiously.")
    ])


# ---------------------------------------------------------------------------
# Public function index
# ---------------------------------------------------------------------------

_PRACTICALS = [
    ("Practical 1 - Text Generation and Sentiment", "textgenSentiment"),
    ("Practical 2 - Basic Prompt Engineering", "promptEngGPT"),
    ("Practical 3 - Chain-of-Thought with Gemini API", "COTgeminiAPI"),
    ("Practical 4 - Variational Autoencoder", "VAE"),
    ("Practical 5 - Generative Adversarial Network", "GAN"),
    ("Practical 6 - Stable Diffusion", "stableDiffusion"),
    ("Practical 7 - LoRA Fine-Tuning of DistilBERT", "LoRABERT"),
    ("Practical 8 - LangChain Chatbot", "Langchain"),
    ("Practical 9 - Gradio Deployment and FID", "deployGradio"),
]


def getpract():
    """Print all public functions grouped by practical in copyable form."""
    print("MYTOOLS - GENERATIVE AI PRACTICAL FUNCTION INDEX")
    print("=" * 58)
    for title, name in _PRACTICALS:
        print(f"\n{title}")
        print("-" * len(title))
        for suffix in ("", "_pseudo", "_steps", "_theory"):
            print(f"mytools.{name}{suffix}()")
    print("\nUtility")
    print("-------")
    print("mytools.getpract()")
