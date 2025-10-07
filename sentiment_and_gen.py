from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import torch

sentiment_pipeline = pipeline("sentiment-analysis",
                              model="distilbert-base-uncased-finetuned-sst-2-english",
                              device=0 if torch.cuda.is_available() else -1)

GEN_MODEL_NAME = "gpt2" 

tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(GEN_MODEL_NAME)
device = 0 if torch.cuda.is_available() else -1
if device == 0:
    model.to("cuda")

def normalize_sentiment_label(label: str):
    label = label.lower()
    if "positive" in label:
        return "positive"
    if "negative" in label:
        return "negative"
    return "neutral"

PROMPT_TEMPLATES = {
    "positive": "Write a positive, uplifting paragraph about: \"{prompt}\". Make it encouraging and optimistic.\n\n",
    "negative": "Write a critical or negative paragraph about: \"{prompt}\". Keep tone serious and highlight concerns.\n\n",
    "neutral":  "Write a neutral, informative paragraph about: \"{prompt}\". Be objective and balanced.\n\n"
}

def detect_sentiment(text: str):
    """
    Returns: ('positive'|'negative'|'neutral', confidence)
    """
    if not text or text.strip() == "":
        return ("neutral", 0.0)
    res = sentiment_pipeline(text[:512])[0]  # truncate to 512 tokens for classifier
    label = normalize_sentiment_label(res["label"])
    return (label, float(res.get("score", 0.0)))

def generate_text(prompt_input: str,
                  sentiment: str = None,
                  max_words: int = 120,
                  temperature: float = 0.9,
                  top_k: int = 50,
                  top_p: float = 0.95,
                  repetition_penalty: float = 1.1):
    """
    Generate a paragraph aligned with sentiment.
    If sentiment is None, auto-detect it.
    """
    if sentiment is None:
        detected, conf = detect_sentiment(prompt_input)
        sentiment = detected

    template = PROMPT_TEMPLATES.get(sentiment, PROMPT_TEMPLATES["neutral"])
    conditioned_prompt = template.format(prompt=prompt_input)

    max_length_tokens = min(1024, int(max_words * 1.6) + len(tokenizer.encode(conditioned_prompt)))

    input_ids = tokenizer.encode(conditioned_prompt, return_tensors="pt")
    if device == 0:
        input_ids = input_ids.cuda()

    output_ids = model.generate(
        input_ids=input_ids,
        max_length=max_length_tokens,
        do_sample=True,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        pad_token_id=tokenizer.eos_token_id,
        repetition_penalty=repetition_penalty,
        num_return_sequences=1
    )

    out_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    if out_text.startswith(conditioned_prompt):
        generated = out_text[len(conditioned_prompt):].strip()
    else:
        generated = out_text.strip()

    words = generated.split()
    if len(words) > max_words:
        generated = " ".join(words[:max_words]).rstrip() + "."

    return {
        "sentiment_used": sentiment,
        "generated_text": generated
    }

