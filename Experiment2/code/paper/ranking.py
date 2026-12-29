"""Offline retrieval and category scoring. No corpus labels or document IDs."""

import re
from . import models

# Only expand an abbreviation when the user hasn't supplied a description.
TOPICS = {
    "cv": "computer vision image classification object detection image segmentation visual representation",
    "nlp": "natural language processing language modeling text understanding language translation",
    "vl": "vision language multimodal visual question answering image text alignment",
    "gen": "generative modeling image generation denoising diffusion flow matching",
    "rl": "reinforcement learning policies rewards agent decision making robotic control",
}
# Patterns distinguish concepts with shared vocabulary, not individual papers.
CONCEPTS = {
    "computer vision": (
        "segmentation",
        "object detection",
        "image classification",
        "visual representation",
        "image recognition",
        "self supervised vision",
    ),
    "natural language": (
        "language model",
        "machine translation",
        "text classification",
        "language understanding",
        "text generation",
        "tokenization",
    ),
    "vision language": (
        "vision language",
        "visual language",
        "image text",
        "visual question answering",
        "multimodal",
        "multi modal",
        "image caption",
        "visual instruction",
    ),
    "generative": (
        "diffusion",
        "generative adversarial",
        "generative model",
        "flow matching",
        "normalizing flow",
        "image generation",
        "image synthesis",
        "text to image",
        "autoregressive image",
    ),
    "reinforcement learning": (
        "reinforcement learning",
        "policy optimization",
        "policy gradient",
        "reward",
        "robot",
        "q learning",
        "motor control",
        "manipulation",
        "action prediction",
        "embodied",
    ),
}


def category_scores(labels, fields, semantic):
    import numpy as np

    def clean(value):
        return re.sub(r"[^\w]+", " ", value.casefold()).strip()

    texts = [clean(t) for t in fields]
    bonuses = []
    for desc in labels.values():
        desc = clean(desc)
        terms = {t for t in desc.split() if len(t) >= 5}
        anchors = [
            t for concept, group in CONCEPTS.items() if concept in desc for t in group
        ]
        score = 0
        for text, weight in zip(texts, (1.0, 0.75, 0.35)):
            words = set(text.split())
            overlap = len(terms & words) / max(1, len(terms))
            matches = sum(t in text for t in anchors)
            score += weight * (0.012 * overlap + 0.023 * min(2, matches))
        bonuses.append(score)
    # Keep cosine similarity separate from the decision score.
    return semantic + np.asarray(bonuses)


def image_query(q):
    import numpy as np

    prompts = [q]
    if models.BACKENDS["vision"] == "vision" and re.fullmatch(
        r"[\u3400-\u9fff]{1,8}", q
    ):
        prompts += ["一张" + q + "的照片", "画面中有" + q]
    v = models.encode(prompts, "caption").mean(axis=0)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def contribution(rank, channel, q):
    # Keep the original scale at rank one, increase contrast for short lists.
    if channel == "abstract" and re.search(
        r"消融|实验|表格|数据集|ablation|experiment|table\s*\d", q, re.I
    ):
        return 0.3 / (60 + rank)
    return 11 / (61 * (10 + rank))
