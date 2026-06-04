"""
backend.py — Core ML engine for MindReframer.
Strategy: HIGH RECALL — better to over-flag than miss a real distortion.
Two-layer detection:
  Layer 1: Keyword pre-filter (rule-based, catches obvious patterns instantly)
  Layer 2: ML zero-shot classifier (catches subtler patterns)
Save this file in the ROOT of your project folder.
"""

import os
import torch
import nltk
from transformers import pipeline

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)


def _detect_device() -> tuple[str, int]:
    if torch.cuda.is_available():
        return "cuda", 0
    cpu_count = os.cpu_count() or 2
    threads = min(cpu_count, 8)
    torch.set_num_threads(threads)
    return "cpu", threads


# ── Keyword rule bank ─────────────────────────────────────────────────
# If ANY keyword/phrase is found in a sentence, that distortion is
# force-flagged regardless of model score. Add more phrases freely.

KEYWORD_RULES = {
    "Catastrophizing": [
        "never recover", "end of", "ruin everything", "going to fail",
        "lose everything", "disaster", "catastrophe", "worst thing",
        "no way out", "everything will fall apart", "nothing will work",
        "it's over", "its over", "too late", "point of no return",
    ],
    "All-or-Nothing Thinking": [
        "always", "never", "every time", "nobody", "everyone",
        "nothing ever", "everything is", "all or nothing", "completely wrong",
        "total failure", "entirely bad", "absolutely nothing", "not once",
        "every single", "no one ever",
    ],
    "Overgeneralization": [
        "i always", "i never", "i'm always", "i am always",
        "this always happens", "things never", "people always",
        "it never works", "i always mess", "i can never",
        "meant to be alone", "always end up", "never get it right",
        "story of my life", "this is just how i am",
        # ── Blind-spot additions: implicit permanent patterns ──
        "someone like me", "people like me", "that's just me",
        "i'll never change", "i will never change", "always been this way",
        "has always been", "have always been", "it's always been",
        "typical for me", "typical of me", "just my luck",
        "nothing ever works out", "nothing works for me",
        "i ruin everything", "i mess everything up",
    ],
    "Emotional Reasoning": [
        "i feel like a failure", "i feel worthless", "i feel like nobody",
        "feeling confirms", "feel it means", "i feel so i must",
        "i know i am", "i just know", "i can feel that",
        "my gut tells me", "it feels true", "feel abandoned",
        "feel like a burden", "feel unlovable",
        # ── Blind-spot additions: implicit self-blame / logical-feel ──
        "i knew i was", "i knew i am", "i knew it",
        "i'm just too", "i am just too", "i'm too boring", "i'm too much",
        "too boring for", "too broken for", "too difficult for",
        "too weird for", "too needy for", "too sensitive for",
        "people can tell", "they can see", "anyone can see",
        "obviously i am", "clearly i am", "clearly i'm",
        "it's obvious i", "it is obvious i",
        "no wonder", "of course nobody", "of course they",
        "proves i am", "proves i'm", "shows i am", "shows i'm",
        "confirms i am", "confirms i'm",
    ],
    "Should Statements": [
        "should have", "shouldn't have", "must always", "have to be",
        "i should", "i must", "i ought to", "they should",
        "she should", "he should", "should always", "should never",
        "supposed to", "need to be perfect", "i must not",
    ],
}


def _keyword_check(sentence: str) -> str | None:
    """
    Returns the distortion name if a keyword rule fires, else None.
    Priority order prevents weaker rules from overriding stronger ones.
    """
    s = sentence.lower()
    priority_order = [
        "Should Statements",
        "Catastrophizing",
        "Emotional Reasoning",
        "Overgeneralization",
        "All-or-Nothing Thinking",
    ]
    for distortion in priority_order:
        for phrase in KEYWORD_RULES[distortion]:
            if phrase in s:
                return distortion
    return None


class DistortionDetector:

    LABELS = [
        "Catastrophizing",
        "All-or-Nothing Thinking",
        "Overgeneralization",
        "Emotional Reasoning",
        "Should Statements",
        "Balanced Thought",
    ]

    REFRAMING_PROMPTS = {
        "Catastrophizing": (
            "Are you assuming the worst-case outcome? "
            "What is the most realistic, middle-ground scenario that could actually happen?"
        ),
        "All-or-Nothing Thinking": (
            "Is the situation truly entirely bad, or are there shades of grey you might be skipping? "
            "Can you identify even one partial success here?"
        ),
        "Overgeneralization": (
            "Does this one event mean things will ALWAYS turn out this way? "
            "Can you recall a specific time when the outcome was different?"
        ),
        "Emotional Reasoning": (
            "You're feeling this intensely — but what concrete, observable facts "
            "actually contradict this feeling right now?"
        ),
        "Should Statements": (
            "Is this 'should' an absolute truth, or an unrealistic standard you're imposing? "
            "How would you reframe it as a compassionate preference instead of a rule?"
        ),
    }

    # Low thresholds = high recall (we prefer over-flagging to missing)
    CONFIDENCE_THRESHOLDS = {
        "Catastrophizing":         0.33,
        "All-or-Nothing Thinking": 0.33,
        "Overgeneralization":      0.30,
        "Emotional Reasoning":     0.30,
        "Should Statements":       0.35,
        "Balanced Thought":        0.00,
    }

    def __init__(self):
        device_str, threads = _detect_device()
        device_id = 0 if device_str == "cuda" else -1
        self.device_info = f"{'GPU (CUDA)' if device_str == 'cuda' else f'CPU ({threads} threads)'}"
        self.classifier = pipeline(
            "zero-shot-classification",
            model="cross-encoder/nli-MiniLM2-L6-H768",
            device=device_id,
        )

    # ── Public API ────────────────────────────────────────────────────

    def analyze_text(self, text: str) -> dict:
        text = text.strip()
        if not text:
            return None

        sentences = nltk.sent_tokenize(text)
        sentence_results = [self._classify_sentence(s) for s in sentences]

        distortion_votes = [
            r["distortion_detected"]
            for r in sentence_results
            if r["distortion_detected"]
        ]

        if distortion_votes:
            from collections import Counter
            overall_label = Counter(distortion_votes).most_common(1)[0][0]
            top_confs = [
                r["confidence"]
                for r in sentence_results
                if r["distortion_detected"] == overall_label and r["confidence"]
            ]
            overall_confidence = round(sum(top_confs) / len(top_confs), 1) if top_confs else 0.0
            overall_reframe = self.REFRAMING_PROMPTS.get(overall_label, "")
        else:
            overall_label = None
            overall_confidence = 0.0
            overall_reframe = (
                "Your entry looks structurally balanced and mindful. "
                "Keep checking in with your thoughts!"
            )

        return {
            "overall_distortion": overall_label,
            "overall_confidence": overall_confidence,
            "overall_reframe": overall_reframe,
            "sentence_results": sentence_results,
        }

    # ── Internal ──────────────────────────────────────────────────────

    def _classify_sentence(self, sentence: str) -> dict:
        sentence = sentence.strip()
        if not sentence:
            return {
                "sentence": sentence,
                "distortion_detected": None,
                "confidence": None,
                "reframe_suggestion": "",
            }

        # ── Layer 1: Keyword pre-filter ──
        keyword_hit = _keyword_check(sentence)
        if keyword_hit:
            result = self.classifier(sentence, candidate_labels=self.LABELS)
            label_scores = dict(zip(result["labels"], result["scores"]))
            score = label_scores.get(keyword_hit, 0.50)
            return {
                "sentence": sentence,
                "distortion_detected": keyword_hit,
                "confidence": round(score * 100, 1),
                "reframe_suggestion": self.REFRAMING_PROMPTS.get(keyword_hit, ""),
                "flagged_by": "keyword",
            }

        # ── Layer 2: ML classifier ──
        result = self.classifier(sentence, candidate_labels=self.LABELS)
        top_label = result["labels"][0]
        top_score = result["scores"][0]
        threshold = self.CONFIDENCE_THRESHOLDS.get(top_label, 0.33)

        if top_label == "Balanced Thought" or top_score < threshold:
            return {
                "sentence": sentence,
                "distortion_detected": None,
                "confidence": round(top_score * 100, 1),
                "reframe_suggestion": "Balanced thought.",
                "flagged_by": "model",
            }

        return {
            "sentence": sentence,
            "distortion_detected": top_label,
            "confidence": round(top_score * 100, 1),
            "reframe_suggestion": self.REFRAMING_PROMPTS.get(
                top_label, "Take a step back and examine the evidence."
            ),
            "flagged_by": "model",
        }