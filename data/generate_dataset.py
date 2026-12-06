"""Generate a balanced, realistic customer review dataset for sentiment training."""

from __future__ import annotations

import csv
import random
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "customer_reviews.csv"
SAMPLE_UPLOAD_PATH = BASE_DIR / "sample_upload_reviews.csv"

POSITIVE_TEMPLATES = [
    "Absolutely {adj_pos} {noun}! {pos_followup}",
    "I am {adv_pos} happy with the {noun}. {pos_followup}",
    "{pos_opener}, this {noun} exceeded my expectations. {pos_followup}",
    "Five stars! The {noun} was {adj_pos} and {pos_followup_lower}",
    "Very {adj_pos} experience overall. {pos_followup}",
    "Works {adv_pos} well and feels {adj_pos}. Definitely worth the money.",
    "Customer support was {adj_pos} and resolved my issue in minutes.",
    "Fast shipping, {adj_pos} packaging, and a truly {adj_pos} {noun}.",
    "Best {noun} I have bought this year. {pos_followup}",
    "Super {adj_pos}! I already recommended this {noun} to my friends.",
    "Not disappointed at all — the {noun} is {adj_pos} and reliable.",
    "Great value for the price. The {noun} performs {adv_pos} well.",
    "Everything arrived on time and in {adj_pos} condition. Love it!",
    "Smooth setup, intuitive interface, and {adj_pos} performance.",
    "My whole team loves using this {noun}; it saved us hours every week.",
]

NEGATIVE_TEMPLATES = [
    "Terrible {noun}. {neg_followup}",
    "Very {adj_neg} experience from start to finish. {neg_followup}",
    "{neg_opener}, this {noun} was a complete waste of money. {neg_followup}",
    "One star. The {noun} arrived {adj_neg_state} and {neg_followup_lower}",
    "Not good at all. {neg_followup}",
    "I regret buying this {noun}; it is {adj_neg} and unreliable.",
    "Customer service was {adj_neg} and never replied to my tickets.",
    "Shipping took forever and the {noun} came damaged and unusable.",
    "Worst {noun} I have ever purchased. {neg_followup}",
    "Stopped working after two days. Extremely {adj_neg} quality.",
    "Way too expensive for something so {adj_neg}. Do not recommend.",
    "The app keeps crashing and the {noun} fails every time I need it.",
    "Poorly built, {adj_neg}, and nothing like the advertised photos.",
    "I waited weeks only to receive the wrong {noun} with missing parts.",
    "Completely frustrated with this purchase; returning it immediately.",
]

NEUTRAL_TEMPLATES = [
    "The {noun} is {adj_neu}, nothing special. {neu_followup}",
    "Average {noun} for the price. {neu_followup}",
    "It works as described, neither amazing nor terrible. {neu_followup}",
    "{neu_opener}, the {noun} does the basic job but lacks polish. {neu_followup}",
    "Three stars for this {noun}. {neu_followup}",
    "Delivery was on time, though the {noun} itself feels fairly {adj_neu}.",
    "Some good parts and some minor flaws in this {noun}; overall an {adj_neu} experience.",
    "Not bad, not great — just a {adj_neu} {noun}. {neu_followup}",
    "Meets basic expectations for a {noun}, though there is room for improvement.",
    "The {noun} works {adj_neu} so far, still waiting to see how it holds up. {neu_followup}",
    "Decent build quality on the {noun}, although setup took a little longer than expected.",
    "It is {adj_neu} for occasional use, nothing to complain or rave about.",
    "Received the {noun} yesterday; everything looks {adj_neu} and standard.",
    "Moderate quality {noun}. Does what it says on the box. {neu_followup}",
    "Fairly {adj_neu} experience with both the {noun} and support.",
]

NOUNS = [
    "product",
    "headphones",
    "software",
    "laptop stand",
    "service",
    "subscription",
    "keyboard",
    "mobile app",
    "delivery",
    "coffee maker",
    "smartwatch",
    "dashboard",
    "backpack",
    "monitor",
    "customer portal",
]

ADJ_POS = [
    "fantastic",
    "excellent",
    "outstanding",
    "amazing",
    "impressive",
    "reliable",
    "wonderful",
    "superb",
    "delightful",
    "solid",
    "brilliant",
    "top-notch",
]

ADV_POS = ["extremely", "remarkably", "genuinely", "incredibly", "exceptionally", "really"]
POS_OPENERS = ["Honestly", "Without a doubt", "Hands down", "To my surprise", "From day one"]
POS_FOLLOWUPS = [
    "Would gladly buy again.",
    "Everything works seamlessly right out of the box.",
    "The build quality feels premium and durable.",
    "Support followed up quickly and made the process effortless.",
    "It makes my daily workflow so much faster.",
    "Delivery was ahead of schedule too.",
]

ADJ_NEG = [
    "disappointing",
    "frustrating",
    "awful",
    "horrible",
    "defective",
    "unacceptable",
    "flimsy",
    "slow",
    "buggy",
    "broken",
    "useless",
    "terrible",
]
ADJ_NEG_STATE = ["broken", "scratched", "defective", "incomplete", "leaking", "dead on arrival"]
NEG_OPENERS = ["Honestly", "Unfortunately", "To be frank", "Sadly", "Avoid this"]
NEG_FOLLOWUPS = [
    "Asking for a full refund today.",
    "Support ignored three follow-up emails.",
    "It feels cheap and breaks under normal use.",
    "Definitely not worth the price tag.",
    "Save your money and look elsewhere.",
    "Nothing works the way it should.",
]

ADJ_NEU = ["okay", "average", "standard", "acceptable", "ordinary", "decent", "fine", "adequate"]
NEU_OPENERS = ["Overall", "In general", "To be fair", "Honestly", "So far"]
NEU_FOLLOWUPS = [
    "It gets the job done without any surprises.",
    "Good enough for everyday basic tasks.",
    "Price seems fair for what is included.",
    "A few rough edges, but usable.",
    "Neither exceeded nor fell short of expectations.",
    "I might keep it as a backup option.",
]

CURATED_EDGE_CASES = [
    ("Not bad at all, actually really happy with how fast it runs!", "Positive"),
    ("I thought I would dislike it, but it turned out amazing.", "Positive"),
    ("Zero complaints. Clean design, responsive team, and quick delivery.", "Positive"),
    ("Could not be happier with this upgrade.", "Positive"),
    ("Not worth it. Looks nice in photos but fails in practice.", "Negative"),
    ("I wanted to love this, yet it kept disconnecting every ten minutes.", "Negative"),
    ("No help from support and the refund process is painfully slow.", "Negative"),
    ("Do not waste your time or money on this.", "Negative"),
    ("It arrived today and seems okay so far, need more time to judge.", "Neutral"),
    ("Good battery life, though the screen brightness is just average.", "Neutral"),
    ("Shipping was fast, product quality is ordinary.", "Neutral"),
    ("Works fine, nothing extraordinary to report.", "Neutral"),
]

SAMPLE_UPLOAD_ROWS = [
    "Absolutely love this product! Setup took two minutes and performance is lightning fast.",
    "Terrible customer service. I waited five days for a reply and still got no refund.",
    "The item arrived on time and works as expected. Nothing special, just fine.",
    "Best software purchase our team made this quarter. Saved us hours of manual work!",
    "Stopped working after three days and feels super cheap. Complete waste of money.",
    "Decent quality for the price. Has a few minor quirks but gets the job done.",
    "Outstanding packaging, helpful onboarding call, and rock-solid reliability.",
    "The mobile app crashes whenever I try to export a report. Very frustrating.",
    "Average experience overall. Delivery was normal and the build is standard.",
    "Highly recommend! The support engineer fixed my issue within ten minutes.",
    "Wrong size was shipped and the return portal threw an error every time.",
    "It is okay for occasional use. Neither impressed nor disappointed.",
]


def build_reviews(seed: int = 42, per_class: int = 600) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    seen: set[str] = set()
    rows: list[tuple[str, str]] = []

    def add_row(text: str, label: str) -> None:
        normalized = " ".join(text.split())
        if normalized not in seen:
            seen.add(normalized)
            rows.append((normalized, label))

    for text, label in CURATED_EDGE_CASES:
        add_row(text, label)

    def generate_class(label: str, templates: list[str], target_count: int) -> None:
        count = sum(1 for _, lbl in rows if lbl == label)
        attempts = 0
        while count < target_count and attempts < target_count * 25:
            attempts += 1
            tpl = rng.choice(templates)
            pos_fu = rng.choice(POS_FOLLOWUPS)
            neg_fu = rng.choice(NEG_FOLLOWUPS)
            neu_fu = rng.choice(NEU_FOLLOWUPS)
            text = tpl.format(
                noun=rng.choice(NOUNS),
                adj_pos=rng.choice(ADJ_POS),
                adv_pos=rng.choice(ADV_POS),
                pos_opener=rng.choice(POS_OPENERS),
                pos_followup=pos_fu,
                pos_followup_lower=pos_fu[0].lower() + pos_fu[1:],
                adj_neg=rng.choice(ADJ_NEG),
                adj_neg_state=rng.choice(ADJ_NEG_STATE),
                neg_opener=rng.choice(NEG_OPENERS),
                neg_followup=neg_fu,
                neg_followup_lower=neg_fu[0].lower() + neg_fu[1:],
                neu_opener=rng.choice(NEU_OPENERS),
                adj_neu=rng.choice(ADJ_NEU),
                neu_followup=neu_fu,
            )
            before = len(rows)
            add_row(text, label)
            if len(rows) > before:
                count += 1

    generate_class("Positive", POSITIVE_TEMPLATES, per_class)
    generate_class("Negative", NEGATIVE_TEMPLATES, per_class)
    generate_class("Neutral", NEUTRAL_TEMPLATES, per_class)

    rng.shuffle(rows)
    return rows


def main() -> None:
    rows = build_reviews()
    with DATASET_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["review_text", "sentiment"])
        writer.writerows(rows)

    with SAMPLE_UPLOAD_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["review_text"])
        for review in SAMPLE_UPLOAD_ROWS:
            writer.writerow([review])

    counts = {}
    for _, label in rows:
        counts[label] = counts.get(label, 0) + 1
    print(f"Generated {len(rows)} reviews at {DATASET_PATH}: {counts}")
    print(f"Generated {len(SAMPLE_UPLOAD_ROWS)} sample upload rows at {SAMPLE_UPLOAD_PATH}")


if __name__ == "__main__":
    main()
