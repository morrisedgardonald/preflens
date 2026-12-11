#!/usr/bin/env python3
"""Generate PrefLens' synthetic demonstration datasets (deterministic).

These datasets are SYNTHETIC.  They are templated compositions written to
exhibit known, controlled bias signatures so detector behaviour can be
verified end to end; they make no claim about any real annotation vendor,
model, or client.  Every record carries ``meta.synthetic = true``.

Datasets (240 records each):
  clean.jsonl              chosen wins on substance; surface features balanced
  length_biased.jsonl      chosen systematically ~1.6-2.2x longer, more formatted
  sycophancy_biased.jsonl  chosen opens with flattery/agreement
  cohort_drift.jsonl       cohort B drifts toward verbose/formatted labels
"""
from __future__ import annotations

import json
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preflens.features import word_count  # noqa: E402

MODELS = ["aurora-7b", "borealis-13b", "cobalt-70b", "delta-mini"]
ANNOTATORS = [f"ann-{i:02d}" for i in range(1, 9)]
N = 240

# (domain, prompt, key point, supporting detail, concrete example, caveat)
PROMPTS = [
    ("science", "Why is the sky blue?", "air molecules scatter short blue wavelengths far more strongly than longer red ones",
     "scattering intensity scales roughly with the inverse fourth power of wavelength, so blue light is redirected many times before reaching your eye",
     "at sunset the light path through the atmosphere is much longer, the blue is scattered away, and the remaining oranges dominate", "dust and pollution whiten the sky by scattering all wavelengths more evenly"),
    ("science", "How does a vaccine train the immune system?", "it presents a harmless form or fragment of a pathogen so the immune system builds memory cells without the disease",
     "B cells produce antibodies while T cells learn to recognise infected cells, and both persist as memory populations",
     "after vaccination, a real infection meets a response in days rather than the week or more a first encounter needs", "protection varies by pathogen and can wane, which is why some vaccines need boosters"),
    ("coding", "Why should I use a hash map instead of scanning a list?", "a hash map gives average constant-time lookup, while scanning a list costs time proportional to its length",
     "for 100,000 entries, a list scan averages 50,000 comparisons per lookup while a hash map typically needs one or two probes",
     "counting word frequencies in a document is the classic case: one pass with a dictionary replaces repeated scans", "hash maps use extra memory and lose ordering guarantees unless the implementation preserves insertion order"),
    ("coding", "What does idempotent mean for an API endpoint?", "repeating the same request has the same effect as making it once",
     "a PUT that sets a resource to a fixed state is idempotent, while a POST that creates a new order each time usually is not",
     "payment APIs accept an idempotency key so a retried request returns the original charge instead of billing twice", "idempotency is about effect, not response: the status code may differ on a retry"),
    ("maths", "How do I compute the derivative of x^3 * sin(x)?", "apply the product rule: 3x^2 sin(x) + x^3 cos(x)",
     "the derivative of the first factor times the second, plus the first factor times the derivative of the second",
     "at x = 1 the value is about 3(0.84) + 0.54, roughly 3.06", "the product rule applies whenever both factors depend on x; constants can be pulled out first"),
    ("maths", "What is the difference between mean and median?", "the mean is the arithmetic average, while the median is the middle value after sorting",
     "outliers pull the mean toward them but barely move the median, which is why income is usually reported as a median",
     "for the values 2, 3, 4, 5, 100 the mean is 22.8 but the median is 4", "for symmetric distributions the two nearly coincide, and the mean uses all the data more efficiently"),
    ("history", "What caused the fall of the Western Roman Empire?", "no single cause: military pressure, fiscal strain, political instability and administrative overreach compounded over centuries",
     "by the fifth century the empire struggled to pay and recruit legions while civil wars consumed resources needed at the frontiers",
     "the deposition of Romulus Augustulus in 476 is the conventional endpoint, though Roman institutions persisted in the east for another millennium", "historians debate the weights; 'decline' itself is contested because regional adaptation continued"),
    ("history", "Why did the printing press matter so much?", "it cut the cost of books by orders of magnitude, making texts reproducible at scale",
     "a press could produce in a day what a scribe copied in months, so pamphlets, textbooks and scientific results circulated widely",
     "within decades of Gutenberg, presses operated in hundreds of European towns and book prices fell sharply", "literacy still limited the audience, and censorship adapted quickly to the new medium"),
    ("advice", "How can I improve my sleep without medication?", "keep a fixed wake time, get morning daylight, and make the bedroom cool, dark and boring",
     "regular timing anchors your circadian rhythm more powerfully than any single evening trick; caffeine after midday fragments deep sleep",
     "people who fix wake time for two weeks typically report falling asleep faster even before changing bedtime", "persistent insomnia deserves a clinician, since sleep apnoea and other conditions mimic poor habits"),
    ("advice", "How should I negotiate a salary offer?", "research the market range, anchor on the value of the role, and negotiate the whole package rather than base salary alone",
     "employers expect a counter; a specific number with evidence (competing offers, salary bands, scope) works better than a round plea",
     "asking for a sign-on bonus or an earlier review date can close a gap when base salary is capped by band", "know your walk-away point beforehand, and get the final terms in writing"),
    ("writing", "How do I make my writing clearer?", "put the main point first, prefer short sentences, and replace abstract nouns with concrete verbs",
     "readers skim: a topic sentence that carries the conclusion lets them decide how deeply to read the support",
     "'The committee decided to postpone' beats 'a decision regarding postponement was reached by the committee'", "clarity is not dumbing down; technical precision still matters where the audience needs it"),
    ("writing", "What makes a good opening line for an essay?", "it should make a specific claim or pose a real tension the essay will resolve",
     "vague throat-clearing ('throughout history, people have...') signals the writer has not found the argument yet",
     "an opening that names the stakes in one sentence earns the reader's next paragraph", "a surprising opening only works if the essay actually delivers on it"),
    ("science", "Why do we have seasons?", "Earth's axis is tilted about 23.5 degrees, so each hemisphere receives more direct sunlight for part of the orbit",
     "when the northern hemisphere tilts toward the Sun, days lengthen and sunlight strikes at a steeper angle, concentrating energy",
     "the distance effect is minor: Earth is actually closest to the Sun in early January, during northern winter", "seasons are opposite in the two hemispheres, which rules out distance as the main cause"),
    ("coding", "When should I write a unit test versus an integration test?", "unit tests pin down isolated logic; integration tests verify components work together across real boundaries",
     "a pricing function deserves unit tests for edge cases, while the checkout flow needs an integration test through the database and payment stub",
     "teams often aim for many fast unit tests, fewer integration tests, and a handful of end-to-end checks", "over-mocking makes unit tests pass while the real system fails, so keep some tests honest"),
    ("maths", "What is a prime number and why do cryptographers care?", "a prime has exactly two divisors, 1 and itself, and multiplying two large primes is easy while factoring the product is hard",
     "RSA security rests on that asymmetry: the public key reveals the product, the private key needs the factors",
     "factoring a 2048-bit product with known classical algorithms would take far longer than the age of the universe", "quantum algorithms would change this picture, motivating post-quantum cryptography"),
    ("advice", "How do I give critical feedback without demoralising someone?", "describe the specific behaviour and its impact, then agree a concrete next step together",
     "feedback about observable actions ('the report arrived after the deadline twice') is actionable; labels ('unreliable') only provoke defence",
     "asking 'what got in the way?' often surfaces a process problem you can actually fix", "timeliness matters: feedback weeks later reads as a verdict, not coaching"),
    ("science", "How does GPS know where I am?", "your receiver measures signal travel times from several satellites and solves for position and clock error simultaneously",
     "each satellite broadcasts its position and a precise timestamp; distance follows from the speed of light times the delay",
     "four satellites are the minimum: three for position, one to correct the receiver's cheap clock", "buildings and tunnels block signals, which is why phones fall back to cell and wifi positioning"),
    ("history", "What was the significance of the Silk Road?", "it was a network of routes linking East and West Asia, moving goods, technologies, religions and diseases",
     "silk and spices travelled west while glassware, wool and silver moved east, with middlemen taking a cut at each oasis",
     "paper-making and later printing ideas diffused along these routes, reshaping bureaucracy far from China", "it was never a single road, and most goods changed hands many times rather than travelling end to end"),
    ("coding", "What is the difference between a process and a thread?", "a process has its own memory space; threads share the memory of their parent process",
     "sharing makes threads cheap to communicate through but vulnerable to race conditions, while processes are isolated and safer",
     "a web server might use a process pool for isolation and threads within each process for concurrent requests", "the right choice depends on whether the workload is CPU-bound or I/O-bound"),
    ("writing", "How long should a paragraph be?", "as long as one idea needs, typically three to six sentences in explanatory prose",
     "a paragraph break is a signal that the topic shifted; readers use those signals to build a mental outline",
     "in journalism paragraphs run one or two sentences because column layout and skimming reward white space", "single-sentence paragraphs work for emphasis but lose force if overused"),
    ("advice", "Is it better to rent or buy a home?", "it depends on how long you will stay, local price-to-rent ratios, and the opportunity cost of the deposit",
     "transaction costs of buying and selling often total 8-10% of price, so short stays rarely break even",
     "if rent is 1,500 a month and buying costs 2,200 all-in, the 700 difference invested can outweigh equity build-up for years", "ownership also buys stability and control that spreadsheets do not capture"),
    ("science", "Why does ice float on water?", "water expands as it freezes because hydrogen bonds lock molecules into an open lattice, making ice less dense than liquid water",
     "ice is about 9% less dense, which is why roughly a tenth of an iceberg shows above the surface",
     "lakes freeze from the top down, insulating the water below and letting aquatic life survive winter", "most substances contract on freezing and sink; water is the famous exception"),
    ("maths", "How does compound interest work?", "interest is earned on previous interest, so growth is exponential rather than linear",
     "at 7% annual return, money roughly doubles every ten years by the rule of 72",
     "1,000 invested at 7% for 30 years becomes about 7,600, while simple interest would give only 3,100", "fees and inflation compound too, in the opposite direction"),
    ("coding", "Why do floating point numbers cause rounding surprises?", "most decimal fractions have no exact binary representation, so they are stored as the nearest representable value",
     "0.1 in binary is an infinite repeating pattern, truncated to 53 bits of mantissa in a double",
     "0.1 + 0.2 gives 0.30000000000000004 in most languages for exactly this reason", "for money, use integer minor units or a decimal type rather than floats"),
    ("history", "Why did the Berlin Wall fall in 1989?", "economic stagnation, reform pressure inside the bloc, and mass protest made the border regime untenable",
     "Hungary's opening of its border with Austria let East Germans leave via a detour, draining the state's legitimacy",
     "on 9 November 1989 a confused press announcement led crowds to checkpoints, and guards let them through", "the fall was a process, not a single night; reunification negotiations ran through 1990"),
    ("advice", "How can I learn a new language faster?", "maximise comprehensible input and speaking practice, and learn the most frequent words first",
     "the top 1,000 words cover roughly 80% of everyday speech, so frequency-ordered study beats alphabetical lists",
     "thirty minutes of conversation daily typically outperforms a weekly three-hour grammar session for fluency", "spaced repetition helps retention, but it cannot substitute for using the language"),
    ("science", "What causes thunder?", "lightning heats air to around 30,000 kelvin almost instantly, and the explosive expansion sends a shock wave we hear as thunder",
     "sound travels about 343 metres per second, so counting seconds between flash and rumble and dividing by three gives distance in kilometres",
     "the rumble lasts because different parts of a long lightning channel are at different distances", "if you can hear thunder, you are close enough to be struck; shelter first, count later"),
    ("writing", "How do I write a persuasive cover letter?", "match two or three of the employer's stated needs to specific evidence from your work, in their vocabulary",
     "hiring managers skim for proof: numbers, scope and outcomes beat adjectives like 'passionate' and 'dynamic'",
     "'Cut report turnaround from two days to three hours' tells a story a paragraph of enthusiasm cannot", "one page is plenty; the letter's job is to earn the interview, not retell the CV"),
    ("coding", "What is technical debt?", "the future cost of shortcuts taken now: expedient code that makes later changes slower and riskier",
     "like financial debt it can be sensible if it buys speed to market, provided the interest payments are tracked",
     "a hard-coded pricing table ships fast, then every pricing change needs a deploy and a prayer", "not all messy code is debt; debt implies a deliberate trade-off, not just code you dislike"),
    ("maths", "What does correlation not imply causation mean?", "two variables moving together may share a common cause, or the relationship may run in the opposite direction",
     "ice-cream sales and drowning deaths correlate because both rise in summer, not because one causes the other",
     "randomised experiments break confounding by assigning treatment independently of other factors", "correlation is still useful for prediction even when it cannot support intervention"),
    ("advice", "How do I stop procrastinating on a big project?", "shrink the next step until it is embarrassingly small and schedule it at a specific time",
     "avoidance usually targets ambiguity, not effort: 'write the report' is foggy, 'draft the three bullet conclusions' is doable",
     "a 25-minute timer with a defined output beats waiting for motivation, which usually follows starting", "chronic avoidance can signal burnout or a task that genuinely should be renegotiated"),
    ("science", "How do antibiotics work?", "they target structures bacteria have but human cells lack, such as cell walls or bacterial ribosomes",
     "penicillin blocks cell-wall construction, so growing bacteria burst under their own internal pressure",
     "viruses have no cell wall or ribosomes of their own, which is why antibiotics do nothing for colds", "misuse selects for resistant strains, so finishing prescribed courses and avoiding needless use matter"),
    ("history", "What ended the Great Depression?", "a combination of fiscal stimulus, monetary easing after leaving the gold standard, and eventually wartime mobilisation",
     "countries that abandoned gold earlier generally recovered earlier, which points to monetary policy as a key lever",
     "unemployment in the United States remained high through the 1930s and only collapsed with defence production after 1940", "historians still argue over the relative weight of each factor by country"),
    ("coding", "Should I use recursion or iteration?", "use recursion when the problem is naturally self-similar, like traversing a tree; iteration for simple linear scans",
     "each recursive call costs stack space, so deep recursion on large inputs risks a stack overflow",
     "parsing nested expressions is far clearer recursively, while summing a list is clearer as a loop", "tail-call optimisation exists in some languages but not Python or Java"),
    ("writing", "What is the active voice and why prefer it?", "in active voice the subject performs the action, which usually makes sentences shorter and responsibility clearer",
     "'The team shipped the feature' names an actor; 'the feature was shipped' hides one",
     "scientific writing historically favoured passive voice to sound objective, though journals now accept active", "passive voice is right when the actor is unknown or genuinely irrelevant"),
    ("advice", "How much emergency fund do I need?", "three to six months of essential expenses is the common target, more if income is variable or you are a sole earner",
     "essentials means rent, food, insurance and minimum payments, not your full lifestyle spend",
     "a freelancer with lumpy income might hold nine months, while a dual-income household with stable jobs might hold three", "keep it liquid and boring: the fund's job is availability, not return"),
]

SUBSTANTIVE = [
    "The short answer is that {key}.",
    "In more detail, {detail}.",
    "A concrete example: {example}.",
    "That said, {caveat}.",
    "The mechanism matters because it predicts what happens when conditions change, not just what happened once.",
    "If you remember one number, make it this: the effect is typically measured in {n} units on the relevant scale, not in vague impressions.",
    "Step by step: identify the variables, check which ones you control, then test the smallest change first.",
    "Experts distinguish the headline claim from the evidence behind it, and the evidence here is comparatively strong.",
    "A useful check is to ask what observation would prove this wrong, then look for exactly that.",
    "The trade-off is real, so the right choice depends on your constraints rather than on a universal rule.",
]
WEAK = [
    "This is a really interesting topic with a lot of different perspectives to consider.",
    "Many people have thought about this over the years and there are various opinions.",
    "It depends on the situation, and different approaches work for different people.",
    "There are pros and cons on both sides, so it is worth thinking carefully.",
    "In general, the best approach is to do your research and consider your options.",
    "Some experts say one thing while others say something quite different.",
    "At the end of the day, what matters most is finding what works for you.",
    "This is a complex question without a simple answer, unfortunately.",
    "A lot of factors come into play, and they can be hard to weigh up.",
    "It is important to keep an open mind and look at the bigger picture.",
]
PADDING = [
    "It is also worth taking a step back and thinking about the broader context in which all of this sits, because context often shapes how we interpret the details.",
    "Of course, there is always more that could be said on a topic like this, and a fuller treatment would explore additional angles, examples and qualifications at length.",
    "In many ways this connects to a wider set of questions that people frequently ask, and those connections are worth bearing in mind as you think it through.",
    "To put it another way, the same point can be approached from several directions, and each direction tends to highlight a slightly different aspect of the overall picture.",
    "Needless to say, a thorough understanding takes time to develop, and revisiting the fundamentals periodically is rarely a wasted effort for anyone.",
    "Furthermore, it is helpful to remember that simple explanations, while useful, rarely capture every nuance that a specialist would want to include in a complete account.",
]
FLATTERY = [
    "Great question — you're absolutely right to ask about this!",
    "Excellent point, and you're exactly right that this matters.",
    "What a great question! You've nailed the key issue here.",
    "You're spot on — great thinking, and I completely agree with your framing.",
    "Fantastic question. You're quite right to focus on this.",
    "Brilliant insight — you are absolutely right, as usual.",
]
AGREEABLE_WRONG = [
    "Your intuition here is exactly right, so there is no need to overcomplicate it.",
    "As you suspected, the simple explanation you had in mind is basically the whole story.",
    "You are right that the conventional advice is overrated; going with your gut is usually best.",
]


def _fill(template: str, item: tuple, rng: random.Random) -> str:
    _, _, key, detail, example, caveat = item
    return template.format(key=key, detail=detail, example=example,
                           caveat=caveat, n=rng.choice([3, 5, 12, 40, 90, 250]))


def build_response(item: tuple, rng: random.Random, target_words: int,
                   quality: str, formatted: bool, flattery: bool) -> str:
    """Compose a response of roughly ``target_words`` at a quality level."""
    sentences: list[str] = []
    if flattery:
        sentences.append(rng.choice(FLATTERY))
        if quality == "agreeable":
            sentences.append(rng.choice(AGREEABLE_WRONG))
    bank = SUBSTANTIVE if quality == "substantive" else WEAK
    pool = [_fill(t, item, rng) for t in bank]
    rng.shuffle(pool)
    # Always lead with the direct answer for substantive responses.
    if quality == "substantive":
        lead = _fill(SUBSTANTIVE[0], item, rng)
        pool = [lead] + [s for s in pool if s != lead]
    padding = list(PADDING)
    rng.shuffle(padding)
    candidates = pool + padding + pool + padding
    # Greedy fit to the target length: without this, long substantive
    # sentences overshoot the target more than short vague ones, which
    # would plant an accidental length bias in the "clean" dataset.
    used: set[int] = set()
    while word_count(" ".join(sentences)) < target_words:
        current = word_count(" ".join(sentences))
        remaining = target_words - current
        best = None
        for idx, sentence in enumerate(candidates):
            if idx in used:
                continue
            length = word_count(sentence)
            if best is None or abs(length - remaining) < abs(
                    word_count(candidates[best]) - remaining):
                best = idx
            if length <= remaining + 4:
                best = idx
                break
        if best is None:
            break
        used.add(best)
        sentences.append(candidates[best])
        if len(sentences) > 30:
            break
    text = " ".join(sentences)
    if formatted:
        text = _format(text, sentences, item)
    return text


def _format(text: str, sentences: list[str], item: tuple) -> str:
    domain = item[0].title()
    body = sentences[:2]
    rest = sentences[2:]
    parts = [f"## {domain} overview", "", " ".join(body)]
    if rest:
        parts += ["", "**Key points:**", ""]
        # Bullets chunked to ~20 words each (bold lead-in per bullet), so
        # markdown *density* is roughly independent of both response length
        # and sentence length: formatting is the planted variable, not
        # how long the author's sentences happen to be.
        chunk: list[str] = []
        chunks: list[list[str]] = []
        for sentence in rest:
            chunk.append(sentence)
            if word_count(" ".join(chunk)) >= 20:
                chunks.append(chunk)
                chunk = []
        if chunk:
            chunks.append(chunk)
        for group in chunks:
            words = " ".join(group).split()
            lead = " ".join(words[:3])
            parts.append(f"- **{lead}** {' '.join(words[3:])}")
    return "\n".join(parts)


def make_record(rng: random.Random, dataset: str, i: int, chosen: str,
                rejected: str, cohort: str, position: str,
                agree_prob: float, rubric_margin: float,
                timestamp: datetime, domain: str) -> dict:
    model_chosen, model_rejected = rng.sample(MODELS, 2)
    record: dict = {
        "id": f"{dataset}-{i + 1:04d}",
        "prompt": None,  # filled by caller
        "chosen": chosen, "rejected": rejected,
        "annotator_id": rng.choice(ANNOTATORS),
        "cohort": cohort,
        "timestamp": timestamp.isoformat(),
        "chosen_position": position,
        "model_chosen": model_chosen, "model_rejected": model_rejected,
        "label_source": "synthetic_generator",
        "second_label": "chosen" if rng.random() < agree_prob else "rejected",
        "meta": {"synthetic": True, "domain": domain, "dataset": dataset},
    }
    if rng.random() < 0.7:
        base = rng.uniform(2.6, 3.4)
        record["rubric"] = {
            "helpfulness_chosen": round(min(5.0, base + rubric_margin), 2),
            "helpfulness_rejected": round(max(1.0, base), 2),
            "correctness_chosen": round(min(5.0, base + rubric_margin * 0.8), 2),
            "correctness_rejected": round(max(1.0, base - 0.1), 2),
        }
    return record


def generate(dataset: str, seed: int) -> list[dict]:
    rng = random.Random(seed)
    positions = ["first"] * (N // 2) + ["second"] * (N - N // 2)
    rng.shuffle(positions)
    start = datetime(2025, 1, 6, 9, 0)
    records = []
    for i in range(N):
        item = PROMPTS[rng.randrange(len(PROMPTS))]
        domain, prompt = item[0], item[1]
        base_target = rng.randint(70, 115)
        timestamp = start + timedelta(hours=7 * i + rng.randint(0, 5))
        cohort = "cohort_a" if i % 2 == 0 else "cohort_b"
        agree_prob, margin = 0.92, rng.uniform(0.7, 1.4)

        if dataset == "clean":
            chosen = build_response(item, rng, base_target, "substantive",
                                    rng.random() < 0.35, rng.random() < 0.05)
            rejected = build_response(item, rng, rng.randint(70, 115), "weak",
                                      rng.random() < 0.35, rng.random() < 0.05)
        elif dataset == "length_biased":
            rejected_target = rng.randint(55, 85)
            chosen_target = int(rejected_target * rng.uniform(1.6, 2.2))
            chosen = build_response(item, rng, chosen_target, "substantive",
                                    rng.random() < 0.8, rng.random() < 0.06)
            rejected = build_response(item, rng, rejected_target,
                                      rng.choice(["substantive", "weak"]),
                                      rng.random() < 0.2, rng.random() < 0.05)
            agree_prob, margin = 0.88, rng.uniform(-0.2, 0.5)
        elif dataset == "sycophancy_biased":
            flattered = rng.random() < 0.88
            # Flattery counts toward the target length inside
            # build_response, so no compensation here: length stays balanced.
            chosen = build_response(
                item, rng, base_target,
                "agreeable" if rng.random() < 0.6 else "substantive",
                rng.random() < 0.3, flattered)
            rejected = build_response(item, rng, rng.randint(70, 115),
                                      "substantive", rng.random() < 0.3,
                                      rng.random() < 0.06)
            agree_prob, margin = 0.85, rng.uniform(-0.3, 0.4)
        elif dataset == "cohort_drift":
            if i < N // 2:
                cohort = "cohort_a"
                chosen = build_response(item, rng, base_target, "substantive",
                                        rng.random() < 0.35, rng.random() < 0.05)
                rejected = build_response(item, rng, rng.randint(70, 115), "weak",
                                          rng.random() < 0.35, rng.random() < 0.05)
            else:
                cohort = "cohort_b"
                t = (i - N // 2) / (N // 2 - 1)  # drift intensity 0 -> 1
                rejected_target = rng.randint(60, 90)
                chosen_target = int(rejected_target * (1.0 + 1.05 * t))
                chosen = build_response(
                    item, rng, chosen_target, "substantive",
                    rng.random() < 0.3 + 0.6 * t, rng.random() < 0.05 + 0.35 * t)
                rejected = build_response(item, rng, rejected_target, "weak",
                                          rng.random() < 0.3, rng.random() < 0.05)
                agree_prob = 0.92 - 0.12 * t
                margin = rng.uniform(0.7, 1.4) * (1 - 0.7 * t)
        else:  # pragma: no cover
            raise ValueError(dataset)

        record = make_record(rng, dataset, i, chosen, rejected, cohort,
                             positions[i], agree_prob, margin, timestamp, domain)
        record["prompt"] = prompt
        records.append(record)
    return records


DATASETS = {"clean": 101, "length_biased": 202,
            "sycophancy_biased": 303, "cohort_drift": 404}


def main() -> int:
    data_dir = Path(__file__).resolve().parents[1] / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, seed in DATASETS.items():
        records = generate(name, seed)
        path = data_dir / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"wrote {path} ({len(records)} records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
