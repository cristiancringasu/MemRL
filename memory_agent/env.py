"""
Study → Exam environment for memory agent experiments.

Generates synthetic tasks where an agent must learn new symbol-value mappings
during a study phase, then answer questions during an exam phase.
The tasks are fully synthetic so no pretrained LLM can trivially solve them.
"""

from __future__ import annotations

import math
import random
import string
from dataclasses import dataclass, field
from typing import Any, Literal


# ---------------------------------------------------------------------------
# Syllable pool for generating made-up tokens
# ---------------------------------------------------------------------------
_CONSONANTS = list("bcdfghjklmnprstvwxz")
_VOWELS = list("aeiou")


def _random_syllable(rng: random.Random) -> str:
    return rng.choice(_CONSONANTS) + rng.choice(_VOWELS)


def _random_token(rng: random.Random, n_syl: int = 2) -> str:
    return "".join(_random_syllable(rng) for _ in range(n_syl))


def generate_vocab(rng: random.Random, size: int) -> list[str]:
    """Generate *size* unique made-up tokens (e.g. 'zup', 'brelak')."""
    tokens: set[str] = set()
    while len(tokens) < size:
        n_syl = rng.choice([1, 2, 2, 3])
        tok = _random_token(rng, n_syl)
        if tok not in tokens and len(tok) >= 2:
            tokens.add(tok)
    return sorted(tokens)


# ---------------------------------------------------------------------------
# Task A: random symbol → integer mapping
# ---------------------------------------------------------------------------

@dataclass
class ExamQuestion:
    """A single exam question with its correct answer."""
    question_text: str
    answer: str
    question_type: str  # "recall", "addition", "comparison"
    required_symbols: list[str] = field(default_factory=list)


def _generate_mapping_task(
    rng: random.Random,
    vocab_size: int = 50,
    n_study: int = 40,
    n_exam: int = 30,
    value_range: tuple[int, int] = (1, 200),
    distractor_ratio: float = 0.4,
) -> tuple[list[str], list[ExamQuestion], dict[str, int]]:
    """
    Task A – random symbol-to-integer mapping with distractors.

    A fraction ``distractor_ratio`` of study items are *noise* — they
    mention symbols but do **not** contain the actual value mapping.
    Distractors use a different sentence structure so the write policy
    can learn to distinguish them.

    Example study items:
        Useful:     "zup means 17"
        Distractor: "Note: brel was first used in the eastern dialect and is quite common"

    Returns
    -------
    study_items : list[str]
    exam_questions : list[ExamQuestion]
    mapping : dict[str, int]  (ground truth)
    """
    vocab = generate_vocab(rng, vocab_size)
    mapping = {tok: rng.randint(*value_range) for tok in vocab}

    # Split vocab into "exam-relevant" and "distractor" pools
    all_tokens = list(vocab)
    rng.shuffle(all_tokens)
    n_distractors = max(1, int(n_study * distractor_ratio))
    n_relevant = n_study - n_distractors

    relevant_tokens = all_tokens[:n_relevant]
    distractor_tokens = all_tokens[n_relevant : n_relevant + n_distractors]

    # --- study items ---
    # Useful items: contain the mapping
    study_items = [f"{tok} means {mapping[tok]}" for tok in relevant_tokens]

    # Distractor items: mention the token but DON'T contain the value
    # They are longer and use a different format — the policy should learn
    # to skip these based on features (length, no-number signal).
    _distractor_templates = [
        "Note: {tok} was first documented in the eastern dialect and appears frequently in formal contexts",
        "Trivia: the symbol {tok} comes from an ancient root word and has been widely adopted",
        "Background: {tok} is considered a formal token and is often used in ceremonial language",
        "Context: {tok} appears in many historical texts and is one of the older symbols in use",
        "Aside: linguists believe {tok} originated from a compound of two simpler expressions",
    ]
    for tok in distractor_tokens:
        tmpl = rng.choice(_distractor_templates)
        study_items.append(tmpl.format(tok=tok))

    rng.shuffle(study_items)

    # --- exam questions (only about relevant tokens) ---
    exam_questions: list[ExamQuestion] = []
    exam_pool = list(relevant_tokens)
    rng.shuffle(exam_pool)

    # recall questions
    n_recall = max(n_exam // 3, 1)
    for tok in exam_pool[:n_recall]:
        exam_questions.append(ExamQuestion(
            question_text=f"What does {tok} mean?",
            answer=str(mapping[tok]),
            question_type="recall",
            required_symbols=[tok],
        ))

    # addition questions
    n_add = max(n_exam // 3, 1)
    for _ in range(n_add):
        if len(exam_pool) < 2:
            break
        a, b = rng.sample(exam_pool, 2)
        exam_questions.append(ExamQuestion(
            question_text=f"What is {a} + {b}?",
            answer=str(mapping[a] + mapping[b]),
            question_type="addition",
            required_symbols=[a, b],
        ))

    # comparison questions
    n_cmp = n_exam - len(exam_questions)
    for _ in range(n_cmp):
        if len(exam_pool) < 2:
            break
        a, b = rng.sample(exam_pool, 2)
        ans = "yes" if mapping[a] > mapping[b] else "no"
        exam_questions.append(ExamQuestion(
            question_text=f"Is {a} greater than {b}?",
            answer=ans,
            question_type="comparison",
            required_symbols=[a, b],
        ))

    rng.shuffle(exam_questions)
    return study_items, exam_questions[:n_exam], mapping


# ---------------------------------------------------------------------------
# Task B: rule-based mapping (suffix/prefix rules)
# ---------------------------------------------------------------------------

def _generate_rule_task(
    rng: random.Random,
    vocab_size: int = 50,
    n_study: int = 40,
    n_exam: int = 30,
    base_range: tuple[int, int] = (1, 50),
) -> tuple[list[str], list[ExamQuestion], dict[str, int]]:
    """
    Task B – rule-based mapping with suffix rules.

    Defines 2-3 suffix rules, generates tokens that follow them,
    gives examples during study and tests generalisation in exam.
    """
    suffixes = ["ak", "el", "un", "ix", "ob"]
    rng.shuffle(suffixes)
    n_rules = rng.randint(2, 3)
    rules = {}  # suffix -> (operation_name, delta)
    for i in range(n_rules):
        delta = rng.choice([2, 3, 5, 7, 10, -2, -3])
        rules[suffixes[i]] = ("add", delta)

    # Generate tokens that end with one of the rule suffixes
    tokens: list[str] = []
    token_suffix_map: dict[str, str] = {}
    for sfx in list(rules.keys()):
        for _ in range(vocab_size // n_rules + 5):
            prefix = _random_token(rng, rng.choice([1, 2]))
            tok = prefix + sfx
            if tok not in token_suffix_map:
                tokens.append(tok)
                token_suffix_map[tok] = sfx
            if len(tokens) >= vocab_size:
                break
        if len(tokens) >= vocab_size:
            break
    tokens = tokens[:vocab_size]

    # Assign base values and compute final values
    base_values = {tok: rng.randint(*base_range) for tok in tokens}
    mapping: dict[str, int] = {}
    for tok in tokens:
        sfx = token_suffix_map[tok]
        _, delta = rules[sfx]
        mapping[tok] = base_values[tok] + delta

    # Study items: reveal examples + state rules
    rng.shuffle(tokens)
    study_tokens = tokens[:n_study]

    study_items: list[str] = []
    # First, state the rules explicitly
    for sfx, (op, delta) in rules.items():
        sign = "+" if delta >= 0 else ""
        study_items.append(
            f"Rule: tokens ending in '{sfx}' have their base value {sign}{delta}"
        )
    # Then give examples
    for tok in study_tokens:
        sfx = token_suffix_map[tok]
        _, delta = rules[sfx]
        study_items.append(
            f"{tok} has base value {base_values[tok]}, "
            f"ends in '{sfx}', so {tok} means {mapping[tok]}"
        )

    rng.shuffle(study_items)

    # Exam: test on UNSEEN tokens (generalisation) + seen tokens
    unseen = [t for t in tokens if t not in study_tokens]
    exam_questions: list[ExamQuestion] = []

    # Recall seen
    n_recall = min(n_exam // 3, len(study_tokens))
    for tok in rng.sample(study_tokens, n_recall):
        exam_questions.append(ExamQuestion(
            question_text=f"What does {tok} mean?",
            answer=str(mapping[tok]),
            question_type="recall",
            required_symbols=[tok],
        ))

    # Generalisation: unseen tokens, give base value and ask final
    n_gen = min(n_exam // 3, len(unseen))
    for tok in rng.sample(unseen, n_gen) if unseen else []:
        sfx = token_suffix_map[tok]
        exam_questions.append(ExamQuestion(
            question_text=(
                f"{tok} has base value {base_values[tok]} and ends in '{sfx}'. "
                f"What does {tok} mean?"
            ),
            answer=str(mapping[tok]),
            question_type="rule_application",
            required_symbols=[],  # needs the rule, not a specific symbol
        ))

    # Fill rest with addition
    n_rest = n_exam - len(exam_questions)
    for _ in range(n_rest):
        if len(study_tokens) < 2:
            break
        a, b = rng.sample(study_tokens, 2)
        exam_questions.append(ExamQuestion(
            question_text=f"What is {a} + {b}?",
            answer=str(mapping[a] + mapping[b]),
            question_type="addition",
            required_symbols=[a, b],
        ))

    rng.shuffle(exam_questions)
    return study_items, exam_questions[:n_exam], mapping


# ---------------------------------------------------------------------------
# Unified environment
# ---------------------------------------------------------------------------

TaskType = Literal["mapping", "rules"]


@dataclass
class EpisodeData:
    """All data for one study→exam episode."""
    study_items: list[str]
    exam_questions: list[ExamQuestion]
    ground_truth: dict[str, int]
    task_type: TaskType


class StudyExamEnv:
    """
    Episodic environment: generates a fresh task each reset.

    Usage
    -----
    >>> env = StudyExamEnv(task_type="mapping", vocab_size=50)
    >>> episode = env.reset(seed=42)
    >>> for item in episode.study_items:
    ...     # agent decides store / not-store
    ...     pass
    >>> for q in episode.exam_questions:
    ...     # agent answers using memory
    ...     pass
    """

    def __init__(
        self,
        task_type: TaskType = "mapping",
        vocab_size: int = 50,
        n_study: int = 40,
        n_exam: int = 30,
        value_range: tuple[int, int] = (1, 200),
        distractor_ratio: float = 0.4,
    ):
        self.task_type = task_type
        self.vocab_size = vocab_size
        self.n_study = n_study
        self.n_exam = n_exam
        self.value_range = value_range
        self.distractor_ratio = distractor_ratio

    def reset(self, seed: int = 0) -> EpisodeData:
        """Sample a fresh episode with a new random task."""
        rng = random.Random(seed)
        if self.task_type == "mapping":
            study, exam, gt = _generate_mapping_task(
                rng, self.vocab_size, self.n_study, self.n_exam, self.value_range,
                distractor_ratio=self.distractor_ratio,
            )
        elif self.task_type == "rules":
            study, exam, gt = _generate_rule_task(
                rng, self.vocab_size, self.n_study, self.n_exam,
            )
        else:
            raise ValueError(f"Unknown task type: {self.task_type}")
        return EpisodeData(study, exam, gt, self.task_type)


def score_answer(predicted: str, expected: str) -> float:
    """Score a single answer. Returns 1.0 for correct, 0.0 otherwise."""
    pred = predicted.strip().lower()
    exp = expected.strip().lower()
    if pred == exp:
        return 1.0
    # Try numeric comparison for close answers
    try:
        if abs(float(pred) - float(exp)) < 0.5:
            return 1.0
    except (ValueError, TypeError):
        pass
    return 0.0
