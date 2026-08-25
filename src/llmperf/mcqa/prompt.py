"""The evaluation prompt.

Copied from the fine-tuning project that produced the comparison numbers.
It is raw text rather than a chat template, so the same string works through
transformers and vLLM without either engine reformatting it. The six
demonstrations are checked against the evaluation split at load time; a demo
that leaked into the test set would inflate every accuracy in the report.
"""

import hashlib

TEMPLATE = """System: You are an elite, board-certified expert in Medical Pathology. Your task is to evaluate clinical and pathological multiple-choice questions with absolute medical accuracy.

### strict_rules:
1. Analyze the question and the four options carefully.
2. Output ONLY the single correct letter (A, B, C, or D).
3. DO NOT output any explanations, rationale, punctuation, or preamble.
4. Failure to adhere to these format constraints will result in system failure.
5. Think step-by-step through the pathological mechanisms before answering.

---
### demonstration_examples:

[Question]:
RBC contains?
[Options]:
A. Iron
B. Folic acid
C. Vitamin C
D. Biotin
[Answer]:
A

[Question]:
Fibrosis is due to -
[Options]:
A. TNF -a
B. TGF-b
C. IL-7
D. IL-10
[Answer]:
B

[Question]:
Ability of stem cells to cross barrier of differentiation to transform into a cell of another lineage expressing the molecular characteristics of different cell type with the ability to perform the function of the new cell type is referred as:
[Options]:
A. De differentiation
B. Re differentiation
C. Trans-differentiation
D. Sub differentiation
[Answer]:
C

[Question]:
Severe hypovolemic shock occurs when blood volume less is -
[Options]:
A. > 10 %
B. > 20 %
C. > 30 %
D. > 40%
[Answer]:
D

[Question]:
Neurologic abnormalities have been noted in about one-third of patients with AIDS. Which of the following is NOT seen in HIV involvement of CNS?
[Options]:
A. Perivascular giant cell
B. Vacuolar degeneration of post column
C. Microglial nodule formation
D. Inclusion bodies
[Answer]:
D

[Question]:
The worst prognosis for renal cell carcinoma is
[Options]:
A. Vascular invasion
B. Associated with hypercalcemia
C. Presence of Hematuria
D. Size more than 5 cm.
[Answer]:
A

---
### current_task:
[Question]:
{question}
[Options]:
A. {opa}
B. {opb}
C. {opc}
D. {opd}
[Answer]:
"""

# text the model must continue after; the answer letter follows it
RESPONSE_MARKER = "[Answer]:\n"

DEMO_QUESTIONS = (
    "RBC contains?",
    "Fibrosis is due to -",
    "Ability of stem cells to cross barrier of differentiation to transform into a cell "
    "of another lineage expressing the molecular characteristics of different cell type "
    "with the ability to perform the function of the new cell type is referred as:",
    "Severe hypovolemic shock occurs when blood volume less is -",
    "Neurologic abnormalities have been noted in about one-third of patients with AIDS. "
    "Which of the following is NOT seen in HIV involvement of CNS?",
    "The worst prognosis for renal cell carcinoma is",
)


def template_hash() -> str:
    """Recorded in every artifact; a changed prompt invalidates comparisons."""
    return hashlib.sha256(TEMPLATE.encode()).hexdigest()[:16]


def render(item: dict) -> str:
    return TEMPLATE.format(question=item["question"], opa=item["opa"],
                           opb=item["opb"], opc=item["opc"], opd=item["opd"])


def demo_overlap(items: list) -> list:
    """Evaluation questions that also appear as demonstrations."""
    demos = {q.strip().lower() for q in DEMO_QUESTIONS}
    return [it["question_id"] for it in items
            if str(it["question"]).strip().lower() in demos]


def assert_no_demo_leak(items: list) -> None:
    overlap = demo_overlap(items)
    if overlap:
        raise ValueError(f"demonstration questions appear in the eval split: {overlap}")
