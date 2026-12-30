"""Build one paper-specific assignment without another model call."""

from app.schemas import ReaderOutput, ReviewLens


def review_assignment(reader: ReaderOutput) -> ReviewLens:
    questions = ["Which claims exceed their supporting evidence?",
                 "What would distinguish a research gap from an engineering improvement?"]
    for field, question in (
        (reader.claims, "What assumptions constrain this claim?"),
        (reader.experiments_and_ablations, "Which conditions remain outside this evaluation?"),
        (reader.limitations, "Does this limitation leave a meaningful question?"),
    ):
        if field:
            fact = field[0]
            questions.append(f"{question} (p.{fact.page}: {fact.quote[:180]})")
    if not reader.experiments_and_ablations:
        questions.append("Assess the argument, assumptions and scope before requesting empirical tests.")
    return ReviewLens(
        id="review", name="Critical review", questions=questions,
        description="Adapt the review to the paper's type, claims and methods.",
        rationale="Investigate weaknesses beyond the authors' stated limitations.",
    )
