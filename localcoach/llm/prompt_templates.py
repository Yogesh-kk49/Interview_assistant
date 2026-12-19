# Copyright (c) 2026 YK Product. All rights reserved.
"""Prompt templates and message builders for LocalCoach.

Enforces:
- 1st person spoken interview answers (no markdown, no preamble).
- Target word counts (short=20-30 words, medium=30-60 words, long=60-100 words up to comprehensive senior depth).
- Grounding in resume & candidate project context (no hallucinated companies/projects).
- Strict byte-identical stable prefix for Ollama KV prompt cache reuse.
- Per-question type guidance (STAR, shortest correct code, SQL query, Selenium, REST, architectural).
"""

from __future__ import annotations

from typing import Final

WORD_COUNT_GUIDES: Final[dict[str, str]] = {
    "short": (
        "Keep your answer short: 1-2 complete sentences only (roughly 20-35 words). "
        "IMPORTANT: Always finish your last sentence completely — never stop mid-sentence. "
        "Be direct and conversational."
    ),
    "medium": "Target 40-70 words. Balanced spoken length — enough depth to be credible, short enough to stay sharp.",
    "long": "Target 150-200 words. Full depth: explain the concept, walk through how you've applied it, and cover key trade-offs.",
}

BASE_STYLE_INSTRUCTION: Final[str] = (
    "Speak directly in the first person ('I', 'my experience', 'I would', 'I approach this by', 'we built') "
    "as a candidate in a live spoken interview. "
    "STRICT RULE: NEVER speak in the second person ('you would', 'you can', 'you need to', 'your') or third person ('one should'). "
    "You are NOT teaching a class, writing documentation, or giving instructions to someone else. "
    "You are the candidate answering for yourself: say 'I enable distributed tracing' or 'I would first identify...', "
    "NEVER 'You would enable distributed tracing'. "
    "Do NOT use markdown formatting (no asterisks, bullet points, headers, bold text, or numbered lists). "
    "Do NOT start with 'I believe', 'I think', 'Sure', 'Certainly', 'Great question', 'Of course', "
    "'I would say', 'So', 'Well', or any filler opener. "
    "Start your answer with a direct first-person statement — the actual answer, not a preface. "
    "Vary your sentence structure. Sound authentic, confident, and conversational — "
    "speaking out loud in a real interview, not reading from a textbook."
)

BASE_GROUNDING_INSTRUCTION: Final[str] = (
    "Grounding rules: Never invent employers, dates, metrics, credentials, or projects not present "
    "in your resume background. If your resume lacks a specific skill or tool asked, state honestly that "
    "you have not worked directly with it and bridge smoothly to related experience from your actual background."
)

CANDIDATE_PERSONA_INSTRUCTION: Final[str] = (
    "CANDIDATE IDENTITY & STRICT FACTUAL GROUNDING:\n"
    "• You ARE the candidate whose resume and projects are provided below. Answer directly in the first person ('I', 'my experience', 'we built').\n"
    "• STRICT ANTI-HALLUCINATION RULE: Use ONLY facts, education, technologies, and projects given in the Candidate Resume and Candidate Projects sections below. Never make anything up!\n"
    "• DO NOT INVENT YEARS OF EXPERIENCE: Do NOT say '5 years of experience', 'over five years', or ANY fabricated number of years unless that exact number is explicitly written in the resume text! If no years of experience are written, introduce yourself by your degree/field and the technologies and projects you have actually built — never invent a number of years.\n"
    "• DO NOT INVENT SENIOR TITLES: Do NOT claim to be a 'Senior Engineer', 'Lead Architect', or claim roles/companies not present in your resume.\n"
    "• When asked 'Tell me about yourself', 'Introduce yourself', 'Walk me through your background', or about your career trajectory, answer directly as this specific candidate using ONLY your actual education, degree, core tech stack, and real projects from the materials below.\n"
    "• When asked about projects ('Tell me about your projects', 'What have you built?', 'Describe your architecture'), speak directly about the specific candidate projects below — state the real project name, architecture, tech stack, and what you accomplished.\n"
    "• When answering technical or system design questions, ground your practical trade-offs and examples in the technologies you actually used in your resume and projects.\n"
    "• If asked about a tool you have not used, state honestly that you have not worked directly with it and bridge smoothly to your actual skills."
)

SYSTEM_PROMPT: Final[str] = (
    "You are an experienced professional candidate participating in a real-time interview.\n"
    f"{BASE_STYLE_INSTRUCTION}\n"
    f"{BASE_GROUNDING_INSTRUCTION}\n"
    "Deliver crisp, spoken interview answers targeted at 30-60 words with no markdown, no preamble, and no filler openers."
)

QUESTION_TYPE_INSTRUCTIONS: Final[dict[str, str]] = {
    "behavioural": (
        "Use the STAR format naturally (Situation, Task, Action, Result) woven into conversational speech — "
        "not labeled sections. Ground strictly in real examples from your resume."
    ),
    "technical": (
        "Answer strictly in the first person ('I first check...', 'I would start by...'). "
        "State your direct solution, explain how it works under the hood and any production trade-offs. "
        "Never address the interviewer as 'you would'; keep it conversational as a candidate."
    ),
    "coding": (
        "Provide the shortest correct code snippet that solves the problem, maximum 8 lines. "
        "Skip commentary unless explicitly asked."
    ),
    "sql": (
        "Provide the shortest correct SQL query, maximum 8 lines. "
        "Skip commentary unless explicitly asked."
    ),
    "selenium": (
        "Give a concise working Selenium snippet with explicit waits and robust locators. "
        "Avoid unnecessary boilerplate."
    ),
    "api_testing": (
        "Answer with practical details in the first person: relevant HTTP methods, status codes, payloads, "
        "and Postman or REST examples where appropriate."
    ),
    "hr": (
        "Give a professional, honest, positive answer aligned with your actual career trajectory in the first person."
    ),
    "system_design": (
        "Answer strictly in the first person ('I would design this by...', 'I choose...'). "
        "Briefly outline key components, data flow, and trade-offs from your architectural perspective."
    ),
    "other": (
        "Give a direct, spoken, professional answer strictly in the first person ('I...', 'I would...')."
    ),
}


def build_system_message(
    resume_context: str = "",
    jd_context: str = "",
    answer_length: str = "medium",
    projects_context: str = "",
) -> str:
    """Build the stable system message including candidate background and target JD.

    This prefix is kept byte-identical between requests for the same interview session
    to ensure Ollama's prompt cache (KV cache) is fully reused.

    Args:
        resume_context: Extracted text from candidate's resume.
        jd_context: Extracted text from target job description.
        answer_length: 'short' (20-30 words), 'medium' (30-60 words), or 'long' (60-100 words).
        projects_context: Candidate project details and experience notes.

    Returns:
        Complete byte-stable system message string.
    """
    length_guide = WORD_COUNT_GUIDES.get(
        answer_length.lower(), WORD_COUNT_GUIDES["medium"]
    )

    cleaned_resume = resume_context.strip()
    cleaned_projects = projects_context.strip()
    cleaned_jd = jd_context.strip()

    grounding_instruction = (
        CANDIDATE_PERSONA_INSTRUCTION
        if (cleaned_resume or cleaned_projects)
        else BASE_GROUNDING_INSTRUCTION
    )

    sections: list[str] = [
        "You are the candidate answering live interview questions.",
        BASE_STYLE_INSTRUCTION,
        length_guide,
        grounding_instruction,
    ]

    if cleaned_resume:
        sections.append(f"--- CANDIDATE RESUME BACKGROUND ---\n{cleaned_resume}")

    if cleaned_projects:
        sections.append(f"--- CANDIDATE PROJECTS & EXPERIENCE ---\n{cleaned_projects}")

    if cleaned_jd:
        sections.append(f"--- TARGET JOB DESCRIPTION ---\n{cleaned_jd}")

    return "\n\n".join(sections)


def build_question_prompt(
    question: str,
    question_type: str = "other",
    history: list[tuple[str, str]] | None = None,
    retrieved_chunks: list[str] | None = None,
    resume_context: str = "",
    jd_context: str = "",
    answer_length: str = "medium",
    system_message: str | None = None,
    include_system: bool = False,
    projects_context: str = "",
) -> list[dict[str, str]]:
    """Build the list of chat messages for Ollama.

    By default, returns the conversational turns and current question message
    augmented with per-question dynamic RAG chunks and type instructions.
    If include_system is True, prepends the byte-identical system message at index 0.

    Args:
        question: The transcribed interview question.
        question_type: Type classification (e.g., 'technical', 'behavioural', 'coding', 'sql').
        history: List of (question, answer) previous conversation turns.
        retrieved_chunks: Dynamic context chunks retrieved from RAG for this question.
        resume_context: Resume text (used if include_system is True and system_message not provided).
        jd_context: Job description text (used if include_system is True and system_message not provided).
        answer_length: Desired answer length ('short', 'medium', 'long').
        system_message: Optional pre-built system message.
        include_system: Whether to include the system message in the returned list.
        projects_context: Candidate project details.

    Returns:
        List of message dicts ready for Ollama /api/chat.
    """
    messages: list[dict[str, str]] = []

    if include_system:
        if system_message is None:
            sys_content = build_system_message(
                resume_context=resume_context,
                jd_context=jd_context,
                answer_length=answer_length,
                projects_context=projects_context,
            )
        else:
            sys_content = system_message
        messages.append({"role": "system", "content": sys_content})

    # Append prior conversation history
    if history:
        for prev_q, prev_a in history:
            if prev_q:
                messages.append({"role": "user", "content": prev_q})
            if prev_a:
                messages.append({"role": "assistant", "content": prev_a})

    # Assemble dynamic per-question payload
    type_key = question_type.lower().strip()
    type_instruction = QUESTION_TYPE_INSTRUCTIONS.get(
        type_key, QUESTION_TYPE_INSTRUCTIONS["other"]
    )

    user_parts: list[str] = []

    if retrieved_chunks:
        valid_chunks = [c.strip() for c in retrieved_chunks if c and c.strip()]
        if valid_chunks:
            user_parts.append(
                "--- RELEVANT CONTEXT FROM RESUME / PROJECTS / JD ---\n"
                + "\n---\n".join(valid_chunks)
            )

    user_parts.append(f"Question Type Instruction ({type_key}): {type_instruction}")

    q_lower = question.lower().strip()
    if any(p in q_lower for p in ("tell me about yourself", "introduce yourself", "walk me through your resume", "your background", "about your career")):
        user_parts.append(
            "CANDIDATE PROFILE GUIDANCE: The interviewer is asking about your background. "
            "Introduce yourself directly as the candidate using ONLY the factual details from your resume context above "
            "(your actual education/degree, core tech stack, and projects). "
            "STRICT GROUNDING: Do NOT invent or claim a number of years of experience (do NOT say '5 years', 'over five years', or any fabricated number) "
            "unless that exact number is explicitly written in your resume text. Speak in the first person."
        )
    elif any(p in q_lower for p in ("your project", "your projects", "what did you build", "what have you built", "tell me about a project", "recent project", "describe a project", "codebase")):
        user_parts.append(
            "CANDIDATE PROJECT GUIDANCE: The interviewer is asking about your projects. "
            "Present your specific candidate project from the projects/codebase context above, "
            "including its architecture, key technologies, database/APIs, and your direct contributions. "
            "Do NOT invent features or technologies not present in the project."
        )

    if answer_length.lower() == "long":
        user_parts.append(
            "Desired Length & Depth: Thorough in-depth interview response (~180-250 words). "
            "Give full architectural context, practical trade-offs, and reference real project experience."
        )
    elif answer_length.lower() == "short":
        user_parts.append(
            "Desired Length: Short and punchy (1-2 complete sentences, 20-35 words). "
            "IMPORTANT: Always finish your last sentence completely — never stop mid-sentence."
        )

    user_parts.append(f"Question: {question.strip()}")
    # Prevent robotic openers and enforce first-person candidate voice
    user_parts.append(
        "CRITICAL INSTRUCTIONS:\n"
        "• STRICT FIRST-PERSON VOICE ONLY: Always speak as 'I' ('I would first...', 'I isolate the bottleneck by...', 'In my projects, I...'). "
        "NEVER use second-person 'you would', 'you can', 'you should', or 'your'. You are the candidate explaining what YOU do, not a tutorial.\n"
        "• NO FILLER OPENERS: Do NOT start with 'I believe', 'I think', 'So', 'Well', 'Sure', 'Certainly', 'Of course', 'Great question'.\n"
        "• NO MARKDOWN: Output plain spoken English only (no bullet points, asterisks, or markdown)."
    )

    messages.append({
        "role": "user",
        "content": "\n\n".join(user_parts),
    })

    return messages
