# Copyright (c) 2026 YK Product. All rights reserved.
"""Technical term phonetic cleaning and vocabulary biasing utilities.

Addresses common acoustic mishearings from STT models on software engineering terminology,
such as 'topple' -> 'tuple', 'a sink' -> 'async', 'pie test' -> 'pytest', etc.

The cleaner runs after every Whisper transcription to silently fix phonetic errors
before the text reaches the question detector or the user.
"""

from __future__ import annotations

import re
from typing import Final

# ---------------------------------------------------------------------------
# Phonetic replacement table
# Each entry: (compiled pattern, replacement)
# Order matters — more specific patterns before generic ones.
# ---------------------------------------------------------------------------
_PHONETIC_REPLACEMENTS: Final[list[tuple[re.Pattern, str]]] = [

    # ── Python built-in types & data structures ─────────────────────────────
    (re.compile(r"\bnamed\s*topples?\b", re.IGNORECASE), "namedtuple"),
    (re.compile(r"\btopples\b", re.IGNORECASE), "tuples"),
    (re.compile(r"\btopple\b", re.IGNORECASE), "tuple"),
    (re.compile(r"\bde-?queue\b", re.IGNORECASE), "deque"),
    (re.compile(r"\bde-?q\b", re.IGNORECASE), "deque"),
    (re.compile(r"\bde-?cue\b", re.IGNORECASE), "deque"),
    (re.compile(r"\bde-?kyoo\b", re.IGNORECASE), "deque"),
    (re.compile(r"\bdict\s*comp\b", re.IGNORECASE), "dict comprehension"),
    (re.compile(r"\blist\s*comp\b", re.IGNORECASE), "list comprehension"),
    (re.compile(r"\bjen\s*erator\b", re.IGNORECASE), "generator"),

    # ── Async / Concurrency ───────────────────────────────────────────────────
    (re.compile(r"\b(a\s+sink|ay\s+sync|eight\s+sink|a\s+sync)\b", re.IGNORECASE), "async"),
    (re.compile(r"\ba\s*wait\b", re.IGNORECASE), "await"),
    (re.compile(r"\bco\s*routine\b", re.IGNORECASE), "coroutine"),
    (re.compile(r"\bco\s*routines\b", re.IGNORECASE), "coroutines"),
    (re.compile(r"\b(threading|thread\s*ing)\b", re.IGNORECASE), "threading"),
    (re.compile(r"\bGIL\b"), "GIL"),          # Global Interpreter Lock
    (re.compile(r"\bgill\b", re.IGNORECASE), "GIL"),

    # ── Python tooling ────────────────────────────────────────────────────────
    (re.compile(r"\b(pie\s*test|pi\s*test|pi\s*tests|pie\s*tests)\b", re.IGNORECASE), "pytest"),
    (re.compile(r"\b(pie\s*torch|pi\s*torch)\b", re.IGNORECASE), "PyTorch"),
    (re.compile(r"\b(pie\s*spark|pi\s*spark)\b", re.IGNORECASE), "PySpark"),
    (re.compile(r"\b(num\s*pie|num\s*py)\b", re.IGNORECASE), "NumPy"),
    (re.compile(r"\b(sci\s*pie|sci\s*py)\b", re.IGNORECASE), "SciPy"),
    (re.compile(r"\b(pandas|pan\s*das)\b", re.IGNORECASE), "pandas"),
    (re.compile(r"\bpy\s*thon\b", re.IGNORECASE), "Python"),
    (re.compile(r"\bvir\s*tu\s*al\s*en[vb]\b", re.IGNORECASE), "virtualenv"),
    (re.compile(r"\b(pip|p\.i\.p)\b"), "pip"),
    (re.compile(r"\bmy\s*py\b", re.IGNORECASE), "mypy"),

    # ── Databases & Caching ──────────────────────────────────────────────────
    (re.compile(r"\b(post\s*grass|post\s*gres|postgress|post\s*grey\s*s)\b", re.IGNORECASE), "PostgreSQL"),
    (re.compile(r"\bmy\s*s\s*q\s*l\b", re.IGNORECASE), "MySQL"),
    (re.compile(r"\bno\s+sequel\b", re.IGNORECASE), "NoSQL"),
    (re.compile(r"\b(mongo\s*d\s*b)\b", re.IGNORECASE), "MongoDB"),
    (re.compile(r"\bred\s*is\b", re.IGNORECASE), "Redis"),
    (re.compile(r"\bkas\s*sandra\b", re.IGNORECASE), "Cassandra"),
    (re.compile(r"\belastic\s*search\b", re.IGNORECASE), "Elasticsearch"),
    (re.compile(r"\bdyna\s*m\s*o\s*d\s*b\b", re.IGNORECASE), "DynamoDB"),
    (re.compile(r"\b(s\s*q\s*lite|sequel\s*lite)\b", re.IGNORECASE), "SQLite"),
    (re.compile(r"\bsql\s*alchemy\b", re.IGNORECASE), "SQLAlchemy"),
    (re.compile(r"\b(o\s*r\s*m)\b", re.IGNORECASE), "ORM"),

    # ── Web Frameworks ────────────────────────────────────────────────────────
    (re.compile(r"\b(d\s*jango|d\s+jango|jan\s*go)\b", re.IGNORECASE), "Django"),
    (re.compile(r"\bfast\s*a\s*p\s*i\b", re.IGNORECASE), "FastAPI"),
    (re.compile(r"\bflask\b", re.IGNORECASE), "Flask"),
    (re.compile(r"\bexpress\s*(js|j\s*s)?\b", re.IGNORECASE), "Express.js"),
    (re.compile(r"\bnext\s*(js|j\s*s)\b", re.IGNORECASE), "Next.js"),
    (re.compile(r"\breact\s*(js|j\s*s)?\b", re.IGNORECASE), "React"),
    (re.compile(r"\bvue\s*(js|j\s*s)?\b", re.IGNORECASE), "Vue.js"),
    (re.compile(r"\bangular\s*(js|j\s*s)?\b", re.IGNORECASE), "Angular"),
    (re.compile(r"\bspring\s*boot\b", re.IGNORECASE), "Spring Boot"),
    (re.compile(r"\bhi\s*ber\s*nate\b", re.IGNORECASE), "Hibernate"),

    # ── Infrastructure & DevOps ───────────────────────────────────────────────
    (re.compile(r"\b(dock\s*err|dock\s*her|docker)\b", re.IGNORECASE), "Docker"),
    (re.compile(r"\b(cooper\s*netties|kuber\s*netes|cooper\s*netes|kuber\s*netties)\b", re.IGNORECASE), "Kubernetes"),
    (re.compile(r"\bk\s*8\s*s\b", re.IGNORECASE), "K8s"),
    (re.compile(r"\bhelm\b", re.IGNORECASE), "Helm"),
    (re.compile(r"\bterraform\b", re.IGNORECASE), "Terraform"),
    (re.compile(r"\bans\s*ible\b", re.IGNORECASE), "Ansible"),
    (re.compile(r"\bjen\s*kins\b", re.IGNORECASE), "Jenkins"),
    (re.compile(r"\bget\s*hub\s*actions\b", re.IGNORECASE), "GitHub Actions"),
    (re.compile(r"\bc\s*i\s*/\s*c\s*d\b", re.IGNORECASE), "CI/CD"),
    (re.compile(r"\bsee\s+eye\s+see\s+dee\b", re.IGNORECASE), "CI/CD"),
    (re.compile(r"\bcelery\b", re.IGNORECASE), "Celery"),
    (re.compile(r"\bsalary\s+(worker|task|queue|broker)\b", re.IGNORECASE), r"Celery \1"),
    (re.compile(r"\brab\s*bit\s*m\s*q\b", re.IGNORECASE), "RabbitMQ"),
    (re.compile(r"\bkafka\b", re.IGNORECASE), "Kafka"),
    (re.compile(r"\bnginx\b", re.IGNORECASE), "Nginx"),
    (re.compile(r"\bengine\s*x\b", re.IGNORECASE), "Nginx"),
    (re.compile(r"\bapa\s*che\b", re.IGNORECASE), "Apache"),
    (re.compile(r"\bgunicorn\b", re.IGNORECASE), "Gunicorn"),

    # ── Cloud Platforms ───────────────────────────────────────────────────────
    (re.compile(r"\b(a\s*w\s*s)\b", re.IGNORECASE), "AWS"),
    (re.compile(r"\b(g\s*c\s*p)\b", re.IGNORECASE), "GCP"),
    (re.compile(r"\bazure\b", re.IGNORECASE), "Azure"),
    (re.compile(r"\blambda\b", re.IGNORECASE), "Lambda"),
    (re.compile(r"\bec\s*2\b", re.IGNORECASE), "EC2"),
    (re.compile(r"\bs\s*3\b"), "S3"),
    (re.compile(r"\brds\b", re.IGNORECASE), "RDS"),
    (re.compile(r"\bcloud\s*front\b", re.IGNORECASE), "CloudFront"),

    # ── Testing ───────────────────────────────────────────────────────────────
    (re.compile(r"\bplay\s*right\b", re.IGNORECASE), "Playwright"),
    (re.compile(r"\bsele\s*nium\b", re.IGNORECASE), "Selenium"),
    (re.compile(r"\bjest\b", re.IGNORECASE), "Jest"),
    (re.compile(r"\bmock\b", re.IGNORECASE), "mock"),
    (re.compile(r"\bunit\s*test\b", re.IGNORECASE), "unittest"),
    (re.compile(r"\bt\s*d\s*d\b", re.IGNORECASE), "TDD"),

    # ── Web & Auth protocols ──────────────────────────────────────────────────
    (re.compile(r"\b(jay\s*son|j\s*son)\b", re.IGNORECASE), "JSON"),
    (re.compile(r"\b(oh\s+auth|o\s+auth|oath\s+2|oh\s+auth\s+2|o\s*auth\s*2)\b", re.IGNORECASE), "OAuth2"),
    (re.compile(r"\bj\s*w\s*t\b", re.IGNORECASE), "JWT"),
    (re.compile(r"\brest\s*ful\b", re.IGNORECASE), "RESTful"),
    (re.compile(r"\brest\s*api\b", re.IGNORECASE), "REST API"),
    (re.compile(r"\bgraph\s*q\s*l\b", re.IGNORECASE), "GraphQL"),
    (re.compile(r"\bweb\s*socket\b", re.IGNORECASE), "WebSocket"),
    (re.compile(r"\bhttp\s*s\b", re.IGNORECASE), "HTTPS"),
    (re.compile(r"\bcors\b", re.IGNORECASE), "CORS"),
    (re.compile(r"\bcsrf\b", re.IGNORECASE), "CSRF"),
    (re.compile(r"\bssl\b", re.IGNORECASE), "SSL"),
    (re.compile(r"\btls\b", re.IGNORECASE), "TLS"),

    # ── Version Control ───────────────────────────────────────────────────────
    (re.compile(r"\b(git\s*hub|get\s*hub)\b", re.IGNORECASE), "GitHub"),
    (re.compile(r"\b(git\s*lab|get\s*lab)\b", re.IGNORECASE), "GitLab"),
    (re.compile(r"\bbit\s*bucket\b", re.IGNORECASE), "Bitbucket"),

    # ── CS Concepts ───────────────────────────────────────────────────────────
    (re.compile(r"\bO\s*of\s*n\b"), "O(n)"),
    (re.compile(r"\bO\s*of\s*log\s*n\b"), "O(log n)"),
    (re.compile(r"\bO\s*of\s*n\s*squared\b"), "O(n²)"),
    (re.compile(r"\bhash\s*map\b", re.IGNORECASE), "hashmap"),
    (re.compile(r"\blinked\s*list\b", re.IGNORECASE), "linked list"),
    (re.compile(r"\bbinary\s*tree\b", re.IGNORECASE), "binary tree"),
    (re.compile(r"\bdepth\s*first\b", re.IGNORECASE), "depth-first"),
    (re.compile(r"\bbreadth\s*first\b", re.IGNORECASE), "breadth-first"),
    (re.compile(r"\bdijkstra\b", re.IGNORECASE), "Dijkstra"),
    (re.compile(r"\bmic\s*ro\s*services?\b", re.IGNORECASE), "microservices"),
    (re.compile(r"\bmon\s*o\s*lith\b", re.IGNORECASE), "monolith"),
    (re.compile(r"\bload\s*balanc", re.IGNORECASE), "load balanc"),
    (re.compile(r"\bcach(e|ing)\b", re.IGNORECASE), r"cach\1"),
    (re.compile(r"\bsharding\b", re.IGNORECASE), "sharding"),
    (re.compile(r"\breplica(tion)?\b", re.IGNORECASE), r"replica\1"),
    (re.compile(r"\brace\s*condition\b", re.IGNORECASE), "race condition"),
    (re.compile(r"\bdead\s*lock\b", re.IGNORECASE), "deadlock"),
]

# ---------------------------------------------------------------------------
# Standard baseline technical seed for Whisper initial_prompt
#
# A rich initial_prompt shifts Whisper's prior probability toward technical
# vocabulary — dramatically reducing phonetic mishearings for domain words.
# ---------------------------------------------------------------------------
BASE_TECH_INITIAL_PROMPT: Final[str] = (
    "Software engineering technical interview. "
    "Python, Java, TypeScript, JavaScript, SQL, Bash. "
    "Lists, tuples, dicts, sets, deque, namedtuple, generators, iterators. "
    "Async, await, coroutine, threading, multiprocessing, GIL. "
    "Django, FastAPI, Flask, REST API, GraphQL, WebSocket, JSON, JWT, OAuth2. "
    "PostgreSQL, MySQL, SQLite, Redis, MongoDB, Cassandra, Elasticsearch. "
    "Docker, Kubernetes, K8s, Helm, CI/CD, Jenkins, GitHub Actions, Terraform. "
    "Pytest, unittest, Selenium, Playwright, TDD, mocking. "
    "AWS, GCP, Azure, Lambda, EC2, S3. "
    "Microservices, monolith, load balancing, caching, sharding, replication. "
    "NumPy, pandas, PyTorch, PySpark, Celery, RabbitMQ, Kafka, Nginx. "
    "Big O, hash map, linked list, binary tree, depth-first, breadth-first, Dijkstra."
)


def clean_technical_speech(text: str) -> str:
    """Normalize common acoustic mishearings of technical terms in transcribed speech.

    Args:
        text: Raw transcribed text from STT.

    Returns:
        Cleaned text with technical terminology restored.
    """
    if not text:
        return text

    cleaned = text
    for pattern, replacement in _PHONETIC_REPLACEMENTS:
        cleaned = pattern.sub(replacement, cleaned)

    return cleaned
