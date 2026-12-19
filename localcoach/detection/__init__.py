# Copyright (c) 2026 YK Product. All rights reserved.
"""Detection module for LocalCoach.

Provides real-time question detection, classification, and fragment segmentation.
"""

from localcoach.detection.question_detector import QuestionDetector
from localcoach.detection.segmenter import QuestionSegmenter

__all__ = [
    "QuestionDetector",
    "QuestionSegmenter",
]
