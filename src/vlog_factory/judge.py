"""Accept or reject each generated asset."""

import io
import re
from typing import Any, Protocol

from PIL import Image, ImageStat
from pydantic import BaseModel, Field, model_validator
from pydantic_ai import BinaryContent

from vlog_factory.config import Role
from vlog_factory.llm import LLM, prompt
from vlog_factory.manifest import Attempt, digest
from vlog_factory.records import Scene
from vlog_factory.storage import Storage


class Verdict(BaseModel):
    passed: bool
    reasons: list[str] = []
    fix: str = ""  # added to the prompt on the next attempt
    usd: float = 0.0
    judge: str = "technical"  # what decided: a model and its prompt version, or the file checks
    answers: dict[str, Any] = {}  # everything the judge model said


class Judge(Protocol):
    def review(self, role: Role, scene: Scene, attempt: Attempt, data: bytes) -> Verdict: ...


class FakeJudge:
    """Rejects a fixed, repeatable share of attempts, so fake runs exercise the retry path."""

    def __init__(self, fail_percent: int = 8) -> None:
        self.fail_percent = fail_percent

    def review(self, role: Role, scene: Scene, attempt: Attempt, data: bytes) -> Verdict:
        if int(digest([role, scene.id, attempt.number])[:8], 16) % 100 >= self.fail_percent:
            return Verdict(passed=True)
        return Verdict(passed=False, reasons=["simulated defect"], fix="Show the character clearly.")


NUMBERS = dict(
    zip("zero one two three four five six seven eight nine ten".split(), map(str, range(11)), strict=True)
)
MAX_WORD_ERRORS = 0.3


def words(text: str) -> list[str]:
    """Lower-case words without punctuation. Whisper may write "one" as "1", so both become "1"."""
    found = re.findall(r"[a-z0-9']+", text.lower().replace("\u2019", "'"))
    return [NUMBERS.get(word, word) for word in found]


def word_error_rate(script: str, heard: str) -> float:
    """Word insertions, deletions and substitutions, divided by the script's length."""
    expected, actual = words(script), words(heard)
    row = list(range(len(actual) + 1))
    for i, word in enumerate(expected, 1):
        previous, row[0] = row[0], i
        for j, other in enumerate(actual, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (word != other))
    return row[-1] / max(1, len(expected))


class TechnicalJudge:
    """Checks that a file is complete and usable. It does not look at what a picture shows."""

    def review(self, role: Role, scene: Scene, attempt: Attempt, data: bytes) -> Verdict:
        check = {"image": self._image, "speech": self._speech, "video": self._video}[role]
        problems = check(scene, attempt, data)
        return Verdict(passed=not problems, reasons=problems)

    def _image(self, scene: Scene, attempt: Attempt, data: bytes) -> list[str]:
        try:
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                size, spread = image.size, max(ImageStat.Stat(image.convert("RGB")).stddev)
        except (OSError, SyntaxError) as error:
            return [f"not a readable image: {error}"]
        problems = []
        if size != (attempt.settings["width"], attempt.settings["height"]):
            problems.append(f"wrong size: {size[0]}x{size[1]}")
        if spread < 5:
            problems.append("blank image")
        return problems

    def _speech(self, scene: Scene, attempt: Attempt, data: bytes) -> list[str]:
        problems = []
        if not (data.startswith(b"ID3") or data[:1] == b"\xff"):
            problems.append("not an MP3 file")
        checks = attempt.checks
        if not checks:
            return [*problems, "the worker recorded no audio checks"]
        if checks["rms"] < 0.005:
            problems.append("silent audio")
        count = len(words(scene.narration_text))
        if not count / 5 <= checks["duration_s"] <= count + 3:
            problems.append(f"unlikely length: {checks['duration_s']} s for {count} words")
        errors = word_error_rate(scene.narration_text, checks["transcript"])
        if errors > MAX_WORD_ERRORS:
            problems.append(f"{errors:.0%} of words differ. Heard: {checks['transcript']}")
        return problems

    def _video(self, scene: Scene, attempt: Attempt, data: bytes) -> list[str]:
        problems = []
        if data[4:8] != b"ftyp" or b"moov" not in data:
            problems.append("not a complete MP4 file")
        if attempt.checks.get("frames") != attempt.settings["num_frames"]:
            problems.append(f"wrong frame count: {attempt.checks.get('frames')}")
        return problems


class Answers(BaseModel):
    """What a judge model fills in. The pass or fail is worked out here, not by the model."""

    seen: str = Field(min_length=1, description="What is actually visible.")
    problems: list[str] = Field(description="Each fault a viewer would notice. Empty if none.")
    fix: str = Field(default="", max_length=300, description="What to show instead. Empty if none.")

    @property
    def failed(self) -> list[str]:
        return [name for name, value in self if value is False]

    @model_validator(mode="after")
    def says_what_to_change(self):
        if self.failed and not (self.problems and self.fix.strip()):
            raise ValueError("If any answer is false, name the problem and write a fix.")
        return self


class ImageAnswers(Answers):
    right_character: bool
    right_clothes: bool
    right_activity: bool
    right_place: bool
    clean: bool
    sound_body: bool


class VideoAnswers(Answers):
    same_character: bool
    sound_body: bool
    follows_motion: bool
    clean: bool


STILLS = ("first", "early", "middle", "late", "last")


def shrink(data: bytes, width: int) -> BinaryContent:
    """A smaller JPEG costs fewer tokens and still shows every fault worth rejecting."""
    with Image.open(io.BytesIO(data)) as image:
        small = image.convert("RGB")
    small.thumbnail((width, width))
    buffer = io.BytesIO()
    small.save(buffer, "JPEG", quality=90)
    return BinaryContent(data=buffer.getvalue(), media_type="image/jpeg")


class VisionJudge:
    """The file checks first, because they are free. Then a model looks at the picture or clip."""

    def __init__(self, llm: LLM, storage: Storage) -> None:
        self.llm = llm
        self.storage = storage
        self.technical = TechnicalJudge()

    def review(self, role: Role, scene: Scene, attempt: Attempt, data: bytes) -> Verdict:
        verdict = self.technical.review(role, scene, attempt, data)
        if role == "speech" or not verdict.passed:
            return verdict
        brief = (
            f"Characters and clothes: {scene.character_description}.\n"
            f"Activity: {scene.activity}.\nPlace: {scene.location}.\nTime: {scene.time_of_day}."
        )
        if role == "image":
            version, shape, content = "judge-image-v1", ImageAnswers, [brief, shrink(data, 1024)]
        else:
            version, shape = "judge-video-v1", VideoAnswers
            content = [brief, *self._frames(attempt)]
        answers, usd = self.llm.ask(prompt(version), content, shape)
        return Verdict(
            passed=not answers.failed,
            reasons=[f"{', '.join(answers.failed)}: {'; '.join(answers.problems)}"] if answers.failed else [],
            fix=answers.fix.strip() if answers.failed else "",
            usd=usd,
            judge=f"{self.llm.name} {version}",
            answers=answers.model_dump(),
        )

    def _frames(self, attempt: Attempt) -> list[Any]:
        content: list[Any] = []
        keys = attempt.checks.get("stills", {})
        for name in STILLS:
            if name in keys:
                frame = self.storage.get(keys[name])
                if frame is None:
                    raise FileNotFoundError(f"The {name} frame is missing from storage: {keys[name]}")
                content += [f"Frame: {name}", shrink(frame, 896)]
        if len(content) < 4:
            raise ValueError("The video worker saved too few still frames to judge.")
        return content
