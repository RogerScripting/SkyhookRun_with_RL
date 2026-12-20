from collections import deque


BOSS_LESSONS = tuple(
    (kind, phase)
    for kind in ("balanced", "heavy", "fast", "unstable")
    for phase in (1, 2, 3, 0)
)


def boss_lesson_name(lesson):
    kind, phase = lesson
    return f"boss_{kind}_{phase or 'full'}"


def lesson_catalog(config):
    curriculum = config["curriculum"]
    lessons = [(stage, None) for stage in range(4)]
    lessons.extend((4, lesson) for lesson in BOSS_LESSONS)
    lesson_names = {
        boss_lesson_name(boss) if boss else curriculum[stage]["name"]: (stage, boss)
        for stage, boss in lessons
    }
    charger_practice = (3, ("charger", 0))
    lesson_names["charger"] = charger_practice
    return lessons, lesson_names, charger_practice


def restart_progress(checkpoint):
    return {
        **checkpoint,
        "stage": 0,
        "boss_index": 0,
        "curriculum_done": False,
        "successes": [],
        "rollout": [],
    }


class Curriculum:
    def __init__(self, config, checkpoint):
        self.config = config
        self.lessons, self.names, self.charger = lesson_catalog(config)
        self.stage = checkpoint.get("stage", 0)
        self.boss_index = checkpoint.get("boss_index", 0)
        self.done = checkpoint.get("curriculum_done", False)
        self.successes = deque(maxlen=config["promotion_window"])
        if self.stage != 4 or "boss_index" in checkpoint:
            self.successes.extend(checkpoint.get("successes", []))

    @property
    def active(self):
        return self.stage, BOSS_LESSONS[self.boss_index] if self.stage == 4 else None

    @property
    def rate(self):
        return sum(self.successes) / len(self.successes) if self.successes else 0.0

    def name(self, lesson):
        stage, boss = lesson
        return boss_lesson_name(boss) if boss else self.config["curriculum"][stage]["name"]

    def select(self, episode, practice, random_index):
        if practice:
            return practice
        earlier = self.lessons.index(self.active)
        if earlier and episode % 5 == 0:
            return self.lessons[random_index(earlier)]
        return self.active

    def unlocked(self, lesson):
        if lesson == self.charger:
            return self.stage >= 3
        return self.lessons.index(lesson) <= self.lessons.index(self.active)

    def record(self, success):
        self.successes.append(success)
        return (len(self.successes) == self.successes.maxlen
                and self.rate >= self.config["promotion_success_rate"])

    def advance(self):
        if self.active == self.lessons[-1]:
            self.done = True
            return
        stage, boss = self.lessons[self.lessons.index(self.active) + 1]
        self.stage = stage
        self.boss_index = BOSS_LESSONS.index(boss) if boss else 0
        self.successes.clear()

    def checkpoint_fields(self):
        return {"stage": self.stage, "boss_index": self.boss_index,
                "curriculum_done": self.done, "successes": list(self.successes)}
