from pathlib import Path
import time

REWARD_VERSION = 6
COMBAT_DISTANCE = 800


class SkyhookEnv:
    """Browser lifecycle, fixed-step simulation, observations and reward."""

    def __init__(self, config):
        self.config = config
        self.game_url = Path(__file__).with_name("skyhook_run.html").as_uri()
        self.playwright = None
        self.browser = None
        self.page = None

    def __enter__(self):
        from playwright.sync_api import sync_playwright

        ticks = self.config["physics_ticks_per_action"]
        if type(ticks) is not int or not 1 <= ticks <= 120:
            raise ValueError("physics_ticks_per_action must be an integer from 1 to 120")
        self.ticks = ticks
        self.speed = self.config["train_speed"] if self.config["isTrain"] else 1
        if self.config["isTrain"] and self.speed != 0 and self.speed <= 1:
            raise ValueError("train_speed must be 0 (uncapped) or greater than 1")
        self.playwright = sync_playwright().start()
        try:
            options = {"headless": self.config["headless"]}
            channel = self.config.get("browser_channel")
            if channel:
                options["channel"] = channel
            self.browser = self.playwright.chromium.launch(**options)
            self.page = self.browser.new_page()
            self.page.goto(self.game_url + "?isTrain=true")
            self.page.wait_for_function("Boolean(window.skyhookRL)", timeout=10000)
            self.action_count = self.page.evaluate("window.skyhookRL.actionCount")
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        try:
            if self.browser:
                self.browser.close()
        finally:
            if self.playwright:
                self.playwright.stop()

    def reset(self, stage, boss_lesson=None):
        self.stage = stage
        self.boss_lesson = boss_lesson
        self.lesson = self.config["curriculum"][stage]
        self.previous = self.page.evaluate(
            "([stage,render,normalGame,bossLesson]) => window.skyhookRL.reset(stage,render,normalGame,bossLesson)",
            [stage, not self.config["headless"], not self.config["isTrain"], boss_lesson],
        )
        self.episode_steps = 0
        self.deadline = time.perf_counter()
        self.next_render = self.deadline
        self.done = False
        return self.previous["observation"], self.previous["mask"]

    def step(self, action):
        if self.done:
            raise RuntimeError("Call reset before stepping a finished episode")
        now = time.perf_counter()
        render = not self.config["headless"] and now >= self.next_render
        if render:
            self.next_render = now + 1 / 30
        current = self.page.evaluate(
            "([action,ticks,render,normalGame]) => window.skyhookRL.step(action,ticks,render,normalGame)",
            [action, self.ticks, render, not self.config["isTrain"]],
        )
        self.episode_steps += 1
        if self.stage == 0:
            success = current["distance"] >= self.lesson["target_distance"]
        elif self.stage == 1:
            success = current["captures"] > 0
        else:
            success = current["bossCleared"] if self.stage == 4 else current["kills"] > 0
        died = current["terminated"]
        combat_training = self.config["isTrain"] and self.stage == 3
        charger_practice = self.stage == 3 and self.boss_lesson == ("charger", 0)
        if combat_training:
            success = not died and current["throwKills"] > 0 and current["distance"] >= COMBAT_DISTANCE
        practice_finished = False
        if charger_practice:
            success = not died and current["chargerPasses"] >= 2 and current["distance"] >= COMBAT_DISTANCE
        elif self.boss_lesson:
            kind, phase = self.boss_lesson
            if phase == 3 and kind == "balanced":
                success = current["wallPasses"] >= 2
                practice_finished = current["bossCleared"]
            elif phase in (1, 2):
                target = 3 - phase if kind == "balanced" else phase + 1
                success = target in (current["bossPhase"], current["bossNextPhase"])
                if kind == "unstable":
                    practice_finished = success
                    success = success and current["playerGauge"] > 0
            success = success and not died
        terminated = died or practice_finished or (self.config["isTrain"] and success)
        truncated = self.config["isTrain"] and not terminated and self.episode_steps >= self.lesson["max_steps"]
        self.done = terminated or truncated
        weights = self.config["reward"]
        reward = (
            weights["distance"] * (current["distance"] - self.previous["distance"])
            + weights["score"] * (current["score"] - self.previous["score"])
            + weights["capture"] * (current["captures"] - self.previous["captures"])
            + weights["kill"] * (current["kills"] - self.previous["kills"])
            - weights["life_loss"] * max(0, self.previous["lives"] - current["lives"])
            - weights["death"] * died
            + weights["success"] * success
        )
        if self.config["isTrain"] and self.stage >= 2:
            captures = current["uniqueCaptures"] - self.previous["uniqueCaptures"]
            throw_kills = current["throwKills"] - self.previous["throwKills"]
            reward = 0.05 * captures + (0.5 if self.stage == 4 else 5.0) * throw_kills
            if combat_training:
                progress = current["distance"] - self.previous["distance"]
                first_throw_kill = self.previous["throwKills"] == 0 and current["throwKills"] > 0
                reward = 0.005 * progress + float(first_throw_kill) + 2.0 * success
                if charger_practice:
                    passes = current["chargerPasses"] - self.previous["chargerPasses"]
                    reward = 0.005 * progress + passes + 2.0 * success
            reward -= weights["life_loss"] * max(0, self.previous["lives"] - current["lives"])
            reward -= 2.0 * ((terminated or truncated) and not success)
            if self.stage == 4:
                reward += current["wallPasses"] - self.previous["wallPasses"]
                reward += 10.0 * (current["bossDamage"] - self.previous["bossDamage"])
                reward += 20.0 * success
            if self.boss_lesson and self.boss_lesson[0] == "unstable":
                reward += 0.1 * (current["playerGauge"] - self.previous["playerGauge"])
        self.previous = current
        if self.config["isTrain"] and self.speed:
            self.deadline = max(now, self.deadline) + self.ticks / (120 * self.speed)
            remaining = self.deadline - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
        return current["observation"], current["mask"], reward, terminated, truncated, {
            **current, "success": success
        }
