from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import random


@dataclass
class AssetEvent:
    timestamp: str
    asset_id: str
    zone: str
    previous_zone: str
    authorized: bool
    x: float
    y: float
    icu_co2_ppm: float


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AssetPublisher:
    def __init__(self, seed: int = 41) -> None:
        self.rng = random.Random(seed)
        self.asset_zones = {"V1": "ICU", "V2": "ICU", "V3": "general"}

    async def publish(self, queue: asyncio.Queue[AssetEvent], interval_seconds: float = 0.8) -> None:
        while True:
            icu_co2 = max(450.0, self.rng.gauss(760, 120))
            if self.rng.random() < 0.20:
                icu_co2 += self.rng.uniform(90, 220)
            for asset_id, prev_zone in list(self.asset_zones.items()):
                if prev_zone == "ICU":
                    zone = "general" if self.rng.random() < 0.25 else "ICU"
                else:
                    zone = "ICU" if self.rng.random() < 0.45 else "general"
                authorized = not (prev_zone == "ICU" and zone == "general" and self.rng.random() < 0.4)
                event = AssetEvent(
                    timestamp=now_iso(),
                    asset_id=asset_id,
                    zone=zone,
                    previous_zone=prev_zone,
                    authorized=authorized,
                    x=round((8 if zone == "ICU" else 22) + self.rng.uniform(-4, 4), 2),
                    y=round(9 + self.rng.uniform(-5, 5), 2),
                    icu_co2_ppm=round(icu_co2, 2),
                )
                await queue.put(event)
                self.asset_zones[asset_id] = zone
            await asyncio.sleep(interval_seconds)


class SupervisorRuleEngine:
    """Event-driven rule:
    If a ventilator moves ICU -> general without authorization and ICU CO2 > 800 ppm,
    trigger supervisor alert.
    """

    async def consume(self, queue: asyncio.Queue[AssetEvent]) -> None:
        while True:
            event = await queue.get()
            self.evaluate(event)
            queue.task_done()

    def evaluate(self, event: AssetEvent) -> None:
        if (
            event.previous_zone == "ICU"
            and event.zone == "general"
            and not event.authorized
            and event.icu_co2_ppm > 800
        ):
            print(
                "ALERT",
                {
                    "timestamp": event.timestamp,
                    "asset_id": event.asset_id,
                    "message": "Unauthorized ventilator transfer while ICU CO2 is high",
                    "co2_ppm": event.icu_co2_ppm,
                    "x": event.x,
                    "y": event.y,
                },
            )


async def main(runtime_seconds: int = 30) -> None:
    queue: asyncio.Queue[AssetEvent] = asyncio.Queue()
    publisher = AssetPublisher(seed=41)
    engine = SupervisorRuleEngine()

    pub_task = asyncio.create_task(publisher.publish(queue))
    consume_task = asyncio.create_task(engine.consume(queue))
    print(f"Running IoT Pub/Sub demo for {runtime_seconds}s...")
    try:
        await asyncio.sleep(runtime_seconds)
    finally:
        pub_task.cancel()
        consume_task.cancel()
        await asyncio.gather(pub_task, consume_task, return_exceptions=True)
        print("Demo stopped.")


if __name__ == "__main__":
    asyncio.run(main(runtime_seconds=30))
