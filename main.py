"""CLI entrypoint for QwenImageAgent."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from agent import QwenImageAgent, UserContext


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Qwen-Image-Agent CLI")
    p.add_argument("--prompt", "-p", required=True, help="User prompt")
    p.add_argument("--negative", "-n", default="", help="Negative prompt")
    p.add_argument("--reference", "-r", action="append", default=[], help="Reference image path (repeatable)")
    p.add_argument("--output-dir", "-o", default="./outputs", help="Output directory")
    p.add_argument("--user-id", "-u", default="cli_user")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--cfg", type=float, default=1.0)
    p.add_argument("--verbose", "-v", action="store_true")
    p.add_argument("--trajectory", action="store_true", help="Dump full trajectory JSON to stderr at the end")
    return p.parse_args()


async def main() -> int:
    args = parse_args()
    setup_logging(args.verbose)

    agent = QwenImageAgent()
    user_ctx = UserContext(
        prompt=args.prompt,
        reference_images=args.reference,
        user_id=args.user_id,
        negative_prompt=args.negative,
        seed=args.seed,
        steps=args.steps,
        cfg=args.cfg,
    )

    try:
        result = await agent.run(user_ctx, output_dir=args.output_dir)
    except Exception as e:
        logging.exception("Agent failed")
        return 1

    print()
    print("=" * 60)
    print(f"Final prompt: {result.final_prompt}")
    print(f"Final image:  {result.final_image_path}")
    print(f"Feedback rounds: {len(result.feedback_history)}")
    for fb in result.feedback_history:
        print(f"  - {fb}")
    if args.trajectory:
        json.dump(result.trajectory, sys.stderr, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
