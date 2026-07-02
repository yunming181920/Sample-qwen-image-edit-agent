"""Demo: an end-to-end Qwen-Image-Agent run on a search-driven task.

This example mirrors Figure 4 (Search) of the paper: generating a stock
information card whose data must be retrieved from the web before rendering.

Usage:
    python -m examples.demo
"""
from __future__ import annotations

import asyncio
import logging
import os

from agent import QwenImageAgent, UserContext


PROMPT = (
    "Generate a stock information card for Amazon.com Inc. (AMZN) on 2023-08-04. "
    "Include the opening price, closing price, company name, and date on the card."
)


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    agent = QwenImageAgent()

    # The first reference image is what Qwen-Image-Edit will modify. For a
    # from-scratch render you would still pass a blank/base image — adjust
    # the workflow JSON if you want pure text-to-image instead of edit.
    user_ctx = UserContext(
        prompt=PROMPT,
        reference_images=[os.environ.get("BASE_IMAGE", "examples/base.png")],
        user_id="demo_user",
        steps=20,
        cfg=7.0,
    )

    result = await agent.run(user_ctx, output_dir="./outputs")
    print("\n=== DEMO RESULT ===")
    print(f"final_image_path = {result.final_image_path}")
    print(f"final_prompt     = {result.final_prompt}")
    print(f"feedback rounds  = {len(result.feedback_history)}")


if __name__ == "__main__":
    asyncio.run(main())
