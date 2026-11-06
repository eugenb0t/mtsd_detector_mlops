"""Tests for the streaming batch input adapter."""

from __future__ import annotations

import asyncio
import base64

import pytest

from mtsd_detector.task_source import image_batch


def test_image_batch_streams_unique_images_from_directory(tmp_path) -> None:
    image_a = tmp_path / "a.jpg"
    image_b = tmp_path / "b.png"
    (tmp_path / "labels.txt").write_text("ignored", encoding="utf-8")
    image_a.write_bytes(b"image-a" * 5)
    image_b.write_bytes(b"image-b" * 5)

    async def collect():
        return [task async for task in image_batch(tmp_path, 2)]

    tasks = asyncio.run(collect())

    assert len(tasks) == 2
    assert {task.image_base64 for task in tasks} == {
        base64.b64encode(b"image-a" * 5).decode(),
        base64.b64encode(b"image-b" * 5).decode(),
    }
    assert len({task.task_id for task in tasks}) == 2


def test_image_batch_rejects_count_larger_than_directory(tmp_path) -> None:
    (tmp_path / "only.jpg").write_bytes(b"image" * 6)

    async def collect():
        return [task async for task in image_batch(tmp_path, 2)]

    with pytest.raises(ValueError, match="requested 2 images, found only 1"):
        asyncio.run(collect())
