"""
Дозапись embed_txt и embed_img в records через vLLM (Qwen3-VL-Embedding-8B).

Ожидается сервис на localhost:8015 (см. README_retrieval_ru.md).
"""
import asyncio
import base64
import io
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import httpx
from PIL import Image, ImageSequence
from tqdm import tqdm


DEFAULT_INSTRUCTION = "Represent the user's input."


@dataclass
class Result:
    path: Path
    ok: bool
    updated: bool
    error: Optional[str] = None


def read_json(p):
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def atomic_write_json(p, obj, pretty=False):
    tmp = p.with_suffix(p.suffix + ".tmp")
    if pretty:
        s = json.dumps(obj, ensure_ascii=False, indent=2)
    else:
        s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    tmp.write_text(s, encoding="utf-8")
    tmp.replace(p)


def make_backup(p):
    bak = p.with_suffix(p.suffix + ".bak")
    if not bak.exists():
        bak.write_bytes(p.read_bytes())


def ensure_log(dataset_root):
    d = dataset_root / "manifests"
    d.mkdir(parents=True, exist_ok=True)
    return d / "embedding_errors.log"


def iter_record_files(dataset_root):
    out = []
    for sub in ["stickers", "postcards"]:
        d = dataset_root / "records" / sub
        if d.exists():
            out.extend(sorted(d.glob("*.json")))
    return out


def safe_str(x):
    if x is None:
        return ""
    return str(x).strip()


def normalize_rotation_cw(x):
    try:
        v = int(x)
    except Exception:
        return 0
    v = v % 360
    return v if v in (0, 90, 180, 270) else 0


def rotate_cw(img, rotation_cw):
    rot = normalize_rotation_cw(rotation_cw)
    if rot == 0:
        return img
    return img.rotate(-rot, expand=True)


def load_first_frame_rgb(path):
    img = Image.open(path)
    try:
        if getattr(img, "is_animated", False):
            img = next(ImageSequence.Iterator(img))
    except Exception:
        pass
    return img.convert("RGB")


def resize_max_side(img, max_side):
    if max_side <= 0:
        return img
    w, h = img.size
    m = max(w, h)
    if m <= max_side:
        return img
    scale = max_side / float(m)
    return img.resize((int(round(w * scale)), int(round(h * scale))))


def img_to_data_url_jpeg(img, quality=90):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality), optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def build_text_doc(rec):
    cap = safe_str(rec.get("caption_1sent"))
    ocr = safe_str(rec.get("ocr_text"))
    parts = []
    if cap:
        parts.append(cap)
    if ocr:
        parts.append(f"Text on image: {ocr}")
    return "\n".join(parts).strip()


def resolve_endpoint(base_url):
    u = base_url.rstrip("/")
    if u.endswith("/embeddings"):
        return u
    return u + "/embeddings"


class EmbedClient:
    def __init__(self, endpoint, api_key, timeout=120):
        headers = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self.endpoint = endpoint
        self.client = httpx.AsyncClient(timeout=timeout, headers=headers)

    async def close(self):
        await self.client.aclose()

    async def embed_text(self, model, text, encoding_format):
        payload = {"model": model, "input": text, "encoding_format": encoding_format}
        r = await self.client.post(self.endpoint, json=payload)
        r.raise_for_status()
        return r.json()["data"][0]["embedding"]

    async def embed_image(self, model, data_url, instruction, encoding_format):
        payload = {
            "model": model,
            "encoding_format": encoding_format,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": instruction},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
        }
        r = await self.client.post(self.endpoint, json=payload)
        r.raise_for_status()
        return r.json()["data"][0]["embedding"]


async def call_with_retries(coro_fn, retries=5, base_delay=0.8):
    last = None
    for i in range(retries):
        try:
            return await coro_fn()
        except Exception as e:
            last = e
            await asyncio.sleep(base_delay * (2 ** i) + random.random() * 0.2)
    raise last


async def process_one(
    *,
    dataset_root,
    rp,
    client,
    model_name,
    instruction,
    encoding_format,
    sem,
    resume,
    no_backup,
    pretty,
    max_image_side,
    jpeg_quality,
    log_path,
):
    try:
        rec = read_json(rp)

        if resume and (rec.get("embed_img") is not None) and (rec.get("embed_txt") is not None):
            return Result(path=rp, ok=True, updated=False)

        img_path = Path(str(rec.get("image_file", "")))
        if not img_path.exists():
            img_path2 = dataset_root / img_path
            if img_path2.exists():
                img_path = img_path2
            else:
                return Result(path=rp, ok=False, updated=False, error=f"image_file not found: {rec.get('image_file')}")

        updated = False
        embedder_meta = rec.get("embedder") or {}

        if rec.get("embed_txt") is None:
            text_doc = build_text_doc(rec)
            if text_doc:
                async def _do_txt():
                    async with sem:
                        return await client.embed_text(model_name, text_doc, encoding_format)

                try:
                    emb_txt = await call_with_retries(_do_txt, retries=5)
                    rec["embed_txt"] = emb_txt
                    updated = True
                except Exception as e:
                    embedder_meta["embed_txt_error"] = f"{type(e).__name__}: {e}"

        if rec.get("embed_img") is None:
            if img_path.suffix.lower() == ".webm":
                embedder_meta["embed_img_error"] = "webm not supported here; extract a frame first"
            else:
                img = load_first_frame_rgb(img_path)
                img = rotate_cw(img, rec.get("rotation_cw", 0))
                img = resize_max_side(img, max_image_side)
                data_url = img_to_data_url_jpeg(img, quality=jpeg_quality)

                async def _do_img():
                    async with sem:
                        return await client.embed_image(model_name, data_url, instruction, encoding_format)

                try:
                    emb_img = await call_with_retries(_do_img, retries=5)
                    rec["embed_img"] = emb_img
                    updated = True
                except Exception as e:
                    embedder_meta["embed_img_error"] = f"{type(e).__name__}: {e}"

        if updated:
            embedder_meta.update(
                {
                    "model_name": model_name,
                    "endpoint": client.endpoint,
                    "encoding_format": encoding_format,
                    "instruction": instruction,
                    "updated_at_unix": int(time.time()),
                }
            )
            rec["embedder"] = embedder_meta

            if not no_backup:
                make_backup(rp)
            atomic_write_json(rp, rec, pretty=pretty)

        return Result(path=rp, ok=True, updated=updated)

    except Exception as e:
        with log_path.open("a", encoding="utf-8") as f:
            f.write(f"{rp}\t{type(e).__name__}: {e}\n")
        return Result(path=rp, ok=False, updated=False, error=str(e))


async def main_async(
    dataset_root,
    base_url,
    api_key,
    model_name,
    instruction,
    encoding_format,
    concurrency,
    workers,
    timeout,
    resume,
    no_backup,
    pretty,
    max_image_side,
    jpeg_quality,
):
    dataset_root = Path(dataset_root)
    record_files = iter_record_files(dataset_root)
    if not record_files:
        raise SystemExit("No records found under collected_dataset/records/*")

    endpoint = resolve_endpoint(base_url)
    log_path = ensure_log(dataset_root)

    print(f"Found records: {len(record_files)}")
    print(f"Embeddings endpoint: {endpoint}")
    print(f"Model: {model_name} | encoding_format={encoding_format}")
    print(f"Resume: {resume} | Concurrency: {concurrency} | Workers: {workers}")

    client = EmbedClient(endpoint=endpoint, api_key=api_key, timeout=timeout)
    sem = asyncio.Semaphore(concurrency)

    q = asyncio.Queue()
    for rp in record_files:
        q.put_nowait(rp)
    for _ in range(workers):
        q.put_nowait(None)

    ok = 0
    upd = 0
    fail = 0

    pbar = tqdm(total=len(record_files), desc="Embedding records", ncols=100)

    async def worker():
        nonlocal ok, upd, fail
        while True:
            rp = await q.get()
            if rp is None:
                q.task_done()
                return
            res = await process_one(
                dataset_root=dataset_root,
                rp=rp,
                client=client,
                model_name=model_name,
                instruction=instruction,
                encoding_format=encoding_format,
                sem=sem,
                resume=resume,
                no_backup=no_backup,
                pretty=pretty,
                max_image_side=max_image_side,
                jpeg_quality=jpeg_quality,
                log_path=log_path,
            )
            if res.ok:
                ok += 1
                if res.updated:
                    upd += 1
            else:
                fail += 1
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(f"{rp}\t{res.error}\n")
            pbar.update(1)
            pbar.set_postfix(ok=ok, updated=upd, failed=fail)
            q.task_done()

    worker_tasks = [asyncio.create_task(worker()) for _ in range(workers)]
    await q.join()
    for w in worker_tasks:
        await w

    pbar.close()
    await client.close()

    print("\nDONE.")
    print(f"OK={ok}, Updated={upd}, Failed={fail}")
    if fail:
        print(f"See: {log_path}")


def main():
    dataset_root = "collected_dataset"
    base_url = "http://localhost:8015/v1"
    api_key = "EMPTY"
    model_name = "Qwen/Qwen3-VL-Embedding-8B"
    instruction = DEFAULT_INSTRUCTION
    encoding_format = "float"
    concurrency = 32
    workers = 8
    timeout = 120
    resume = False
    no_backup = False
    pretty = False
    max_image_side = 1024
    jpeg_quality = 90

    if encoding_format not in ("float", "base64"):
        raise ValueError("encoding_format must be 'float' or 'base64'")

    asyncio.run(
        main_async(
            dataset_root=dataset_root,
            base_url=base_url,
            api_key=api_key,
            model_name=model_name,
            instruction=instruction,
            encoding_format=encoding_format,
            concurrency=concurrency,
            workers=workers,
            timeout=timeout,
            resume=resume,
            no_backup=no_backup,
            pretty=pretty,
            max_image_side=max_image_side,
            jpeg_quality=jpeg_quality,
        )
    )


if __name__ == "__main__":
    main()
