# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Copyright 2026
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Text-edit sentence reward: (0.7 s_ned + 0.3 s_acc) * f_lpips * f_dup.

OCR is remote; LPIPS/AlexNet runs on CPU with explicitly provisioned offline
weights. Missing GT, OCR failure or unavailable LPIPS never silently changes
the reward into MSE or an unpenalized OCR score.

The text parsing, recognition prompt and substring-matching helpers follow
Flow-Factory revision 6d5b4710f7f1d504fe8f09c6e506ba9f21644e30 (Apache-2.0).
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch

from relax.engine.rewards.generative import BaseGenerativeScorer, RewardRequest, load_track_uris
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)
_TARGET_RE = re.compile(r'替换成\s*["“]([^"”]*)["”]')


def parse_json_from_answer(answer_raw: str):
    """Extract & parse the JSON object from a raw model answer, tolerating
    ```json fences, surrounding quotes, and trailing notes.

    Returns: (parsed_dict, list_of_keys). Raises AssertionError on failure.
    """
    json_str = None

    # Prefer ```json ... ``` fenced blocks.
    json_block_pattern = re.compile(r"```json\s*([\s\S]*?)\s*```", re.DOTALL)
    match = json_block_pattern.search(answer_raw)
    if match:
        json_str = match.group(1).strip()

    # Otherwise strip a single layer of wrapping single/double quotes.
    if not json_str:
        processed = answer_raw.strip()
        if (processed.startswith("'") and processed.endswith("'")) or (
            processed.startswith('"') and processed.endswith('"')
        ):
            processed = processed[1:-1].strip()
        json_str = processed

    if not json_str:
        raise AssertionError("No candidate JSON content extracted")

    # Truncate any trailing text after the JSON object/array.
    if "}" in json_str:
        last_brace_idx = json_str.rfind("}")
        json_str = json_str[: last_brace_idx + 1]
    elif "]" in json_str:
        last_bracket_idx = json_str.rfind("]")
        json_str = json_str[: last_bracket_idx + 1]

    first_e = None
    try:
        answer_dict = json.loads(json_str)
        return answer_dict, list(answer_dict.keys())
    except json.JSONDecodeError as e:
        first_e = e

    # Escape literal newlines inside quoted strings, then retry.
    def replace_newlines(match):
        inner = match.group(1)
        return inner.replace("\n", "\\n").replace("\r", "\\r")

    cleaned_str = re.sub(r'"([^"]*)"', lambda m: f'"{replace_newlines(m)}"', json_str)

    try:
        answer_dict = json.loads(cleaned_str)
        return answer_dict, list(answer_dict.keys())
    except json.JSONDecodeError as second_e:
        error_msg = [
            f"Failed to parse JSON (first 50 chars of raw content: {json_str[:50]}...)",
            f"First error: {first_e!s}" if first_e else "",
            f"First 50 chars of cleaned content: {cleaned_str[:50]}...",
            f"Second error: {second_e!s}",
        ]
        raise AssertionError("\n".join(filter(None, error_msg)))


def extract_rec_texts(s: str):
    """Best-effort regex extraction of the ``recognized_text`` field when full
    JSON parsing fails."""
    rec_text = None
    try:
        rec_match = re.search(r'"recognized_text"\s*:\s*"(.*?)",\s*"duplicate_text"', s, re.DOTALL)
        if rec_match:
            rec_text = rec_match.group(1)

        if not rec_text:
            rec_match = re.search(r'"recognized_text"\s*:\s*"(.*?)"(?:,\s*"[^\"]*"|\s*})', s, re.DOTALL)
            if rec_match:
                rec_text = rec_match.group(1)

        if not rec_text:
            rec_match = re.search(r'"recognized_text"\s*:\s*"(.*?)"', s, re.DOTALL)
            if rec_match:
                rec_text = rec_match.group(1)

        def clean_text(text):
            if text is None:
                return None
            try:
                text = text.replace("\\n", "\n")
                text = text.replace("\\t", "\t")
                text = text.replace("\\r", "\r")
                text = text.replace("\\\\", "\\")
                text = text.replace("\\'", "'")
                text = text.replace('\\"', '"')
                text = re.sub(r"<[^>]*>", "", text)
                return text
            except Exception:
                return text

        rec_text = clean_text(rec_text)
    except Exception:
        pass

    return rec_text


def process_raw_text(raw_text) -> str:
    """Normalize the recognized_text: restore JSON escapes, treat quotes as
    content boundaries, and collapse punctuation/whitespace into single
    spaces."""
    if not raw_text:
        return ""

    if isinstance(raw_text, list):
        pro_text = " ".join(raw_text)
    elif isinstance(raw_text, str):
        pro_text = raw_text
    else:
        return ""

    pro_text = pro_text.replace("\\\\", "\\")
    pro_text = pro_text.replace("\\n", "\n")
    pro_text = pro_text.replace('\\"', '"')
    pro_text = pro_text.replace("\\'", "'")

    quote_chars = ['"', "“", "‘", "'", "〝"]
    quote_count = sum(pro_text.count(char) for char in quote_chars)

    if quote_count >= 2:
        result = []
        in_quote = False
        current_quote = None
        close_quote_mapping = {'"': '"', "“": "”", "‘": "’", "'": "'", "〝": "〞"}

        for char in pro_text:
            if char in close_quote_mapping.keys():
                if not in_quote:
                    in_quote = True
                    current_quote = char
                elif char == close_quote_mapping.get(current_quote):
                    in_quote = False
                    current_quote = None
                else:
                    result.append(char)
            elif char in ["，", "。", "！", "？", ",", " "] and not in_quote:
                result.append(" ")
            else:
                result.append(char)

        pro_text = " ".join("".join(result).split())
    else:
        pro_text = re.sub(r"[，。！？,]+", " ", pro_text)
        pro_text = " ".join(pro_text.split())

    return pro_text


def get_rec_template() -> str:
    """Whole-image recognition prompt (image-level)."""
    return """
This is a text-generated image. Please recognize all visible text in the entire image.
Marking rules:
1. Use <#> for structurally flawed (e.g., extra/missing strokes, distortion) unrecognizable Chinese characters or single English letters;
2. Use <###> exclusively for structurally flawed unrecognizable single English words (not multi-word phrases, lines, or sentences).
Output in the following JSON format:
{
"recognized_text": "All text in the image (including structural error markers)"
}
"""


def tokenize_text(text: str) -> list[str]:
    """Tokenize text for image model outputs.

    Strategy: preserve all non-whitespace text tokens without discarding recognition details, so we can:
    1. Preserve model output content
    2. Capture recognition deviations accurately
    3. Compute more accurate edit distances

    Tokenization rules:
    - English words (including apostrophes such as don't)
    - Chinese characters (character by character)
    - Number sequences (including decimal points)
    - Other single symbols and characters (including potential garbled text)

    Args:
        text: Input text.

    Returns:
        List of tokens.
    """
    if not text:
        return []

    # Keep only text tokens: English words, numbers, and individual Chinese characters.
    # Discard punctuation, symbols, newlines, and whitespace.
    pattern = re.compile(
        r"[A-Za-z*]+(?:'[A-Za-z*]+)*"  # English words
        r"|\d+(?:\.\d+)?"  # Numbers
        r"|[\u4e00-\u9fff]"  # Chinese characters (character by character)
    )

    tokens = pattern.findall(text)
    return tokens


def normalize_sentence(
    text: str | None,
    case_sensitive: bool = True,
    collapse_ws: bool = True,
    strip_punct: bool = True,
) -> str:
    """Normalize a full sentence with lightweight cleaning before comparison.

    Args:
        text: Input sentence text, or None.
        case_sensitive: Convert to lowercase when False. Defaults to True for glyph tasks.
        collapse_ws: Collapse consecutive whitespace into single spaces and strip (absorbs OCR whitespace jitter).
        strip_punct: Remove punctuation/symbols while keeping alphanumeric characters, spaces, and CJK characters.
            Defaults to True so punctuation differences/errors are not penalized; inter-word spaces are preserved,
            so "Buy One, Get" and "Buy One Get", "Offer." and "Offer", and "don't" and "dont" match.

    Returns:
        Normalized sentence string.
    """
    if text is None:
        return ""
    s = str(text)
    if strip_punct:
        # Keep only \w (alphanumeric and underscore), whitespace, and CJK Unified Ideographs.
        s = re.sub(r"[^\w\s\u4e00-\u9fff]", "", s)
    if collapse_ws:
        s = re.sub(r"\s+", " ", s).strip()
    else:
        s = s.strip()
    if not case_sensitive:
        s = s.lower()
    return s


def _best_substring_match(pattern: str, text: str):
    """Find the substring of ``text`` most similar to ``pattern`` (fuzzy substring match).

    Returns ``(min_edit_distance, matched_substring)``. Unlike standard edit distance, the first row
    uses ``dp[0][j] = 0`` (an empty pattern can match at any position in ``text``, skipping any prefix
    for free) and the answer is ``min_j dp[m][j]`` (matching can end at any position). This measures
    how accurately ``pattern`` appears as a contiguous span inside ``text``, completely ignoring OCR
    line breaks or merges. Start columns are also tracked to recover the matched substring for debugging.
    """
    m, n = len(pattern), len(text)
    if m == 0:
        return 0, ""
    if n == 0:
        return m, ""
    prev = [0] * (n + 1)  # dp[0][j] = 0
    prev_st = list(range(n + 1))  # Start column: empty pattern starts at current j
    for i in range(1, m + 1):
        cur = [i] + [0] * n  # dp[i][0] = i
        cur_st = [0] * (n + 1)  # dp[i][0]: empty substring starting at column 0
        pc = pattern[i - 1]
        for j in range(1, n + 1):
            cost = 0 if pc == text[j - 1] else 1
            diag = prev[j - 1] + cost
            up = prev[j] + 1
            left = cur[j - 1] + 1
            best = min(diag, up, left)
            cur[j] = best
            if best == diag:
                cur_st[j] = prev_st[j - 1]
            elif best == up:
                cur_st[j] = prev_st[j]
            else:
                cur_st[j] = cur_st[j - 1]
        prev, prev_st = cur, cur_st
    best_j, best_d = 0, prev[0]
    for j in range(n + 1):
        if prev[j] < best_d:
            best_d, best_j = prev[j], j
    return best_d, text[prev_st[best_j] : best_j]


def match_substring(
    targets: list[str],
    pred_lines: list[str],
    *,
    case_sensitive: bool = True,
    collapse_ws: bool = True,
    strip_punct: bool = True,
) -> list[dict]:
    """Find the most similar substring for each target sentence in the concatenated OCR text (recommended default).

    Completely ignores OCR line breaks: whether OCR splits a sentence across multiple lines or merges
    multiple sentences into one line has no effect; only whether each sentence appears accurately as a
    contiguous span matters. Targets are matched independently (overlapping substrings are allowed),
    while duplicate rendering is handled separately by ``f_dup``. ``sim = 1 - edit_distance / len(target)``.

    Returns a per-target list of dicts, each with::

        {"target": original_sentence, "pred": matched_substring, "sim": substring_ned_similarity, "exact": 1.0 / 0.0}
    """
    pred_full = normalize_sentence(" ".join(pred_lines), case_sensitive, collapse_ws, strip_punct)
    results: list[dict] = []
    for t in targets:
        nt = normalize_sentence(t, case_sensitive, collapse_ws, strip_punct)
        if not nt:
            results.append({"target": t, "pred": "", "sim": 1.0 if not pred_full else 0.0, "exact": 1.0})
            continue
        if not pred_full:
            results.append({"target": t, "pred": "", "sim": 0.0, "exact": 0.0})
            continue
        dist, matched = _best_substring_match(nt, pred_full)
        sim = max(1.0 - dist / len(nt), 0.0)
        exact = 1.0 if nt in pred_full else 0.0
        results.append({"target": t, "pred": matched, "sim": float(sim), "exact": float(exact)})
    return results


def _prompt_text(request: dict[str, Any]) -> str:
    prompt = request.get("prompt", "")
    if isinstance(prompt, list):
        return " ".join(seg.get("content", "") if isinstance(seg, dict) else str(seg) for seg in prompt)
    return str(prompt)


def extract_targets(request: dict[str, Any]) -> list[str]:
    targets = (request.get("metadata") or {}).get("target_texts")
    if isinstance(targets, str):
        try:
            targets = json.loads(targets)
        except (ValueError, TypeError):
            targets = None
    if isinstance(targets, list):
        targets = [str(t) for t in targets if str(t).strip()]
        if targets:
            return targets
    return [t for t in _TARGET_RE.findall(_prompt_text(request)) if t.strip()]


def recognized_text(reply: str) -> str:
    try:
        payload, _ = parse_json_from_answer(reply)
        text = payload.get("recognized_text")
    except Exception:
        text = extract_rec_texts(reply)
    if not isinstance(text, (str, list)) or (isinstance(text, list) and any(not isinstance(t, str) for t in text)):
        raise ValueError("TextPecker reply has no recognized_text")
    return process_raw_text(text)


def ocr_sentence_reward(text: str, targets: list[str]) -> float:
    """Business held-out metric: OCR only, without LPIPS or duplicate gates."""
    if not targets:
        raise ValueError("OCR reward requires target texts")
    clean = re.sub(r"<#+>", "", text)
    clean = re.sub(r"[<>#]", "", clean)
    matches = match_substring(targets, [clean], case_sensitive=True, strip_punct=True)
    return float(sum(0.7 * row["sim"] + 0.3 * row["exact"] for row in matches) / len(matches))


def sentence_reward(text: str, targets: list[str], lpips_distance: float) -> float:
    if not targets or not math.isfinite(lpips_distance) or lpips_distance < 0:
        raise ValueError("Targets and a finite nonnegative LPIPS distance are required")
    base = ocr_sentence_reward(text, targets)
    gt = Counter(tokenize_text(" ".join(targets)))
    pred = Counter(tokenize_text(text))
    extra = sum(max(0, pred[token] - count) for token, count in gt.items())
    dup = math.exp(-0.5 * extra / sum(gt.values())) if gt and pred else 1.0
    sim = max(0.0, min(1.0, 1.0 - lpips_distance))
    return float(base * (0.3 + 0.7 * sim) * dup)


class TextPeckerRewardScorer(BaseGenerativeScorer):
    required_tracks = ("image",)
    components = ("textpecker_lpips",)
    requires_gt = True

    def __init__(self, args: Any, *, allow_cuda: bool = True) -> None:
        super().__init__(args, allow_cuda=False)
        endpoint = str(args.reward_endpoint or "").rstrip("/")
        if not endpoint.endswith("/v1"):
            raise ValueError("TextPecker requires an explicit reward_endpoint ending in /v1")
        self._endpoint = endpoint
        self._model_name = args.reward_model_path or "TextPecker"
        self._client = None
        self._concurrency = 8

    def _load_model(self) -> torch.nn.Module:
        # Check before constructing torchvision's pretrained trunk: no implicit download.
        backbone = Path(torch.hub.get_dir()) / "checkpoints" / "alexnet-owt-7be5be79.pth"
        if not backbone.is_file():
            raise FileNotFoundError(f"Provision the pretrained AlexNet weights in the offline Torch cache: {backbone}")
        try:
            import lpips
        except ImportError as exc:
            raise ImportError("TextPecker reward requires the optional lpips dependency") from exc
        model = lpips.LPIPS(net="alex", verbose=False).eval()
        model.requires_grad_(False)
        return model

    def _ensure_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(base_url=self._endpoint, api_key="EMPTY", max_retries=0)
        return self._client

    def _complete(self, image: Any) -> str:
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG")
        url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("utf-8")
        client = self._ensure_client()
        for attempt in range(3):
            try:
                response = client.chat.completions.create(
                    model=self._model_name,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": url}},
                                {"type": "text", "text": get_rec_template()},
                            ],
                        }
                    ],
                    temperature=0.0,
                    max_tokens=2048,
                    timeout=120.0,
                    extra_body={"repetition_penalty": 1.2},
                )
                content = response.choices[0].message.content
                if not isinstance(content, str):
                    raise ValueError("Empty TextPecker response")
                # HTTP success is insufficient: malformed/truncated OCR must
                # share the same bounded retry budget as transport failures.
                recognized_text(content)
                return content
            except Exception as exc:
                if attempt == 2:
                    raise RuntimeError("TextPecker request exhausted three attempts") from exc
                logger.warning(f"TextPecker request failed on attempt {attempt + 1}; retrying: {exc}")
                time.sleep(min(5 * (2**attempt), 30))
        raise AssertionError("Unreachable retry loop")

    def _read_candidate(self, request: RewardRequest) -> tuple[Any, Any, list[str]]:
        from PIL import Image

        uris = load_track_uris(request, "image")
        targets = extract_targets(request)
        gt_path = (request.get("metadata") or {}).get("gt_path")
        if len(uris) != 1 or not targets or (self.requires_gt and not gt_path):
            raise ValueError("TextPecker requires one generated image, target texts and metadata.gt_path")
        memory = (request.get("memory_images") or {}).get(uris[0])
        if memory is not None:
            image = Image.fromarray(memory).convert("RGB")
        else:
            with Image.open(uris[0]) as handle:
                image = handle.convert("RGB")
        gt = None
        if self.requires_gt:
            with Image.open(gt_path) as handle:
                gt = handle.convert("RGB")
        return image, gt, targets

    def _ocr_one(self, request: RewardRequest) -> tuple[Any, Any, list[str], str] | None:
        try:
            image, gt, targets = self._read_candidate(request)
            text = recognized_text(self._complete(image))
            return image, gt, targets, text
        except Exception as exc:
            sample_id = (request.get("metadata") or {}).get("sample_id", "unknown")
            logger.warning(f"TextPecker candidate {sample_id!r} invalid: {exc}")
            return None

    @torch.no_grad()
    def _lpips_distance(self, image: Any, gt: Any) -> float:
        import numpy as np
        from PIL import Image

        if self._model is None:
            raise RuntimeError("Call scorer.onload() before LPIPS scoring")

        def tensor(im: Any) -> torch.Tensor:
            resized = im.resize((256, 256), Image.Resampling.BILINEAR)
            array = np.asarray(resized, dtype=np.float32) / 255.0
            return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0

        return float(self._model(tensor(image), tensor(gt)).flatten()[0].item())

    def score_batch(self, requests: list[RewardRequest]) -> dict[str, list]:
        # Construct the shared HTTP client before threads, avoiding lazy-init races.
        if not requests:
            return {self.components[0]: [], "__valid_mask__": []}
        self._ensure_client()
        with ThreadPoolExecutor(max_workers=self._concurrency) as pool:
            results = list(pool.map(self._ocr_one, requests))
        scores, valid = [], []
        for result in results:
            if result is None:
                scores.append(0.0)
                valid.append(False)
                continue
            image, gt, targets, text = result
            # Systemic LPIPS failure is fatal, not a silent change of algorithm.
            score = self._score_recognition(image, gt, targets, text)
            scores.append(score)
            valid.append(True)
        return {self.components[0]: scores, "__valid_mask__": valid}

    def _score_recognition(self, image: Any, gt: Any, targets: list[str], text: str) -> float:
        distance = self._lpips_distance(image, gt)
        return sentence_reward(text, targets, distance)


class TextPeckerEvalScorer(TextPeckerRewardScorer):
    """Explicit OCR-only evaluator matching the business eval reward config.

    Use separately from the training scorer; no GT is invented for the 32
    business held-out rows that have none, and no LPIPS model is constructed.
    """

    components = ("textpecker_ocr",)
    requires_gt = False

    def _load_model(self) -> None:
        return None

    def _score_recognition(self, image: Any, gt: Any, targets: list[str], text: str) -> float:
        return ocr_sentence_reward(text, targets)
