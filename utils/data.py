"""Benchmark row loaders and subtitle parsing for VideoMME, MLVU and LongVideoBench.

Each loader materialises one dict per question. Every row carries the same core keys — `question`,
`prompt`, `candidates`, `letters`, `answer`, `video_path`, `video_name`, `duration`, `task_type` — so the
eval loop is benchmark-agnostic; individual loaders add their own extras on top.
"""
import json
import os
import re

import torch
from pyarrow import parquet as pq

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")
SUBTITLE_BUCKET_SECONDS = 5
MLVU_CATEGORIES = {
    "count":           ("json/4_count.json",           "video/count"),
    "ego":             ("json/3_ego.json",             "video/ego"),
    "findNeedle":      ("json/2_needle.json",          "video/needle"),
    "order":           ("json/5_order.json",           "video/order"),
    "plotQA":          ("json/1_plotQA.json",          "video/plotQA"),
    "anomaly_reco":    ("json/6_anomaly_reco.json",    "video/anomaly_reco"),
    "topic_reasoning": ("json/7_topic_reasoning.json", "video/topic_reasoning"),
}


# --- row formatting ---------------------------------------------------------------------------

def option_letters(n):
    """['A', 'B', ...] for n options."""
    return [chr(ord("A") + i) for i in range(n)]


def lettered_prompt(question, candidates):
    """Question stem with parenthesised options: 'Question: q\\nOptions:\\n(A) c0\\n(B) c1\\n'."""
    options = [f"({letter}) {c}" for letter, c in zip(option_letters(len(candidates)), candidates)]
    return "\n".join([f"Question: {question}", "Options:", *options]) + "\n"


def prefixed_prompt(question, candidates):
    """Question stem whose candidates already carry their own letter prefix ('A. c0')."""
    return "\n".join([f"Question: {question}", "Options:", *candidates]) + "\n"


def answer_letter(candidates, answer_text):
    """Letter of the candidate equal to `answer_text` (the last one, if it repeats). No match yields
    '@', the character below 'A', which is what an unmatched answer has always produced."""
    index = max((i for i, c in enumerate(candidates) if c == answer_text), default=-1)
    return chr(ord("A") + index)


def _first_existing_video(directory, stem):
    """`stem` under `directory` at the first extension that exists, else the .mp4 spelling."""
    for extension in VIDEO_EXTENSIONS:
        path = os.path.join(directory, f"{stem}{extension}")
        if os.path.exists(path):
            return path
    return os.path.join(directory, f"{stem}.mp4")


# --- datasets ---------------------------------------------------------------------------------

class _RowDataset(torch.utils.data.IterableDataset):
    """Rows built once in __init__ and served from memory; subclasses assign `self.data`."""

    data: list

    def __len__(self):
        return len(self.data)

    def __iter__(self):
        return iter(self.data)

    def __getitem__(self, i):
        return self.data[i]


class EvalDatasetLongVideoBench(_RowDataset):
    """LongVideoBench evaluation rows: one dict per question from the release JSON."""

    def __init__(self, data_path="./data/LongVideoBench", split_id=0, file_name="lvb_val.json"):
        super().__init__()
        self.data_path = data_path
        with open(os.path.join(data_path, file_name), "r") as f:
            items = json.load(f)
        self.data = [self._row(item) for item in items]

    def _row(self, item):
        candidates = item["candidates"]
        return {
            "question": item["question"],
            "prompt": lettered_prompt(item["question"], candidates),
            "video_path": os.path.join(self.data_path, "videos", item["video_path"]),
            "video_id": item["id"],
            "subtitle": os.path.join(self.data_path, "subtitles", item["subtitle_path"]),
            "video_name": item["id"],
            "duration": item["duration"],
            "letters": option_letters(len(candidates)),
            "task_type": item["question_category"],
            "candidates": candidates,
            "answer": chr(ord("A") + int(item["correct_choice"])),
            "starting_timestamp_for_subtitles": item["starting_timestamp_for_subtitles"],
        }


class EvalDatasetVideoMME(_RowDataset):
    """VideoMME evaluation rows: one dict per question, grouped from the release parquet."""

    def __init__(self, data_path="./data/videomme", file_name="test-00000-of-00001.parquet"):
        super().__init__()
        self.data_path = data_path
        videos = load_parquet(os.path.join(data_path, "videomme", file_name))
        self.data = [row for video in videos for row in self._rows_for_video(video)]

    def _rows_for_video(self, video):
        youtube_id = video["url"].split("watch?v=")[-1]
        video_path = _first_existing_video(os.path.join(self.data_path, "data"), youtube_id)
        subtitle_path = os.path.join(self.data_path, "subtitle", f"{youtube_id}.srt")
        for query in video["questions"]:
            yield {
                "question": query["question"],
                "video_path": video_path,
                "video_id": video["video_id"],
                "subtitle": subtitle_path,
                "video_name": youtube_id,
                "duration": video["duration"],
                "domain": video["domain"],
                "sub_category": video["sub_category"],
                "candidates": query["candidates"],
                "answer": query["answer"],
                "task_type": query["task_type"],
                "letters": query["letters"],
                "prompt": prefixed_prompt(query["question"], query["candidates"]),
            }


class EvalDatasetMLVU(_RowDataset):
    """MLVU evaluation rows: one dict per question across the seven category JSON files."""

    def __init__(self, data_path="./data/mlvu"):
        super().__init__()
        self.data_path = data_path
        self.data = [
            self._row(task_type, video_dir, item)
            for task_type, (json_rel, video_dir) in MLVU_CATEGORIES.items()
            for item in self._load_category(json_rel)
        ]

    def _load_category(self, json_rel):
        with open(os.path.join(self.data_path, json_rel), "r") as f:
            return json.load(f)

    def _row(self, task_type, video_dir, item):
        candidates = item["candidates"]
        lettered = [f"{letter}. {c}" for letter, c in zip(option_letters(len(candidates)), candidates)]
        return {
            "task_type": task_type,
            "video_path": os.path.join(self.data_path, video_dir, item["video"]),
            "video_name": item["video"],
            "question": item["question"],
            "candidates": lettered,
            "prompt": lettered_prompt(item["question"], candidates),
            "answer": answer_letter(candidates, item["answer"]),
            "duration": item["duration"],
            "letters": ["A", "B", "C", "D"],
        }


def load_parquet(parquet_file):
    """Release parquet -> one dict per video, its questions gathered under 'questions'.

    Rows arrive one question at a time; a row opens a new video whenever fewer videos have been
    collected than its 1-based video_id, and otherwise joins the video opened most recently.
    """
    videos = []
    for record in pq.read_table(parquet_file).to_pandas().itertuples():
        question = {
            "question_id": record.question_id,
            "task_type": record.task_type,
            "question": record.question,
            "candidates": list(record.options),
            "answer": record.answer,
            "letters": ["A", "B", "C", "D"],
        }
        if len(videos) < int(record.video_id):
            videos.append({
                "video_id": record.video_id,
                "youtube_id": record.videoID,
                "url": record.url,
                "duration": record.duration,
                "domain": record.domain,
                "sub_category": record.sub_category,
                "questions": [question],
            })
        else:
            videos[-1]["questions"].append(question)
    return videos


# --- subtitles --------------------------------------------------------------------------------

_HTML_TAG = re.compile(r"<.*?>")
_BRACKETED = re.compile(r"\[.*?\]")
_CUE_INDEX = re.compile(r"^\d+$")


def clean_text(text):
    """Removes HTML-like tags and bracketed text from a string."""
    return _BRACKETED.sub("", _HTML_TAG.sub("", text)).strip()


def timestamp_to_seconds(timestamp):
    """'HH:MM:SS.mmm' -> seconds as a float."""
    hours, minutes, seconds = timestamp.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _cue_start_seconds(cue_line):
    """Whole second an '00:00:01,000 --> 00:00:04,000' line starts at, or None if unparsable."""
    stamp = cue_line.split("-->")[0].strip()
    try:
        hours, minutes, seconds, _ = map(int, stamp.replace(",", ":").split(":"))
    except ValueError:
        return None
    return hours * 3600 + minutes * 60 + seconds


def _read_srt(path):
    """{start second: cleaned text} for every cue that survives clean_text."""
    cues, buffer, start = {}, [], None

    def close_cue():
        if buffer and start is not None:
            cleaned = clean_text(" ".join(buffer).strip())
            if cleaned:
                cues[start] = cleaned

    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if "-->" in line:
                close_cue()
                start = _cue_start_seconds(line)
                buffer = []
            elif start is not None and not _CUE_INDEX.match(line):
                buffer.append(line)
    close_cue()
    return cues


def _read_json_cues(path):
    """[(start second, text)] from either LongVideoBench cue shape."""
    cues = {}
    for entry in json.load(open(path, "r")):
        if "timestamp" in entry:
            start = entry["timestamp"][0]
            text = entry["text"]
        else:
            start = int(timestamp_to_seconds(entry["start"]))
            text = entry["line"]
        cues[start] = text
    return list(cues.items())


def _read_lines(path):
    """[line, ...] from a plain transcript, newlines stripped."""
    with open(path, "r") as f:
        return [line.replace("\n", "") for line in f.readlines()]


def group_subtitles_by_interval(all_subtitles, interval_seconds=SUBTITLE_BUCKET_SECONDS):
    """Merge {second: text} into fixed-width buckets keyed by each bucket's start second.

    Empty texts are skipped, and a bucket whose merged text repeats one already emitted is dropped, so
    a caption held across many cues contributes once.
    """
    buckets = {}
    for second in sorted(all_subtitles):
        text = all_subtitles[second]
        if text:
            buckets.setdefault((second // interval_seconds) * interval_seconds, []).append(text)

    grouped, seen = {}, set()
    for start in sorted(buckets):
        merged = " ".join(buckets[start]).strip()
        if merged and merged not in seen:
            grouped[start] = merged
            seen.add(merged)
    return grouped


def get_subtitles(subtitle_path, data):
    """Subtitle track for one row, or None when there is nothing readable at `subtitle_path`.

    `.srt` and `.json` return [(start second, text)]; `.txt` returns a plain list of lines. A
    `subtitle_path` of None is resolved to this row's MLVU transcript.
    """
    if subtitle_path is None:
        subtitle_path = os.path.join("./audios/mlvu", data["video_name"].split(".")[0] + ".txt")
    if not os.path.exists(subtitle_path):
        return None
    if subtitle_path.endswith(".srt"):
        return list(group_subtitles_by_interval(_read_srt(subtitle_path)).items())
    if subtitle_path.endswith(".txt"):
        return _read_lines(subtitle_path)
    if subtitle_path.endswith(".json"):
        return _read_json_cues(subtitle_path)
    return None
