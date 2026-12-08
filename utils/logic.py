import json
import re
import ast
import importlib
import inspect
import numpy as np

import torch

from utils.prompts import ORDER_DECOMPOSE_PROMPT, PRED_PROMPT, REASONING_PROMPT
from models.utils import resize_video

MODEL_MAP = {
    "llava_video":    ("models.llavavideo", "lmms-lab/LLaVA-Video-7B-Qwen2"),
    "qwenvl25_7b":    ("models.qwenvl", "Qwen/Qwen2.5-VL-7B-Instruct"),
    "qwenvl25_3b":    ("models.qwenvl", "Qwen/Qwen2.5-VL-3B-Instruct"),
    "qwenvl2_7b":     ("models.qwenvl", "Qwen/Qwen2-VL-7B-Instruct"),
    "qwenvl2_2b":     ("models.qwenvl", "Qwen/Qwen2-VL-2B-Instruct"),
}

def _close_unclosed(text):
    """Append the missing closing bracket(s)/brace(s) to a JSON/Python literal whose generation stopped
    after its last complete value. Tracks an open/close stack, ignoring delimiters inside strings; a no-op
    when nothing is open, so it is safe as an unconditional parse fallback."""
    stack = []
    in_string = False
    escape = False
    for ch in text:
        if in_string:
            if escape:
                escape = False
            elif ch == '\\':
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in '{[':
            stack.append(ch)
        elif ch in '}]':
            if stack and ((ch == '}' and stack[-1] == '{') or (ch == ']' and stack[-1] == '[')):
                stack.pop()
    closers = {'{': '}', '[': ']'}
    repaired = text + ('"' if in_string else '') + ''.join(closers[c] for c in reversed(stack))
    return repaired


def _parse_decompose(cleaned):
    """Parse a JSON-shaped decompose answer, tolerating single-quoted literals and an unclosed trailing
    bracket. Re-raises the original JSONDecodeError when no combination parses."""
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        for candidate in (cleaned, _close_unclosed(cleaned)):
            for parser in (json.loads, ast.literal_eval):
                try:
                    return parser(candidate)
                except (json.JSONDecodeError, SyntaxError, ValueError):
                    continue
        raise e


def _extract_letter(text, letters):
    """Chosen option letter from an MCQA answer, tolerating a model that echoes the whole option back.
    Exact bare-letter match first, else the first `letters` entry appearing as its own word-bounded token;
    None if none do."""
    text = text.strip()
    if text in letters:
        return text
    pattern = r'\b(' + '|'.join(re.escape(l) for l in letters) + r')\b'
    m = re.search(pattern, text)
    return m.group(1) if m else None


class Logic():
    def __init__(self, args):
        self.args = args
        match = next(
            ((module, model_path) for key, (module, model_path) in MODEL_MAP.items() if key in self.args.model_name),
            None
        )
        if match is None:
            raise ValueError(f"unknown model_name {self.args.model_name!r}; expected one of {list(MODEL_MAP)}")
        module_name, model_path = match

        module = importlib.import_module(module_name)
        self.mllm_response, self.load_video, self.load_model = (
            module.mllm_response,
            module.load_video,
            module.load_model,
        )
        # Per-model conversion of PE-selected raw frames -> that model's video input; None where the
        # adapter has none (errors only under --enable_pe_retrieve).
        self.frames_to_inputs = getattr(module, "frames_to_inputs", None)
        # Adapters opt into letter logits by taking a return_logits kwarg; capability-detected, not
        # name-matched.
        self._supports_logits = "return_logits" in inspect.signature(module.mllm_response).parameters
        self.processor, self.video_llm, self.image_processor, _ = self.load_model(model_path)
        # (video_name, resized_frames, resized_fps); cleared by the caller at video-group end.
        self._uniform_clip_cache = None
        # ((video_name, question), (events, orderings))
        self._order_decomp_cache = None

    def extract_keywords(self, question, candidates):
        """One text-only decompose forward: ask the VLM for the question's visual keywords and return the
        parsed JSON dict (or None on parse failure; the PE path then falls back to the question text)."""
        reason_prompt = REASONING_PROMPT.format(query=question, candidates=candidates)
        llm_info = None
        try:
            response = self.mllm_response(self.video_llm, self.processor, self.image_processor, reason_prompt, None, None, max_new_tokens=512)
            cleaned = response.replace("```json", "").replace("```", "").strip()
            llm_info = _parse_decompose(cleaned)
            if not isinstance(llm_info, dict):
                raise ValueError(f"non-dict decompose output: {type(llm_info).__name__}")
        except Exception as e:
            print(f"[warn] extract-keywords: {type(e).__name__}: {e}", flush=True)
            llm_info = None

        return llm_info

    def decompose_order(self, line):
        """One text-only decompose forward (--order_vlm_decompose): the events the question orders, with
        each option resolved into a permutation of them. Returns (events, candidate_orderings), or
        (None, None) when the question is not an ordering one or the options do not resolve. Memoized per
        row, since both ordering operators decompose the same question."""
        from utils.event_order.vlm_decompose import build

        key = (line.get("video_name"), line["question"])
        if self._order_decomp_cache is not None and self._order_decomp_cache[0] == key:
            return self._order_decomp_cache[1]

        prompt = ORDER_DECOMPOSE_PROMPT.format(
            question=line["question"],
            options="\n".join(f"{L}. {c[len(L) + 2:].strip() if c.strip().startswith(f'{L}. ') else c.strip()}"
                              for L, c in zip(line["letters"], line["candidates"])))
        out = (None, None)
        try:
            response = self.mllm_response(self.video_llm, self.processor, self.image_processor, prompt,
                                          None, None, max_new_tokens=512)
            parsed = _parse_decompose(response.replace("```json", "").replace("```", "").strip())
            if isinstance(parsed, dict) and parsed.get("is_ordering"):
                out = build(parsed.get("events"), line["candidates"], line["letters"])
        except Exception as e:
            print(f"[warn] decompose-order: {type(e).__name__}: {e}", flush=True)
        self._order_decomp_cache = (key, out)
        return out

    def _decompose(self, line):
        """The active decomposition source for the ordering operators. Both sources sit behind the same
        ordering-intent test, so a non-ordering question costs no decompose forward either way."""
        from utils.event_order import parse_order
        from utils.event_order.decompose import is_ordering_question
        if not is_ordering_question(line["question"]):
            return None, None
        if getattr(self.args, "order_vlm_decompose", False):
            return self.decompose_order(line)
        return parse_order(line["question"], line["candidates"])

    def pe_predict(self, line, raw_frames, fps, subtitles, llm_info, qterms=None):
        """Long-video PE answer path (--enable_pe_retrieve): cross-modal frame selection -> one holistic
        VLM answer. Returns a candidate letter (unmatched -> letters[2]).

        qterms: explicit query-term override; None = router keywords + candidates. Selection returns
        raw-frame indices, which the adapter's frames_to_inputs turns into its own video input."""
        from utils.pe_rag import FrameSet
        a = self.args
        # Strip an option's letter prefix only when it matches that option's OWN letter ("A. foo" under
        # letter A) — a body that merely looks letter-prefixed ("D. W. Griffith ...") is kept whole.
        if len(line.get("letters") or []) == len(line["candidates"]):
            cands = [c[len(L) + 2:].strip() if c.startswith(f"{L}. ") else c.strip()
                     for L, c in zip(line["letters"], line["candidates"])]
        else:
            cands = [c.strip() for c in line["candidates"]]
        if qterms is None:
            kw = (llm_info or {}).get("keywords", []) or []
            kw = [str(k) for k in kw] if isinstance(kw, list) else []  # router output can be malformed
            qterms = (kw or [line["question"]]) + cands
        fs = FrameSet.from_video(line["video_name"], raw_frames, stride=a.pe_stride, model_id=a.pe_model, fps=fps)
        # None -> per-video chance level, resolved inside select_from_sims; a float pins it.
        _tau = a.pe_sharpness_tau
        sel, diag = fs.select(qterms, k_per_term=a.pe_k_per_term, global_cap=a.pe_global_cap,
                              weak_filter=True, sharpness_tau=_tau, model_id=a.pe_model,
                              frame_null=getattr(a, "pe_frame_null", False),
                              gate_ablate=getattr(a, "pe_gate_ablate", None),
                              compose_null=getattr(a, "pe_null_compose", False),
                              null_seed=getattr(a, "pe_null_seed", 0),
                              null_ndirs=getattr(a, "pe_null_ndirs", 64),
                              col_center=getattr(a, "pe_col_center", False))
        # Per-row selection diagnostics read by logic_rag.py. Set here, immediately before the answer
        # call, which must not reset it.
        self._pe_diag = {"kept": diag.get("kept"), "dropped": diag.get("dropped"),
                         "n_frames": diag.get("n_frames"), "fell_back": diag.get("fell_back"),
                         "at_cap": diag.get("at_cap")}
        sel = [i for i in sel if 0 <= i < len(raw_frames)]     # guard cross-model frame-count drift (no-op for Qwen)
        return self._answer_over_frames(sel, raw_frames, line, fps, subtitles)

    def _answer_over_frames(self, sel, raw_frames, line, fps, subtitles):
        """Feed the PE-selected raw frames to the frozen VLM for one holistic MC answer; `sel` comes from
        pe_predict. Resets the per-row decode stashes, then captures the answer step's letter logits when a
        consumer is on."""
        a = self.args
        if self.frames_to_inputs is None:
            raise NotImplementedError(f"{a.model_name}: needs frames_to_inputs() in its model module")
        seg, gen_kwargs = self.frames_to_inputs(raw_frames, sel, self.image_processor, self.video_llm, fps, a)
        subprompt = ""
        if subtitles:
            subprompt = "This video's subtitles are listed below:\n" + " ".join(t for _, t in subtitles) + "\n"
        self._last_margin = None
        self._decode_base_pred = None
        self._decode_zfull = None
        self._decode_zprior = None
        _capture = getattr(self.args, "_need_margin", False) and self._supports_logits
        _decode = getattr(self.args, "enable_decode", False) and self._supports_logits
        gk = dict(gen_kwargs)
        if _capture or _decode:
            gk["return_logits"] = True
        self._step_letter_logits = None
        _sink = None
        if getattr(a, "stash_step_letter_logits", False) and \
                "logits_sink" in inspect.signature(self.mllm_response).parameters:
            _sink = {}
            gk["logits_sink"] = _sink
        _ret = self.mllm_response(self.video_llm, self.processor, self.image_processor,
                                  subprompt + line["prompt"] + PRED_PROMPT, None, seg, max_new_tokens=10, **gk)
        if _sink is not None and _sink.get("step_logits") is not None:
            self._step_letter_logits = self._slice_step_letter_logits(_sink, line.get("letters"))
        _first_logits = None
        if (_capture or _decode) and isinstance(_ret, tuple):
            out, _first_logits = _ret
            if _capture:
                self._last_margin = self._letter_margin(_first_logits, line.get("letters"))
        else:
            out = _ret
        letters = line["letters"]
        p = _extract_letter(out, letters)
        pred = p if p is not None else letters[min(2, len(letters) - 1)]
        pred = self._apply_decode(_first_logits, pred, line, line["prompt"] + PRED_PROMPT)
        return pred

    def order_concentrate_predict(self, line, raw_frames, fps, subtitles, llm_info):
        """Concentration retrieval for ordering questions (--order_concentrate): run the PE selection with
        the parsed events as query terms. Returns (pred, fired); fired=False when the events do not parse.
        Per-event top-k, deliberately not scene-expanded: scene expansion collapses several events into
        one scene."""
        events, _ = self._decompose(line)
        if not events:
            return None, False
        qterms = [events[e] for e in sorted(events)]
        return self.pe_predict(line, raw_frames, fps, subtitles, llm_info, qterms=qterms), True

    def order_predict(self, line, raw_frames, fps, holistic_pred, llm_info):
        """Grounded event ordering (--enable_event_order): ground each enumerated event to a timestamp,
        sort in code, and override the holistic answer only when the link gate passes. Non-ordering questions
        and gate-fails return holistic_pred unchanged.

        raw_frames: the adapter's raw frame sequence (qwenvl: raw_video[0])."""
        from utils.event_order import (localize_events, derived_order,
                                       match_candidate, order_link, should_override_link)
        a = self.args
        events, candidate_orderings = self._decompose(line)
        if not candidate_orderings:                       # not a clean N-event ordering question -> no-op
            return holistic_pred
        loc = localize_events(line["video_name"], raw_frames, events,
                              model_id=a.pe_model, stride=a.pe_stride, return_dists=True)
        positions = loc[0]
        if len(positions) < len(events):                  # an event could not be grounded -> abstain
            return holistic_pred
        order = derived_order(positions)
        grounded = match_candidate(candidate_orderings, order)
        if should_override_link(grounded, holistic_pred, order_link(loc[2], order), positions):
            return grounded
        return holistic_pred

    def recur_count_predict(self, line, raw_frames, fps, holistic_pred, llm_info):
        """Recurrence scene-run count (--enable_recur_count): read the count from segment.scene_run_count,
        which uses no VLM call. Non-recurrence questions and rows with no numeric option return holistic_pred
        unchanged.

        raw_frames: the adapter's raw frame sequence (qwenvl: raw_video[0])."""
        from utils.recur_count import (is_recurrence_count, event_phrase, numeric_options, count_to_letter,
                                       scene_run_count)
        from utils.pe_rag.encoder import embed_text
        a = self.args
        if not is_recurrence_count(line["question"]):
            return holistic_pred                          # not a recurrence-count question -> no-op
        if not numeric_options(line["candidates"]):       # no numeric option -> count_to_letter can never fire
            return holistic_pred
        event_emb = embed_text([event_phrase(line["question"])], model_id=a.pe_model)[0]
        count = scene_run_count(line["video_name"], raw_frames, event_emb,
                                stride=a.pe_stride, model_id=a.pe_model)
        letter = count_to_letter(count, line["candidates"])
        return letter if letter is not None else holistic_pred

    def _letter_token_ids(self, letters):
        """Each option letter's first token id under the model tokenizer, or None when any letter fails to
        encode.

        The tokenizer sits in a different place per adapter: qwenvl's AutoProcessor bundles it at
        .tokenizer, while llava_video returns it directly as self.processor. Try the qwenvl convention
        first, then fall back to self.processor being the tokenizer."""
        if not letters:
            return None
        tok = getattr(self.image_processor, "tokenizer", None) or self.processor
        ids = []
        for L in letters:
            enc = tok.encode(L, add_special_tokens=False)
            if not enc:
                return None
            ids.append(enc[0])
        return ids

    def _slice_step_letter_logits(self, sink, letters):
        """log-only (--stash_step_letter_logits): per generated step, each option letter's first-token
        logit, plus step-0 letter-variant logits. Never read by any decision path."""
        if not letters:
            return None
        base_ids = self._letter_token_ids(letters)
        if base_ids is None:
            return None
        tok = getattr(self.image_processor, "tokenizer", None) or self.processor
        steps = [[float(sl[i]) for i in base_ids] for sl in sink["step_logits"]]
        variants = {}
        s0 = sink["step_logits"][0]
        for L in letters:
            vd = {}
            for form in (L, " " + L, "(" + L, L + "."):
                enc = tok.encode(form, add_special_tokens=False)
                if enc:
                    vd[form] = float(s0[enc[0]])
            variants[L] = vd
        return {"letters": list(letters), "step_tokens": sink["step_tokens"],
                "steps": steps, "variants_step0": variants}

    def _letter_margin(self, first_logits, letters):
        """Answer-step confidence (top1-top2 letter-probability margin), via utils.decode."""
        ids = self._letter_token_ids(letters)
        if ids is None:
            return None
        from utils import decode
        return decode.letter_margin(first_logits[ids], letters)

    def _decode_decide(self, full_first_logits, prior_prompt, letters):
        """Self-normalized prior-contrastive decoder (--enable_decode). z_full = the answer step's letter
        logits; z_prior = the same letters from a forward with no video and no subtitles. Returns the
        corrected letter, or None to keep the baseline answer."""
        ids = self._letter_token_ids(letters)
        if ids is None:
            return None
        _, prior_logits = self.mllm_response(self.video_llm, self.processor, self.image_processor,
                                             prior_prompt, None, None, max_new_tokens=1, return_logits=True)
        zf = full_first_logits[ids]
        zp = prior_logits[ids]
        # stash the deployment letter logits for offline re-scoring
        self._decode_zfull = zf.tolist()
        self._decode_zprior = zp.tolist()
        from utils import decode
        idx = decode.selfnorm_decide(zf, zp, agree_only=getattr(self.args, 'decode_agree_only', False))
        return letters[idx] if idx is not None else None

    def _apply_decode(self, first_logits, pred, query, prior_prompt):
        """Apply the decode correction after the holistic answer on both answering paths. Flag-off, or
        first_logits None, returns pred unchanged."""
        _decode = getattr(self.args, "enable_decode", False) and self._supports_logits
        if first_logits is None or not _decode:
            return pred
        self._decode_base_pred = pred
        # prior_prompt must be the raw question+options: no subtitle prefix, no video.
        _new = self._decode_decide(first_logits, prior_prompt, query['letters'])
        if _new is not None:
            pred = _new
        return pred

    def holistic_predict(self, video_inputs, raw_video, size_list, subtitles, prompt, query, fps):
        """Baseline holistic answer: one VLM forward over a uniform frame grid, with the subtitle track
        when present, then the decode correction in place. The answering path for every row long-video
        retrieval does not route.

        This forward is deliberately separate from _answer_over_frames': the two paths build the video
        input differently and their outputs diverge, so they must NOT be unified without re-verifying
        both paths."""
        self._last_margin = None
        # per-row decode stashes
        self._decode_base_pred = None
        self._decode_zfull = None
        self._decode_zprior = None
        self._pe_diag = None             # belongs to pe_predict rows only
        self._step_letter_logits = None  # likewise: only the PE answer forward fills it
        indices = np.linspace(0, len(video_inputs[0]) - 1, min(self.args.uniform_frame, len(video_inputs[0])), dtype=int)
        if subtitles is not None:
            input_prompt = "This video's subtitles are listed below:\n" + " ".join(text for time, text in subtitles) + "\n" + prompt
        else:
            input_prompt = prompt
        input_prompt = input_prompt + PRED_PROMPT
        if "qwenvl" in self.args.model_name:
            # The uniform grid + resize depend on the video alone, so the clip is memoized per video.
            input_size_list = None
            _key = query.get("video_name")
            if self._uniform_clip_cache is not None and self._uniform_clip_cache[0] == _key:
                _, video_segments, fps = self._uniform_clip_cache
            else:
                video_segments = raw_video[0][indices]
                if len(video_segments) == 0:
                    video_segments = raw_video[0]
                video_segments, fps = resize_video(video_segments, fps, total_pixels=self.args.total_pixels*28*28, maximum_frames=512)
                self._uniform_clip_cache = (_key, video_segments, fps)
        else:
            video_segments = video_inputs[0][indices]
            input_size_list = size_list[indices] if size_list is not None else None
            # Fixed per-frame token budget here, so cap the frame count for memory (Qwen's resize_video
            # above does this via maximum_frames).
            cap = getattr(self.args, "max_agg_frames", 128)
            if video_segments is not None and len(video_segments) > cap:
                cap_idx = torch.linspace(0, len(video_segments) - 1, cap).round().long()
                video_segments = video_segments[cap_idx]
                if input_size_list is not None:
                    input_size_list = input_size_list[cap_idx]
        _capture = getattr(self.args, "_need_margin", False) and self._supports_logits
        _decode = getattr(self.args, "enable_decode", False) and self._supports_logits
        # Pass return_logits only when a consumer is on, so adapters without the kwarg stay compatible.
        agg_kwargs = {"size_list": input_size_list, "fps": fps}
        if _capture or _decode:
            agg_kwargs["return_logits"] = True
        _ret = self.mllm_response(self.video_llm, self.processor, self.image_processor, input_prompt, None, video_segments, max_new_tokens=10, **agg_kwargs)
        _first_logits = None
        if (_capture or _decode) and isinstance(_ret, tuple):
            output_text, _first_logits = _ret
            if _capture:
                self._last_margin = self._letter_margin(_first_logits, query.get("letters"))
        else:
            output_text = _ret
        pred_answer = _extract_letter(output_text, query['letters'])
        if pred_answer is not None:
            pred_idx = query['letters'].index(pred_answer)
        else:
            pred_idx = min(2, len(query['letters']) - 1)
        pred = query['letters'][pred_idx]
        pred = self._apply_decode(_first_logits, pred, query, prompt + PRED_PROMPT)
        return pred
