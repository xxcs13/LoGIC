from transformers import AutoProcessor
import torch
from models.utils import fetch_video, resize_video

def load_video(video_path, args):
    """Decode once; each consumer resizes its own frame selection at feed time."""
    raw_video, frame_idx, fps = fetch_video({"video": video_path, "fps": args.fps}, resize=False)
    return [raw_video], None, None, frame_idx, fps, [raw_video], None

def frames_to_inputs(raw_frames, sel, image_processor, model, fps, args):
    """PE long-video path: index the PE-selected raw frames and apply Qwen dynamic-resolution resize.
    Returns (video_tensor, {"fps": resized_fps})."""
    frames = raw_frames[sel] if len(sel) else raw_frames
    if len(frames) == 0:
        frames = raw_frames
    # fps2 is intentionally NOT consumed by mllm_response (hardcodes fps=1.0); do not "fix".
    frames, fps2 = resize_video(frames, fps, total_pixels=args.total_pixels * 28 * 28, maximum_frames=512)
    return frames, {"fps": fps2}

def load_model(model_name="Qwen/Qwen2.5-VL-7B-Instruct"):
    if "Qwen2.5" in model_name:
        from transformers import Qwen2_5_VLForConditionalGeneration
        video_llm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        )
    else:
        from transformers import Qwen2VLForConditionalGeneration
        video_llm = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        )
    processor = AutoProcessor.from_pretrained(model_name)
    video_llm.to("cuda")
    return None, video_llm, processor, None

def _prepare_inputs(processor, text, image_inputs, video):
    """Build the chat-template messages + processor inputs for one (text, optional video) turn."""
    if video is not None:
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": "test.mp4",
                        "max_pixels": 360 * 420,
                        "fps": 1.0,
                    },
                    {"type": "text", "text": text},
                ],
            }
        ]
    else:
        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": text}],
            }
        ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video,
        padding=True,
        return_tensors="pt",
    )
    return inputs.to("cuda")

def mllm_response(video_llm, tokenizer, processor, text, image_inputs, video, max_new_tokens=512, size_list=None, fps=None, return_logits=False, do_sample=False, temperature=1.0, top_p=1.0, logits_sink=None):
    inputs = _prepare_inputs(processor, text, image_inputs, video)

    # Retain per-step logits only when a consumer asked for them (they are large: steps x vocab on GPU);
    # greedy token selection is identical either way.
    need_logits = return_logits or logits_sink is not None
    gen_kwargs = dict(max_new_tokens=max_new_tokens)
    if need_logits:
        gen_kwargs.update(return_dict_in_generate=True, output_logits=True)
    if do_sample:                                  # sampling probe; default is greedy  # log-only
        gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
    outputs = video_llm.generate(**inputs, **gen_kwargs)
    sequences = outputs.sequences if need_logits else outputs
    generated_tokens = sequences[0][inputs.input_ids.shape[1]:]
    output_text = processor.decode(
        generated_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    if logits_sink is not None:
        # log-only instrumentation (--stash_step_letter_logits): every generated step's full-vocab logits
        # + token ids, sliced to letter ids by the caller and discarded — never influences any decision.
        logits_sink["step_logits"] = [l[0].detach().float().cpu() for l in outputs.logits]
        logits_sink["step_tokens"] = [int(t) for t in generated_tokens]
    if return_logits:
        # first generated token's full-vocab logits (the MCQA letter decision), for confidence/margin probes
        first_logits = outputs.logits[0][0].detach().float().cpu()
        return output_text, first_logits
    return output_text
