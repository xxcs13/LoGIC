# pip install git+https://github.com/LLaVA-VL/LLaVA-NeXT.git
from llava.model.builder import load_pretrained_model
from llava.mm_utils import tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates
import copy
import torch
import warnings
from decord import VideoReader, cpu
import numpy as np
warnings.filterwarnings("ignore")

def load_video(video_path, args):
    max_frames_num = 9999
    if max_frames_num == 0:
        return np.zeros((1, 336, 336, 3))
    vr = VideoReader(video_path, ctx=cpu(0),num_threads=1)
    total_frame_num = len(vr)
    video_time = total_frame_num / vr.get_avg_fps()
    fps = round(vr.get_avg_fps()/ 1.0)
    frame_idx = [i for i in range(0, len(vr), fps)]
    frame_time = [i/fps for i in frame_idx]
    if len(frame_idx) > max_frames_num:
        sample_fps = max_frames_num
        uniform_sampled_frames = np.linspace(0, total_frame_num - 1, sample_fps, dtype=int)
        frame_idx = uniform_sampled_frames.tolist()
        frame_time = [i/vr.get_avg_fps() for i in frame_idx]
    frame_time = ",".join([f"{i:.2f}s" for i in frame_time])
    spare_frames = vr.get_batch(frame_idx).asnumpy()
    return spare_frames,frame_time,video_time,frame_idx,fps,None,None

def frames_to_inputs(raw_frames, sel, image_processor, model, fps, args):
    """PE long-video path: pick the PE-selected raw frames; SigLIP preprocessing is deferred to
    mllm_response. Returns (raw_frames_subset, {})."""
    frames = raw_frames[sel] if len(sel) else raw_frames
    if len(frames) == 0:
        frames = raw_frames
    return frames, {}

def load_model(pretrained):
    # One whole model per process on its own device (harness calls torch.cuda.set_device(LOCAL_RANK)
    # before loading); do not shard one model across all visible devices per rank.
    device = f"cuda:{torch.cuda.current_device()}"
    tokenizer, model, image_processor, max_length = load_pretrained_model(
        pretrained, None, "llava_qwen", torch_dtype="bfloat16", device_map={"": device},
        attn_implementation="flash_attention_2")
    # Builder casts the vision tower to float16 when device_map != "auto"; recast to bfloat16 to match
    # the language model and the bfloat16 pixel values fed below.
    model.get_vision_tower().to(device=device, dtype=torch.bfloat16)
    model.eval()
    return tokenizer, model, image_processor, max_length

def mllm_response(video_llm, tokenizer, processor, text, image_inputs, video, max_new_tokens=512, size_list=None, fps=None, return_logits=False):
    images = None
    if video is None:
        question = text
    else:
        # `video` is RAW frames [N,H,W,C]; SigLIP-preprocess only the frames actually fed (`processor`
        # is the SigLIP image processor).
        frames = video.cpu().numpy() if torch.is_tensor(video) else np.asarray(video)
        images = [processor.preprocess(frames, return_tensors="pt")["pixel_values"]
                  .to(video_llm.device, dtype=torch.bfloat16)]
        question = DEFAULT_IMAGE_TOKEN + text
    conv = copy.deepcopy(conv_templates["qwen_1_5"])
    conv.append_message(conv.roles[0], question)
    conv.append_message(conv.roles[1], None)
    prompt_question = conv.get_prompt()
    input_ids = tokenizer_image_token(prompt_question, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(video_llm.device)
    # Per-step logits are retained only when a consumer asks for them (they are steps x vocab on GPU);
    # greedy token selection is identical either way.
    gen_kwargs = dict(do_sample=False, temperature=0, max_new_tokens=max_new_tokens)
    if return_logits:
        gen_kwargs.update(return_dict_in_generate=True, output_logits=True)
    if video is not None:
        cont = video_llm.generate(input_ids, images=images, modalities=["video"], **gen_kwargs)
    else:
        cont = video_llm.generate(input_ids, images=None, modalities=["text"], **gen_kwargs)
    sequences = cont.sequences if return_logits else cont
    text_outputs = tokenizer.batch_decode(sequences, skip_special_tokens=True)[0].strip()
    if return_logits:
        # first generated token's full-vocab logits (the MCQA letter decision), for the option-level
        # contrast and the answer-margin gate; same contract as the other adapters.
        first_logits = cont.logits[0][0].detach().float().cpu()
        return text_outputs, first_logits
    return text_outputs