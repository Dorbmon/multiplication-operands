"""Prompt construction, strict direct-answer decoding, and frozen model loading."""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import torch
import transformers
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    StoppingCriteria,
)


CHINESE_DIGITS = "零一二三四五六七八九"
ANSWER_LIMIT = 12


@dataclass(frozen=True)
class Fact:
    left: int
    right: int
    op: str = "×"
    form: str = "symbol"

    @property
    def answer(self):
        return self.left * self.right if self.op == "×" else self.left + self.right

    def expression(self):
        left, right = str(self.left), str(self.right)
        if self.form == "zh":
            left, right = CHINESE_DIGITS[self.left], CHINESE_DIGITS[self.right]
            operator = {"×": "乘", "+": "加"}[self.op]
            marker = "等于"
        else:
            operator, marker = self.op, "="
        formula = left + operator + right + marker
        if self.form == "code":
            expression = f"x = {formula[:-1]}\nx ="
        else:
            expression = formula
        return expression, {
            "units": len(left) - 1 + (4 if self.form == "code" else 0),
            "rhs": expression.index(
                right, len(left) + (4 if self.form == "code" else 0)
            ),
            "equals": len(expression) - 1,
        }


def direct_answer(text, *, eos=False, chinese=False):
    """Return (finished, value); value is absent for invalid or incomplete answers."""
    text = text.lstrip()
    if not text:
        return eos, None

    pattern = "[0-9]+" if not chinese else "[0-9]+|[零一二三四五六七八九十]+"
    match = re.match(pattern, text)
    if not match:
        return True, None
    number = match.group()
    tail = text[match.end() :]
    if re.fullmatch(r"[ \t]*", tail):
        if not eos:
            return False, None
    elif re.match(r"[ \t]*\.(?:[0-9]|$)", tail):
        if tail.strip() == ".":
            if not eos:
                return False, None
        else:
            return True, None
    elif not re.match(r"[ \t]*(?:\r?\n|[。；;!?！？]|\.(?![0-9])|,(?![0-9]))", tail):
        return True, None

    if number.isascii():
        return True, int(number)
    if len(number) == 1 and number != "十":
        return True, CHINESE_DIGITS.index(number)
    match = re.fullmatch(r"([一二三四五六七八九]?)十([一二三四五六七八九]?)", number)
    if match:
        tens, units = match.groups()
        return True, 10 * (CHINESE_DIGITS.index(tens) if tens else 1) + (
            CHINESE_DIGITS.index(units) if units else 0
        )
    return True, None


class DirectStop(StoppingCriteria):
    def __init__(self, tokenizer, prompt_width, facts):
        self.tokenizer = tokenizer
        self.prompt_width = prompt_width
        self.facts = facts

    def __call__(self, input_ids, scores, **kwargs):
        texts = self.tokenizer.batch_decode(
            input_ids[:, self.prompt_width :].tolist(),
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return torch.tensor(
            [
                direct_answer(text, chinese=fact.form == "zh")[0]
                for text, fact in zip(texts, self.facts)
            ],
            device=input_ids.device,
        )


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    pending.replace(path)


class Runtime:
    def __init__(self, name, revision, device, offline):
        self.name = name
        self.device = torch.device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(min(8, len(os.sched_getaffinity(0))))
        kwargs = dict(revision=revision, local_files_only=offline)
        self.config = AutoConfig.from_pretrained(name, **kwargs)
        self.revision = getattr(self.config, "_commit_hash", None) or revision
        self.offline = offline
        self.tokenizer = AutoTokenizer.from_pretrained(
            name,
            revision=self.revision,
            local_files_only=offline,
            padding_side="left",
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = None
        self.mode = "raw"
        self.offload = False
        self.offload_cpu_vocab = False

    def load_weights(self):
        if self.config.model_type in {"qwen3_5", "gemma4_unified"}:
            from transformers import AutoModelForMultimodalLM

            loader = AutoModelForMultimodalLM
        elif self.config.model_type == "gemma3":
            loader = AutoModelForImageTextToText
        else:
            loader = AutoModelForCausalLM
        self.model = (
            loader.from_pretrained(
                self.name,
                revision=self.revision,
                local_files_only=self.offline,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .eval()
            .requires_grad_(False)
        )
        if self.offload:
            from accelerate import cpu_offload

            cpu_offload(self.model, execution_device=self.device)
            if self.offload_cpu_vocab:
                from accelerate.hooks import remove_hook_from_module

                def cpu_inputs(_module, args):
                    return tuple(arg.cpu() for arg in args)

                def device_output(_module, _args, result):
                    return result.to(self.device)

                for module in (
                    self.model.get_input_embeddings(),
                    self.model.get_output_embeddings(),
                ):
                    remove_hook_from_module(module)
                    module.register_forward_pre_hook(cpu_inputs)
                    module.register_forward_hook(device_output)
        else:
            self.model.to(self.device)
        return self.model

    def render(self, fact):
        expression, offsets = fact.expression()
        if self.mode == "raw":
            return expression, offsets
        prompt = self.tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": "Give only the integer answer.\n" + expression,
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        start = prompt.rindex(expression)
        return prompt, {key: start + offset for key, offset in offsets.items()}

    def batch(self, facts, position=None):
        rendered = [self.render(fact) for fact in facts]
        inputs = self.tokenizer(
            [text for text, _ in rendered],
            padding=True,
            add_special_tokens=self.mode == "raw",
            return_offsets_mapping=isinstance(position, str) and position != "last",
            return_tensors="pt",
        )
        positions = None
        if position == "last":
            positions = torch.full((len(facts),), inputs.input_ids.shape[1] - 1)
        elif isinstance(position, int):
            lengths = inputs.attention_mask.sum(dim=-1)
            if position < 0 or torch.any(lengths <= position):
                raise ValueError(f"Prompt position {position} is outside the batch")
            positions = inputs.input_ids.shape[1] - lengths + position
        elif position is not None:
            offsets = inputs.pop("offset_mapping")
            positions = torch.tensor(
                [
                    next(
                        i
                        for i, (start, end) in enumerate(row.tolist())
                        if start <= marks[position] < end
                    )
                    for (_, marks), row in zip(rendered, offsets)
                ]
            )
        return inputs.to(self.device), None if positions is None else positions.to(
            self.device
        )

    @torch.inference_mode()
    def generate(self, facts, inputs=None, *, return_ids=False):
        if inputs is None:
            inputs, _ = self.batch(facts)
        width = inputs.input_ids.shape[1]
        eos = self.model.generation_config.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos or [])
        generated = self.model.generate(
            **inputs,
            do_sample=False,
            temperature=1.0,
            top_k=50,
            top_p=1.0,
            max_new_tokens=ANSWER_LIMIT,
            pad_token_id=self.tokenizer.pad_token_id,
            stopping_criteria=[DirectStop(self.tokenizer, width, facts)],
        )[:, width:].tolist()
        rows = []
        for fact, ids in zip(facts, generated):
            text = self.tokenizer.decode(
                ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            chinese = fact.form == "zh"
            done, answer = direct_answer(text, chinese=chinese)
            # Some checkpoints use an EOS ID as padding. Rows stopped by the
            # parser can contain that ID only as padding added by later steps.
            reached_eos = not done and bool(eos.intersection(ids))
            if reached_eos:
                done, answer = direct_answer(text, eos=True, chinese=chinese)
            row = {
                "text": text,
                "answer": answer,
                "eos": reached_eos,
                "status": "parsed"
                if answer is not None
                else ("invalid" if done else "truncated"),
            }
            if return_ids:
                row["token_ids"] = self.answer_tokens(ids, eos, chinese)
            rows.append(row)
        return rows

    def answer_tokens(self, ids, eos, chinese):
        """Keep generated tokens through the first genuine stopping event."""
        for end, token in enumerate(ids, start=1):
            prefix = self.tokenizer.decode(
                ids[:end],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            if token in eos or direct_answer(prefix, chinese=chinese)[0]:
                return ids[:end]
        return ids

    def provenance(self):
        return dict(
            model=self.name,
            revision=self.revision,
            device=str(self.device),
            dtype="bfloat16",
            torch=torch.__version__,
            transformers=transformers.__version__,
            mode=self.mode,
            cpu_weight_offload=self.offload,
        )
