"""Opt-in multi-question template and positional readout for the existing residential LoRA."""

import os
import string
from pathlib import Path

import torch
from home_swift_plugin import HomeDecisionPreprocessor, HomeQwenDecisionLoader
from swift.dataset import DatasetMeta, register_dataset
from swift.dataset.preprocessor.decision import ScoringPreprocessor
from swift.infer_engine import TransformersEngine
from swift.model import ModelMeta, register_model
from swift.model.decision_head import QUESTION_TYPES, JevVerbalizerHead
from swift.model.model_arch import ModelArch
from swift.template import get_template
from swift.template.base import MaxLengthError
from swift.template.register import register_template
from swift.template.template_meta import TemplateMeta
from swift.template.templates.decision import GenericDecisionTemplate

MODEL_TYPE = "home_qwen3_5_joint_lamp"
TEMPLATE = "home_joint_lamp_readouts"
SYSTEM = "通读员工原话和完整房间清单，分别判断整句的办理范围以及每个问题指名设备的目标。"


class JointEngine(TransformersEngine):
    def _get_template(self, processor, template_type=None):
        # Parent adapters record their original single-question template in args.json.
        return get_template(processor, template_type=TEMPLATE)


class JointTemplate(GenericDecisionTemplate):
    support_padding_free = False
    share_power_options = False

    def _encode(self, inputs):
        if self.padding_free or inputs.images or inputs.videos or inputs.audios:
            raise ValueError("Joint lamp requests require one untruncated text record")
        extra = inputs.extra_kwargs
        kinds, questions, options = (extra[k] for k in ("kinds", "questions", "options"))
        state = self._get_state(inputs)
        tokens = self._tokenize(f"[system] {SYSTEM}\n[state] {state}")
        shared = None
        if self.share_power_options:
            from joint_lamp_decision import shared_power_rows

            shared = shared_power_rows(state, questions, options)
        positions, widths = [], []
        for kind, question, answers in zip(kinds, questions, options, strict=True):
            if kind != "choice" or not 1 < len(answers) <= self._max_choice_options:
                raise ValueError("Expected a supported choice field")
            if shared is not None and positions:
                segment = shared[len(positions) - 1]
            else:
                choices = "\n".join(f"{string.ascii_uppercase[i]}) {a}" for i, a in enumerate(answers))
                segment = f"\n[question] {question}\n[options]\n{choices}\n[decision]:"
            tokens.extend(self._tokenize(segment))
            positions.append(len(tokens) - 1)
            widths.append(len(answers))
        if not positions:
            raise ValueError("No questions")
        if self.max_length is not None and len(tokens) > self.max_length:
            raise MaxLengthError("A joint room decision cannot be truncated")
        return {"input_ids": tokens, "decision_meta": {"kinds": [QUESTION_TYPES["choice"]] * len(widths),
                "n_options": widths, "readout_positions": positions}}

    def _extract_extra_decision_meta(self, meta, rec_i, flat):
        if meta is not None:
            flat.setdefault("readout_positions", []).extend(meta["readout_positions"])


class JointHead(JevVerbalizerHead):
    @staticmethod
    def _readout_positions(record_index, meta, padded_len, device):
        rows, cols = [], []
        for record, pos in zip(record_index, meta["readout_positions"], strict=True):
            size = meta["seq_lens"][record] if meta.get("seq_lens") else padded_len
            if not 0 <= pos < size <= padded_len:
                raise ValueError("Invalid decision readout position")
            rows.append(record)
            cols.append(pos + (padded_len - size if meta.get("left_padding") else 0))
        return torch.tensor(rows, dtype=torch.long, device=device), torch.tensor(cols, dtype=torch.long, device=device)


class JointLoader(HomeQwenDecisionLoader):
    def build_head(self, model, model_dir, config):
        return JointHead.from_tokenizer(self.home_tokenizer, config=config)


class JointPreprocessor(HomeDecisionPreprocessor):
    # The generic builder preserves all questions and labels on the same training example.
    preprocess = ScoringPreprocessor.preprocess


register_template(TemplateMeta(TEMPLATE, prefix=[], prompt=["{{QUERY}}"], chat_sep=None,
                               template_cls=JointTemplate, default_system=None), exist_ok=True)
register_model(ModelMeta(MODEL_TYPE, [], JointLoader, template=TEMPLATE, model_arch=ModelArch.qwen2_vl,
                         task_type="decision", is_multimodal=True, architectures=[]), exist_ok=True)

if os.environ.get("HOME_PILOT_BUNDLE"):
    register_dataset(DatasetMeta(dataset_name="home_joint_lamp_train",
                                 dataset_path=str(Path(os.environ["HOME_PILOT_BUNDLE"]) / "train.jsonl"),
                                 preprocess_func=JointPreprocessor()), exist_ok=True)
