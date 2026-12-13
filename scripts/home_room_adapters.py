"""Switch the LoRA and its trained JEV readout together in the serial office provider."""

import copy


class RoomAdapters:
    def __init__(self, model, purpose_path, member_path=None, *, scene_intent_path=None, power_plan_path=None):
        from peft import PeftModel
        from swift.model.decision_head import JevVerbalizerHead, get_scoring_head

        head = get_scoring_head(model)
        if not isinstance(model, PeftModel) or type(head) is not JevVerbalizerHead:
            raise ValueError("Room adapters require the PEFT model with a JEV readout")
        if model.active_adapters != ["default"] or set(model.peft_config) != {"default"}:
            raise ValueError("Expected one operational adapter named default")
        self.model = model
        # Swift's forward closure retains the original head object. Copy into it in
        # place, including non-persistent calibration buffers excluded by state_dict.
        self.destinations = dict((*head.named_parameters(), *head.named_buffers()))
        self.values = {
            "default": {name: tensor.detach().clone() for name, tensor in self.destinations.items()},
        }
        paths = {"purpose": purpose_path} if purpose_path is not None else {}
        if member_path is not None:
            paths["member"] = member_path
        if scene_intent_path is not None:
            paths["scene_intent"] = scene_intent_path
        if power_plan_path is not None:
            paths["power_plan"] = power_plan_path
        for name, path in paths.items():
            for filename in ("adapter_model.safetensors", "scoring_head.safetensors", "scoring_head.json"):
                if not (path / filename).is_file():
                    raise ValueError(f"Incomplete {name} checkpoint: {filename}")
            trained_head = copy.deepcopy(head)
            if not trained_head.load_pretrained(str(path)):
                raise ValueError(f"Missing trained {name} scoring head")
            model.load_adapter(str(path), adapter_name=name, is_trainable=False)
            self.values[name] = dict((*trained_head.named_parameters(), *trained_head.named_buffers()))
        model.eval()
        self.active = None
        self.select("default")

    def select(self, name):
        import torch

        if self.active == name:
            return
        source = self.values[name]
        self.active = None
        self.model.set_adapter(name)
        with torch.no_grad():
            for key, tensor in self.destinations.items():
                tensor.copy_(source[key])
        self.active = name
