"""Switch the LoRA and its trained JEV readout together in the serial office provider."""

import copy


class RoomAdapters:
    def __init__(self, model, purpose_path):
        from peft import PeftModel
        from swift.model.decision_head import JevVerbalizerHead, get_scoring_head

        head = get_scoring_head(model)
        if not isinstance(model, PeftModel) or type(head) is not JevVerbalizerHead:
            raise ValueError("Room adapters require the PEFT model with a JEV readout")
        if model.active_adapters != ["default"] or set(model.peft_config) != {"default"}:
            raise ValueError("Expected one operational adapter named default")
        for filename in ("adapter_model.safetensors", "scoring_head.safetensors", "scoring_head.json"):
            if not (purpose_path / filename).is_file():
                raise ValueError(f"Incomplete purpose checkpoint: {filename}")
        purpose_head = copy.deepcopy(head)
        if not purpose_head.load_pretrained(str(purpose_path)):
            raise ValueError("Missing trained purpose scoring head")
        model.load_adapter(str(purpose_path), adapter_name="purpose", is_trainable=False)
        model.eval()
        self.model = model
        # Swift's forward closure retains the original head object. Copy into it in
        # place, including non-persistent calibration buffers excluded by state_dict.
        self.destinations = dict((*head.named_parameters(), *head.named_buffers()))
        self.values = {
            "default": {name: tensor.detach().clone() for name, tensor in self.destinations.items()},
            "purpose": dict((*purpose_head.named_parameters(), *purpose_head.named_buffers())),
        }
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
