"""Imported by StreamPETR but used only with a key padding mask, which inference never passes."""


def _unused(*args, **kwargs):
    raise NotImplementedError("flash_attn stand-in: padding helpers are not needed for inference")


unpad_input = pad_input = index_first_axis = _unused
