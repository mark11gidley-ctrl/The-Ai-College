"""Six tiny chat examples for the LoRA tests (no torch needed)."""


def rows():
    pairs = [("sky?", "blue"), ("grass?", "green"), ("snow?", "white"), ("coal?", "black"),
             ("sun?", "yellow"), ("rose?", "red")]
    return [{"messages": [{"role": "system", "content": "colors"}, {"role": "user", "content": q},
                          {"role": "assistant", "content": a}]} for q, a in pairs]
