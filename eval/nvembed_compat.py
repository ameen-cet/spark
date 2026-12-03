"""Lets NV-Embed-v2 run under transformers 4.55 without changing its outputs."""

import torch

MODEL = "nvidia/NV-Embed-v2"


def _compat_forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                    inputs_embeds=None, use_cache=None, output_attentions=None, output_hidden_states=None,
                    return_dict=None, **kwargs):
    from transformers.modeling_attn_mask_utils import _prepare_4d_attention_mask
    from transformers.modeling_outputs import BaseModelOutputWithPast

    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)
    bsz, seq = inputs_embeds.shape[:2]
    if position_ids is None:
        position_ids = torch.arange(seq, device=inputs_embeds.device).unsqueeze(0).expand(bsz, -1)
    mask4d = None
    if attention_mask is not None:
        mask4d = _prepare_4d_attention_mask(attention_mask, inputs_embeds.dtype)
    position_embeddings = self.rotary_emb(inputs_embeds, position_ids)

    hidden = inputs_embeds
    for layer in self.layers:
        out = layer(hidden, attention_mask=mask4d, position_ids=position_ids, past_key_value=None,
                    use_cache=False, position_embeddings=position_embeddings)
        hidden = out[0] if isinstance(out, tuple) else out
    hidden = self.norm(hidden)
    return BaseModelOutputWithPast(last_hidden_state=hidden)


def apply():
    from transformers import AutoModel
    if getattr(AutoModel, "_nvembed_compat", False):
        return
    orig = AutoModel.from_pretrained.__func__

    def from_pretrained(cls, *args, **kwargs):
        model = orig(cls, *args, **kwargs)
        emb = getattr(model, "embedding_model", None)
        if emb is not None and type(emb).__name__ == "BidirectionalMistralModel":
            type(emb).forward = _compat_forward
            for layer in emb.layers:
                layer.self_attn.is_causal = False
            print("[nvembed_compat] patched BidirectionalMistralModel.forward for transformers>=4.5x")
        return model

    AutoModel.from_pretrained = classmethod(from_pretrained)
    AutoModel._nvembed_compat = True


def verify(device="cpu", dtype=torch.float32):
    import torch.nn.functional as F
    from transformers import AutoModel
    apply()
    model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, torch_dtype=dtype).to(device).eval()
    prefix = "Instruct: Given a question, retrieve passages that answer the question\nQuery: "
    queries = ['are judo throws allowed in wrestling?', 'how to become a radiology technician in michigan?']
    passages = [
        "Since you're reading this, you are probably someone from a judo background or someone who is just wondering how judo techniques can be applied under wrestling rules. So without further ado, let's get to the question. Are Judo throws allowed in wrestling? Yes, judo throws are allowed in freestyle and folkstyle wrestling. You only need to be careful to follow the slam rules when executing judo throws. In wrestling, a slam is lifting and returning an opponent to the mat with unnecessary force.",
        "Below are the basic steps to becoming a radiologic technologist in Michigan:Earn a high school diploma. As with most careers in health care, a high school education is the first step to finding entry-level employment. Taking classes in math and science, such as anatomy, biology, chemistry, physiology, and physics, can help prepare students for their college studies and future careers.Earn an associate degree. Entry-level radiologic positions typically require at least an Associate of Applied Science. Before enrolling in one of these degree programs, students should make sure it has been properly accredited by the Joint Review Committee on Education in Radiologic Technology (JRCERT).Get licensed or certified in the state of Michigan.",
    ]
    with torch.no_grad():
        q = F.normalize(model.encode(queries, instruction=prefix, max_length=32768).float(), p=2, dim=1)
        p = F.normalize(model.encode(passages, instruction="", max_length=32768).float(), p=2, dim=1)
    scores = (q @ p.T) * 100
    expected = torch.tensor([[87.42693328857422, 0.46283677220344543], [0.965264618396759, 86.03721618652344]])
    print("scores  :", [[round(v, 2) for v in row] for row in scores.tolist()])
    print("expected:", [[round(v, 2) for v in row] for row in expected.tolist()])
    print("max abs diff:", float((scores.cpu() - expected).abs().max()))
    return scores


if __name__ == "__main__":
    verify()
