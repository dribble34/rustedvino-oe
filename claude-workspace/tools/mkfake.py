import json, sys, numpy as np, openvino as ov
from openvino import opset13 as op
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from transformers import PreTrainedTokenizerFast
from openvino_tokenizers import convert_tokenizer
out = sys.argv[1]
# Byte-level BPE: every byte is reachable, so the grammar can always spell what it needs.
tok = Tokenizer(models.BPE(unk_token=None))
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
corpus = ['<tool_call>\n{"name": "get_weather", "arguments": {"city": "Oslo"}}\n</tool_call>',
          "<think>let me think about the weather</think>", "Hello there, the sky is blue today.",
          "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>"] * 50
tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=400, special_tokens=["<|eos|>"],
                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
hf = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|eos|>")
hf.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
ov_tok, ov_detok = convert_tokenizer(hf, with_detokenizer=True)
ov.save_model(ov_tok, f"{out}/openvino_tokenizer.xml"); ov.save_model(ov_detok, f"{out}/openvino_detokenizer.xml")
V = tok.get_vocab_size(); eos = tok.token_to_id("<|eos|>")
# "LLM": logits = table[input_ids] (a random bigram model). Unused attention_mask /
# position_ids / beam_idx inputs keep GenAI's stateful pipeline happy.
ids = op.parameter([-1, -1], ov.Type.i64, name="input_ids")
am = op.parameter([-1, -1], ov.Type.i64, name="attention_mask")
pos = op.parameter([-1, -1], ov.Type.i64, name="position_ids")
beam = op.parameter([-1], ov.Type.i32, name="beam_idx")
table = op.constant(np.random.default_rng(0).normal(0, 3, (V, V)).astype(np.float32))
logits = op.gather(table, ids, op.constant(np.int64(0)))
logits.output(0).get_tensor().set_names({"logits"})
m = ov.Model([logits], [ids, am, pos, beam], "fake")
ov.save_model(m, f"{out}/openvino_model.xml")
json.dump({"model_type": "llama", "vocab_size": V, "eos_token_id": eos}, open(f"{out}/config.json", "w"))
json.dump({"eos_token_id": eos}, open(f"{out}/generation_config.json", "w"))
print("vocab", V, "eos", eos)
