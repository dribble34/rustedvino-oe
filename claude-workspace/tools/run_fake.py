import sys, json, re, openvino_genai as og
fake, fx = sys.argv[1], sys.argv[2]
pipe = og.LLMPipeline(fake, "CPU", ATTENTION_BACKEND="SDPA")
def gen(fmt, seed, prompt="hi"):
    cfg = og.GenerationConfig(); cfg.max_new_tokens = 400; cfg.do_sample = True; cfg.temperature = 1.0; cfg.rng_seed = seed
    cfg.apply_chat_template = False
    if fmt is not None:
        cfg.structured_output_config = og.StructuredOutputConfig(structural_tags_config=fmt)
    return str(pipe.generate(prompt, cfg))
print("UNCONSTRAINED:", repr(gen(None, 1)[:120]))
call_re = re.compile(r'<tool_call>\n(\{.*?\})\n</tool_call>', re.S)
for name in ["default_required", "default_named", "coder_required"]:
    fmt = open(f"{fx}/{name}.json").read()
    ok = 0; N = 8
    for seed in range(N):
        out = gen(fmt, seed)
        if name.startswith("coder"):
            m = re.search(r'<tool_call>\n<function=(get_weather|get_time)>\n', out)
            good = m is not None and (out.startswith("<tool_call>") or out.startswith("<think>"))
        else:
            body = out.split("</think>", 1)[1].lstrip() if name.endswith("open_think") else re.sub(r'^<think>.*?</think>\s*', '', out, flags=re.S)
            m = call_re.match(body)
            good = False
            if m:
                c = json.loads(m.group(1))
                names = {"get_weather"} if name == "default_named" else {"get_weather", "get_time"}
                good = c["name"] in names and isinstance(c["arguments"], dict) and (c["name"] != "get_weather" or (isinstance(c["arguments"].get("city"), str) and set(c["arguments"]) <= {"city","days"}))
        ok += good
        if seed < 2 or not good: print(f"  {name} seed={seed} good={good}: {out[:160]!r}")
    print(f"{name}: {ok}/{N} valid")

# Think-branch grammars: a random model never learns `</think>`, so it rambles inside
# any_text; just prove GenAI compiles them and forces the opening shape.
for name, must in [("default_think_opt", ("<think>", "<tool_call>\n{\"name\": \"")), ("default_open_think", None)]:
    fmt = open(f"{fx}/{name}.json").read()
    outs = [gen(fmt, s) for s in range(4)]
    if must: assert all(o.startswith(must) for o in outs), outs
    print(f"{name}: compiled, {[o[:30] for o in outs]}")
