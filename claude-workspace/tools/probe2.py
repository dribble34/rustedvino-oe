import json, xgrammar as xgr
from xgrammar.testing import _is_grammar_accept_string as acc
schema={"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"],"additionalProperties":False}
def tag(name): return {"type":"tag","begin":'<tool_call>\n{"name": "%s", "arguments": '%name,"content":{"type":"json_schema","json_schema":schema},"end":"}\n</tool_call>"}
calls={"type":"triggered_tags","triggers":["<tool_call>"],"tags":[tag("get_weather")],"at_least_one":True,"stop_after_first":False}
ws={"type":"regex","pattern":"\\s*"}
think=lambda b:{"type":"tag","begin":b,"content":{"type":"any_text"},"end":"</think>"}
G={"open":{"type":"sequence","elements":[think(""),ws,calls]},
   "optional":{"type":"or","elements":[{"type":"sequence","elements":[think("<think>"),ws,calls]},calls]}}
call='<tool_call>\n{"name": "get_weather", "arguments": {"city": "Oslo"}}\n</tool_call>'
for k,f in G.items():
  try: g=xgr.Grammar.from_structural_tag(json.dumps({"type":"structural_tag","format":f}))
  except Exception as e: print(k,"ERR",e); continue
  for s in [call, "hmm let me think</think>\n\n"+call, "<think>a <tool_call> b</think>\n\n"+call, "<think>x</think>"+call, "</think>hello", "<think>x</think>\n\nhello", "x</think>\n\n"+call+"\ndone", call+"\n"+call]:
    print(k, acc(g,s), repr(s[:45]))
# qwen xml
qt={"type":"tag","begin":"<tool_call>\n<function=get_weather>\n","content":{"type":"qwen_xml_parameter","json_schema":schema},"end":"</function>\n</tool_call>"}
qc={"type":"triggered_tags","triggers":["<tool_call>"],"tags":[qt],"at_least_one":True,"stop_after_first":False}
try:
  g=xgr.Grammar.from_structural_tag(json.dumps({"type":"structural_tag","format":qc}))
  for s in ["<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=get_weather>\n<parameter=town>\nParis\n</parameter>\n</function>\n</tool_call>"]:
    print("qxml", acc(g,s), repr(s[30:80]))
except Exception as e: print("qxml ERR", e)
